import asyncio
import json
from typing import Protocol

import groq
import httpx
import openai
from google import genai
from google.genai import errors as genai_errors, types
from openrouter import OpenRouter, errors as openrouter_errors
from openrouter.components import ChatResult

from app.schemas import ChatRequest


def error_fields(body: object) -> dict[str, object]:
    if isinstance(body, str) and len(body) <= 16384:
        try:
            body = json.loads(body)
        except (ValueError, RecursionError):
            return {}
    if not isinstance(body, dict):
        return {}
    error = body.get("error", body)
    return error if isinstance(error, dict) else {}


class ProviderError(Exception):
    def __init__(self, status: int | None = None, body: object = None) -> None:
        super().__init__("Provider request failed")
        self.status = status
        self.body = body

    @property
    def retryable(self) -> bool:
        return (
            self.status is None
            or self.status in (401, 402, 404, 408, 429)
            or self.status >= 500
            or (self.status == 400 and error_fields(self.body).get("code") == "model_not_found")
        )


class Provider(Protocol):
    async def complete(self, key: str, model: str, timeout: float, request: ChatRequest) -> str: ...


def require_text(content: object) -> str:
    if not isinstance(content, str) or not content.strip():
        raise ProviderError(502)
    return content


class GroqProvider:
    async def complete(self, key: str, model: str, timeout: float, request: ChatRequest) -> str:
        try:
            async with groq.AsyncGroq(api_key=key, timeout=timeout, max_retries=0) as client:
                response = await client.chat.completions.create(
                    model=model, messages=request.model_dump()["messages"],
                    temperature=request.temperature, max_completion_tokens=request.max_tokens,
                )
            message = getattr(response.choices[0], "message", None) if response.choices else None
            return require_text(getattr(message, "content", None))
        except groq.APIStatusError as exc:
            raise ProviderError(exc.status_code, exc.body) from None
        except groq.APIResponseValidationError:
            raise ProviderError(502) from None
        except groq.APIConnectionError:
            raise ProviderError() from None


class OpenAIProvider:
    async def complete(self, key: str, model: str, timeout: float, request: ChatRequest) -> str:
        try:
            async with openai.AsyncOpenAI(api_key=key, timeout=timeout, max_retries=0) as client:
                response = await client.chat.completions.create(
                    model=model, messages=request.model_dump()["messages"],
                    temperature=request.temperature, max_completion_tokens=request.max_tokens,
                )
            message = getattr(response.choices[0], "message", None) if response.choices else None
            return require_text(getattr(message, "content", None))
        except openai.APIStatusError as exc:
            raise ProviderError(exc.status_code, exc.body) from None
        except openai.APIResponseValidationError:
            raise ProviderError(502) from None
        except openai.APIConnectionError:
            raise ProviderError() from None


class OpenRouterProvider:
    async def complete(self, key: str, model: str, timeout: float, request: ChatRequest) -> str:
        try:
            with OpenRouter(api_key=key, timeout_ms=int(timeout * 1000), retry_config=None) as client:
                async with client:
                    response = await client.chat.send_async(
                        model=model, messages=request.model_dump()["messages"],
                        temperature=request.temperature, max_tokens=request.max_tokens, stream=False,
                    )
            if not isinstance(response, ChatResult):
                raise ProviderError(502)
            message = getattr(response.choices[0], "message", None) if response.choices else None
            return require_text(getattr(message, "content", None))
        except openrouter_errors.ResponseValidationError:
            raise ProviderError(502) from None
        except openrouter_errors.OpenRouterDefaultError as exc:
            raise ProviderError(exc.status_code, exc.body) from None
        except openrouter_errors.OpenRouterError as exc:
            raise ProviderError(exc.status_code, exc.body) from None
        except (httpx.RequestError, openrouter_errors.NoResponseError):
            raise ProviderError() from None


class GeminiProvider:
    async def complete(self, key: str, model: str, timeout: float, request: ChatRequest) -> str:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        contents = [types.Content(role="model" if m.role == "assistant" else "user",
                                  parts=[types.Part.from_text(text=m.content)])
                    for m in request.messages if m.role != "system"]
        if not contents:
            raise ProviderError(400)
        client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=int(timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        try:
            async with client.aio as async_client:
                response = await async_client.models.generate_content(
                    model=model, contents=contents,
                    config=types.GenerateContentConfig(system_instruction=system or None,
                        temperature=request.temperature, max_output_tokens=request.max_tokens),
                )
            return require_text(response.text)
        except genai_errors.APIError as exc:
            raise ProviderError(exc.code, exc.details) from None
        except genai_errors.UnknownApiResponseError:
            raise ProviderError(502) from None
        except httpx.RequestError:
            raise ProviderError() from None
        finally:
            client.close()


PROVIDERS: dict[str, Provider] = {
    "groq": GroqProvider(), "openrouter": OpenRouterProvider(),
    "gemini": GeminiProvider(), "openai": OpenAIProvider(),
}


async def complete_with_timeout(provider: Provider, key: str, model: str, timeout: float,
                                request: ChatRequest) -> str:
    try:
        async with asyncio.timeout(timeout):
            return await provider.complete(key, model, timeout, request)
    except TimeoutError:
        raise ProviderError() from None
