import logging
from fastapi import HTTPException

from app.config import Settings
from app.providers import PROVIDERS, ProviderError, complete_with_timeout, error_fields
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

def rejection_reason(body: object) -> str:
    error = error_fields(body)
    code = error.get("code")
    param = error.get("param")
    known_codes = {"model_not_found", "context_length_exceeded", "unsupported_parameter", "invalid_value"}
    known_params = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens"}
    parts = [value for value, allowed in ((code, known_codes), (param, known_params))
             if isinstance(value, str) and value in allowed]
    message = error.get("message")
    if isinstance(message, str):
        lowered = message.lower()
        if "last message role must be" in lowered:
            parts.append("invalid_last_message_role")
        if "must contain a user message" in lowered:
            parts.append("user_message_required")
        if not parts:
            for field in ("max_completion_tokens", "max_tokens", "temperature", "messages", "model"):
                if field in lowered:
                    parts.append(field)
                    break
    return ", ".join(parts) or "unknown"


class LLMRouter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def complete(self, request: ChatRequest) -> ChatResponse:
        providers = []
        names = (name.strip().lower() for name in self.settings.provider_order.split(","))
        for name in dict.fromkeys(names):
            if name not in PROVIDERS:
                continue
            key = getattr(self.settings, f"{name}_api_key")
            model = getattr(self.settings, f"{name}_model")
            if key and model:
                providers.append((name, key, model))

        if not providers:
            raise HTTPException(status_code=503, detail="No LLM providers configured")

        for name, key, model in providers:
            try:
                content = await complete_with_timeout(PROVIDERS[name], key, model,
                                                      self.settings.provider_timeout, request)
            except ProviderError as exc:
                status = exc.status
                if exc.retryable:
                    logger.warning("LLM provider %s returned HTTP %s", name, status)
                    continue
                reason = rejection_reason(exc.body)
                logger.warning("LLM provider %s returned HTTP %s (%s)", name, status, reason)
                raise HTTPException(
                    status_code=502,
                    detail=f"LLM provider {name} rejected the request (HTTP {status}, {reason})",
                ) from None

            return ChatResponse(content=content, provider=name, model=model)
        raise HTTPException(status_code=503, detail="All configured LLM providers unavailable")
