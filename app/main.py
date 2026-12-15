from fastapi import FastAPI

from app.config import get_settings
from app.router import LLMRouter
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(title="Kisan Sathi API")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    return await LLMRouter(get_settings()).complete(request)
