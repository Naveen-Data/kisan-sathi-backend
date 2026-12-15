from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    provider_order: str = "groq,openrouter,gemini,openai"
    provider_timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    groq_api_key: str = Field(default="", repr=False)
    groq_model: str = ""
    openrouter_api_key: str = Field(default="", repr=False)
    openrouter_model: str = ""
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = ""
    openai_api_key: str = Field(default="", repr=False)
    openai_model: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
