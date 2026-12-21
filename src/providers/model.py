from functools import lru_cache

from langchain_xai import ChatXAI

from src.config import get_settings


@lru_cache(maxsize=8)
def llm(*, timeout=None, max_tokens=None):
    settings = get_settings()
    return ChatXAI(model=settings.xai_model, api_key=settings.xai_api_key, temperature=0,
                   timeout=timeout, max_tokens=max_tokens, max_retries=0)
