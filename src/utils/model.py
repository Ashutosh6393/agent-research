from functools import lru_cache

from dotenv import load_dotenv
from langchain_xai import ChatXAI


@lru_cache(maxsize=8)
def llm(*, timeout=None, max_tokens=None):
    load_dotenv()
    return ChatXAI(model="grok-4", temperature=0, timeout=timeout, max_tokens=max_tokens, max_retries=0)

