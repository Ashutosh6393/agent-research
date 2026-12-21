from functools import cache

from dotenv import load_dotenv
from langchain_xai import ChatXAI


@cache
def llm():
    load_dotenv()
    return ChatXAI(model="grok-4", temperature=0)

