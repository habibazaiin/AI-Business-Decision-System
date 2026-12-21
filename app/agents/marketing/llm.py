
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def get_marketing_llm() -> ChatOpenAI:
    """
    Create the LLM instance for the Marketing Agent.

    Provider: OpenRouter
    Model: NVIDIA Nemotron 3.5 Super VL (Free)
    """

    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv(
        "MARKETING_MODEL",
        "nvidia/nemotron-3.5-super-vl:free",
    )

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing from environment variables."
        )

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        timeout=60,
        max_retries=2,
    )

    return llm
