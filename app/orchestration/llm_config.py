import os

from dotenv import load_dotenv

load_dotenv()


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    if provider == "gemini" or (not groq_key and gemini_key):
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY is missing.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            temperature=0,
            google_api_key=gemini_key,
        )

    if not groq_key:
        raise ValueError("GROQ_API_KEY or GEMINI_API_KEY is missing.")

    from langchain_groq import ChatGroq

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    return ChatGroq(
        model=model_name,
        temperature=0,
        api_key=groq_key,
        timeout=60,
        max_retries=2,
    )
