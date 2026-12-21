# Load and manage the project's environment configuration.

import os
from pathlib import Path

from dotenv import load_dotenv


# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from the root .env file
load_dotenv(PROJECT_ROOT / ".env")


# Groq configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Please configure it in the .env file."
    )


# LLM configuration
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))