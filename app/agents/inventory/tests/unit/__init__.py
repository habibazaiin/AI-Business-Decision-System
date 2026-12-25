import os

# Ensure unit tests default to GROQ_MAX_RETRIES=0 before llm.py is imported
# so tests never experience provider retry backoff delays.
os.environ.setdefault("GROQ_MAX_RETRIES", "0")
