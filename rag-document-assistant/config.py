"""Environment-backed defaults for the document assistant."""

import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

DEFAULT_MODEL = os.getenv(
    "OLLAMA_MODEL" if LLM_PROVIDER == "ollama" else "GROQ_MODEL",
    "llama3.2" if LLM_PROVIDER == "ollama" else "openai/gpt-oss-20b",
)

DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
DEFAULT_RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))