
"""Configuration management for local and cloud environments."""

import os

import streamlit as st
from dotenv import load_dotenv

# Load environment variables from the local .env file
load_dotenv()


def get_setting(key: str, default=None):
    """
    Retrieve configuration from Streamlit Secrets first,
    then fall back to environment variables.
    """
    try:
        if key in st.secrets:
            value = st.secrets[key]
            if value is not None:
                return value
    except (KeyError, FileNotFoundError, RuntimeError):
        pass

    return os.getenv(key, default)


# --------------------------------------------------
# LLM Provider Configuration
# --------------------------------------------------

LLM_PROVIDER = str(
    get_setting("LLM_PROVIDER", "ollama")
).strip().lower()

if LLM_PROVIDER == "groq":
    DEFAULT_MODEL = str(
        get_setting("GROQ_MODEL", "openai/gpt-oss-20b")
    ).strip()

elif LLM_PROVIDER == "ollama":
    DEFAULT_MODEL = str(
        get_setting("OLLAMA_MODEL", "llama3.2")
    ).strip()

else:
    raise ValueError(
        f"Unsupported LLM provider: {LLM_PROVIDER}. "
        "Choose either 'groq' or 'ollama'."
    )


# --------------------------------------------------
# API Configuration
# --------------------------------------------------

GROQ_API_KEY = get_setting("GROQ_API_KEY")

if GROQ_API_KEY is not None:
    GROQ_API_KEY = str(GROQ_API_KEY).strip()


# --------------------------------------------------
# Document Processing Configuration
# --------------------------------------------------

DEFAULT_CHUNK_SIZE = int(
    get_setting("CHUNK_SIZE", "1000")
)

DEFAULT_CHUNK_OVERLAP = int(
    get_setting("CHUNK_OVERLAP", "150")
)

DEFAULT_RETRIEVAL_K = int(
    get_setting("RETRIEVAL_K", "4")
)


# --------------------------------------------------
# Configuration Validation
# --------------------------------------------------

if not DEFAULT_MODEL:
    raise ValueError("Language model name cannot be empty.")

if DEFAULT_CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")

if not 0 <= DEFAULT_CHUNK_OVERLAP < DEFAULT_CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be non-negative "
        "and smaller than CHUNK_SIZE."
    )

if DEFAULT_RETRIEVAL_K <= 0:
    raise ValueError("RETRIEVAL_K must be greater than zero.")
