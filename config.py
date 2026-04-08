"""
Configuration module for Debales AI Chatbot.
Loads environment variables and provides centralized config.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "")

# Model Settings
LLM_MODEL = "gemini-2.0-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"

# RAG Settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 4

# SERP Settings
SERP_NUM_RESULTS = 3

# Debales AI Pages to Scrape
DEBALES_URLS = [
    "https://debales.ai",
    "https://debales.ai/ai-agent",
    "https://debales.ai/ecommerce",
    "https://debales.ai/logistics",
    "https://debales.ai/integrations",
    "https://debales.ai/case-studies",
    "https://debales.ai/blog",
]

# Data paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SCRAPED_DATA_PATH = os.path.join(DATA_DIR, "debales_content.json")
VECTORSTORE_PATH = os.path.join(DATA_DIR, "faiss_index")


def validate_config():
    """Validate that required API keys are set."""
    errors = []
    if not GEMINI_API_KEY:
        errors.append("GEMINI_API_KEY is not set in .env file")
    if not SERPAPI_API_KEY:
        errors.append("SERPAPI_API_KEY is not set in .env file")
    if errors:
        raise ValueError(
            "Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors)
        )
