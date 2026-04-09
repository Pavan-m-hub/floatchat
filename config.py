# config.py
import os
from pathlib import Path

# Directories for FAISS and data
BASE_DIR = Path(__file__).parent

PERSIST_DIR = BASE_DIR / "faiss_db_proto"
PERSIST_DIR.mkdir(exist_ok=True)

INDEX_PATH = PERSIST_DIR / "faiss_index.bin"
META_PATH = PERSIST_DIR / "meta.json"

DATA_ROOT = BASE_DIR / "nc_uploads"
DATA_ROOT.mkdir(exist_ok=True)  # safe: does nothing if already exists

# Time safety
SAFE_MIN_YEAR = 1900
SAFE_MAX_YEAR = 2100

# Gemini API key (set it via environment variable)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# TTS / static files
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
