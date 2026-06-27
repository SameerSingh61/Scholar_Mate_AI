"""Project settings used across the Scholar_Mate AI app."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
OCR_IMAGE_DIR = DATA_DIR / "ocr_pages"
OCR_TEXT_DIR = DATA_DIR / "ocr_text"
PADDLE_CACHE_DIR = DATA_DIR / "paddle_cache"

COLLECTION_NAME = "scholar_mate_notes"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K_RESULTS = 5

OCR_MODE_DPI = {
    "fast": 100,
    "balanced": 130,
    "accurate": 180,
}
OCR_ENGINE_NAMES = {
    "paddle",
    "openai_vision",
    "auto",
}
DEFAULT_OCR_MODE = "balanced"
DEFAULT_OCR_ENGINE = "paddle"
MIN_OCR_TEXT_LENGTH = 20
OCR_WORKER_TIMEOUT_SECONDS = 240

GEMINI_MODEL_NAME = "gemini-2.5-flash"
GEMINI_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.0-flash",
]

OPENAI_MODEL_NAME = "gpt-4o-mini"
OPENAI_VISION_MODEL_NAME = "gpt-4o-mini"
OPENAI_FALLBACK_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
]

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."
