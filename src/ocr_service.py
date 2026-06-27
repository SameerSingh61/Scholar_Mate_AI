"""OCR helpers for scanned and handwritten PDF pages."""

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import fitz
from openai import OpenAI

from src.config import (
    DEFAULT_OCR_MODE,
    MIN_OCR_TEXT_LENGTH,
    OCR_IMAGE_DIR,
    OCR_MODE_DPI,
    OCR_TEXT_DIR,
    OCR_WORKER_TIMEOUT_SECONDS,
    PADDLE_CACHE_DIR,
    OPENAI_VISION_MODEL_NAME,
)

PADDLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PADDLE_CACHE_DIR))


def get_ocr_dpi(ocr_mode: str) -> int:
    """Return a safe render DPI for the selected OCR mode."""
    return OCR_MODE_DPI.get(ocr_mode, OCR_MODE_DPI[DEFAULT_OCR_MODE])


def render_pdf_page_to_image(pdf_path: Path, page_index: int, ocr_mode: str = DEFAULT_OCR_MODE) -> Path:
    """Render one PDF page to a PNG image for OCR."""
    OCR_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    document = fitz.open(str(pdf_path))
    try:
        page = document.load_page(page_index)
        zoom = get_ocr_dpi(ocr_mode) / 72
        matrix = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        image_path = OCR_IMAGE_DIR / f"{pdf_path.stem}_page_{page_index + 1}_{ocr_mode}.png"
        pixmap.save(str(image_path))
        return image_path
    finally:
        document.close()


def build_ocr_cache_path(pdf_path: Path, page_index: int, ocr_mode: str) -> Path:
    """Create a stable text-cache path for one PDF page and OCR mode."""
    OCR_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    file_stat = pdf_path.stat()
    cache_key = hashlib.sha1(
        f"{pdf_path.resolve()}|{file_stat.st_size}|{file_stat.st_mtime_ns}|{page_index + 1}|{ocr_mode}".encode(
            "utf-8"
        )
    ).hexdigest()
    safe_name = "".join(character if character.isalnum() else "_" for character in pdf_path.stem)
    return OCR_TEXT_DIR / f"{safe_name}_page_{page_index + 1}_{ocr_mode}_{cache_key}.txt"


def read_cached_ocr_text(pdf_path: Path, page_index: int, ocr_mode: str) -> str:
    """Read cached OCR text when this exact page was processed before."""
    cache_path = build_ocr_cache_path(pdf_path, page_index, ocr_mode)

    if not cache_path.exists():
        return ""

    return cache_path.read_text(encoding="utf-8").strip()


def write_cached_ocr_text(pdf_path: Path, page_index: int, ocr_mode: str, text: str) -> None:
    """Save OCR text for future uploads of the same PDF page."""
    cache_path = build_ocr_cache_path(pdf_path, page_index, ocr_mode)
    cache_path.write_text(text.strip(), encoding="utf-8")


def run_paddle_ocr(image_path: Path) -> str:
    """Extract readable text from one image using an isolated PaddleOCR worker."""
    env = os.environ.copy()
    env["PADDLE_PDX_CACHE_HOME"] = str(PADDLE_CACHE_DIR)
    env["PADDLEOCR_DISABLE_AUTO_LOGGING_CONFIG"] = "1"

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.ocr_worker",
                str(image_path),
                str(PADDLE_CACHE_DIR),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=OCR_WORKER_TIMEOUT_SECONDS,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"PaddleOCR timed out after {OCR_WORKER_TIMEOUT_SECONDS} seconds for {image_path.name}."
        ) from error

    if result.returncode != 0:
        stderr_text = result.stderr.strip()
        stdout_text = result.stdout.strip()
        raise RuntimeError(
            "PaddleOCR worker failed. "
            f"Exit code: {result.returncode}. "
            f"Output: {stdout_text or stderr_text or 'No details returned.'}"
        )

    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as error:
        raise RuntimeError(f"PaddleOCR worker returned invalid output: {result.stdout[-500:]}") from error

    if payload.get("error"):
        raise RuntimeError(payload["error"])

    cleaned_text = " ".join(payload.get("text", "").split())

    if len(cleaned_text) < MIN_OCR_TEXT_LENGTH:
        return ""

    return cleaned_text


def get_openai_vision_detail(ocr_mode: str) -> str:
    """Map local OCR quality modes to OpenAI image detail values."""
    if ocr_mode == "fast":
        return "low"

    if ocr_mode == "accurate":
        return "high"

    return "auto"


def run_openai_vision_ocr(image_path: Path, ocr_mode: str = DEFAULT_OCR_MODE) -> str:
    """Extract readable text from one image using an OpenAI vision-capable model."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY. Add it to .env before using OpenAI Vision OCR.")

    image_data = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    image_url = f"data:image/png;base64,{image_data}"
    model_name = os.getenv("OPENAI_VISION_MODEL_NAME", OPENAI_VISION_MODEL_NAME)
    detail = get_openai_vision_detail(ocr_mode)
    client = OpenAI(api_key=api_key)

    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Extract all readable text from this academic notes page. "
                            "Preserve the natural reading order, headings, bullets, equations, "
                            "labels, table text, and diagram annotations. Return only the extracted text. "
                            "If no readable text is present, return an empty string."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": image_url,
                        "detail": detail,
                    },
                ],
            }
        ],
        max_output_tokens=4096,
    )
    cleaned_text = " ".join(getattr(response, "output_text", "").split())

    if len(cleaned_text) < MIN_OCR_TEXT_LENGTH:
        return ""

    return cleaned_text


def extract_text_from_pdf_page_with_ocr(
    pdf_path: Path,
    page_index: int,
    ocr_mode: str = DEFAULT_OCR_MODE,
) -> tuple[str, bool]:
    """Render a PDF page and OCR it, using cached text when available."""
    cached_text = read_cached_ocr_text(pdf_path, page_index, ocr_mode)

    if cached_text:
        return cached_text, True

    image_path = render_pdf_page_to_image(pdf_path, page_index, ocr_mode)
    text = run_paddle_ocr(image_path)

    if text:
        write_cached_ocr_text(pdf_path, page_index, ocr_mode, text)

    return text, False


def extract_text_from_pdf_page_with_openai_vision(
    pdf_path: Path,
    page_index: int,
    ocr_mode: str = DEFAULT_OCR_MODE,
) -> tuple[str, bool]:
    """Render a PDF page and OCR it with OpenAI Vision, using cached text when available."""
    cache_mode = f"openai_vision_{ocr_mode}"
    cached_text = read_cached_ocr_text(pdf_path, page_index, cache_mode)

    if cached_text:
        return cached_text, True

    image_path = render_pdf_page_to_image(pdf_path, page_index, ocr_mode)
    text = run_openai_vision_ocr(image_path, ocr_mode)

    if text:
        write_cached_ocr_text(pdf_path, page_index, cache_mode, text)

    return text, False


def extract_text_from_pdf_page_with_selected_ocr(
    pdf_path: Path,
    page_index: int,
    ocr_mode: str = DEFAULT_OCR_MODE,
    ocr_engine: str = "paddle",
) -> tuple[str, str]:
    """Run the requested OCR engine and return text plus extraction method."""
    if ocr_engine == "openai_vision":
        text, used_cache = extract_text_from_pdf_page_with_openai_vision(pdf_path, page_index, ocr_mode)
        return text, "openai_vision_ocr_cache" if used_cache else "openai_vision_ocr"

    if ocr_engine == "auto":
        text, used_cache = extract_text_from_pdf_page_with_ocr(pdf_path, page_index, ocr_mode)

        if text:
            return text, "paddle_ocr_cache" if used_cache else "paddle_ocr"

        text, used_cache = extract_text_from_pdf_page_with_openai_vision(pdf_path, page_index, ocr_mode)
        return text, "openai_vision_ocr_cache" if used_cache else "openai_vision_ocr"

    text, used_cache = extract_text_from_pdf_page_with_ocr(pdf_path, page_index, ocr_mode)
    return text, "paddle_ocr_cache" if used_cache else "paddle_ocr"
