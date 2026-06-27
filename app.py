"""FastAPI backend for Scholar_Mate AI."""

import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import PROJECT_ROOT, UPLOAD_DIR
from src.pdf_loader import count_pdf_pages, load_uploaded_pdfs, save_pdf_bytes
from src.rag_pipeline import answer_question_from_notes, generate_study_material
from src.text_utils import split_pages_into_chunks
from src.vector_store import (
    clear_vector_database,
    get_vector_count,
    store_chunks_in_vector_database,
)


load_dotenv()

app = FastAPI(title="Scholar_Mate AI API")

FRONTEND_DIR = PROJECT_ROOT / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

jobs: dict[str, dict] = {}
jobs_lock = Lock()
latest_job_id: str | None = None


class QuestionRequest(BaseModel):
    """Request body for question answering."""

    question: str
    provider: str | None = None
    api_key: str | None = None


class StudyTaskRequest(BaseModel):
    """Request body for study material generation."""

    task_name: str
    instruction: str
    provider: str | None = None
    api_key: str | None = None


def resolve_provider(provider: str | None = None) -> str:
    """Choose a provider, preferring OpenAI when its .env key is available."""
    normalized_provider = (provider or "").strip().lower()

    if normalized_provider in {"openai", "gemini"}:
        return normalized_provider

    default_provider = os.getenv("DEFAULT_AI_PROVIDER", "").strip().lower()
    if default_provider in {"openai", "gemini"}:
        return default_provider

    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"

    return "gemini"


def get_api_key(provider: str, api_key_from_request: str | None = None) -> str:
    """Use a request key when provided, otherwise use the provider-specific .env key."""
    if api_key_from_request and api_key_from_request.strip():
        return api_key_from_request.strip()

    normalized_provider = resolve_provider(provider)
    env_var_name = "OPENAI_API_KEY" if normalized_provider == "openai" else "GEMINI_API_KEY"
    return os.getenv(env_var_name, "").strip()


def raise_http_error(error: Exception) -> None:
    """Convert normal Python errors into simple API errors."""
    raise HTTPException(status_code=400, detail=str(error)) from error


def get_job_snapshot(job_id: str | None = None) -> dict | None:
    """Return a copy of one job so callers cannot mutate shared state."""
    selected_job_id = job_id or latest_job_id

    if not selected_job_id:
        return None

    with jobs_lock:
        job = jobs.get(selected_job_id)
        return dict(job) if job else None


def update_job(job_id: str, **updates) -> None:
    """Safely update a background indexing job."""
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(updates)


def build_indexing_status() -> dict | None:
    """Return the latest indexing job status for API responses."""
    job = get_job_snapshot()

    if not job:
        return None

    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "indexed_pages": job["indexed_pages"],
        "total_pages": job["total_pages"],
        "current_page": job["current_page"],
        "message": job["message"],
    }


def store_pages_in_vector_database(pages: list[dict]) -> tuple[int, int]:
    """Chunk extracted pages and append them to ChromaDB."""
    chunks = split_pages_into_chunks(pages)
    chunk_count = store_chunks_in_vector_database(chunks)
    ocr_page_count = sum(
        1
        for page in pages
        if page.get("extraction_method", "").startswith(("paddle_ocr", "openai_vision_ocr"))
    )
    return chunk_count, ocr_page_count


def process_page_batch(
    saved_paths: list[Path],
    start_page: int,
    end_page: int,
    ocr_mode: str,
    ocr_engine: str,
) -> tuple[int, int, int]:
    """Extract, chunk, embed, and store a page batch."""
    pages = load_uploaded_pdfs(
        saved_pdf_paths=saved_paths,
        start_page=start_page,
        end_page=end_page,
        ocr_mode=ocr_mode,
        ocr_engine=ocr_engine,
    )
    chunk_count, ocr_page_count = store_pages_in_vector_database(pages)
    return len(pages), chunk_count, ocr_page_count


def continue_background_indexing(
    job_id: str,
    saved_paths: list[Path],
    next_page: int,
    end_page: int,
    ocr_mode: str,
    ocr_engine: str,
    batch_size: int,
) -> None:
    """Process remaining pages in small batches after the first answer-ready batch."""
    try:
        current_start = next_page

        while current_start <= end_page:
            current_end = min(current_start + batch_size - 1, end_page)
            update_job(
                job_id,
                status="running",
                current_page=current_start,
                message=f"Indexing pages {current_start}-{current_end}",
            )

            page_count, chunk_count, ocr_page_count = process_page_batch(
                saved_paths=saved_paths,
                start_page=current_start,
                end_page=current_end,
                ocr_mode=ocr_mode,
                ocr_engine=ocr_engine,
            )

            job = get_job_snapshot(job_id) or {}
            update_job(
                job_id,
                indexed_pages=min(end_page, job.get("indexed_pages", 0) + page_count),
                chunk_count=job.get("chunk_count", 0) + chunk_count,
                ocr_page_count=job.get("ocr_page_count", 0) + ocr_page_count,
                message=f"Indexed pages up to {current_end}",
            )
            current_start = current_end + 1

        update_job(
            job_id,
            status="complete",
            current_page=end_page,
            indexed_pages=end_page,
            message="Background indexing complete.",
        )
    except Exception as error:
        update_job(job_id, status="failed", message=str(error))


@app.get("/")
def home() -> FileResponse:
    """Serve the vanilla JavaScript frontend."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    """Return whether notes are already stored in the vector database."""
    chunk_count = get_vector_count()
    return {
        "notes_ready": chunk_count > 0,
        "chunk_count": chunk_count,
        "has_api_key": bool(os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()),
        "providers": {
            "gemini": {
                "has_api_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
                "model": os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash"),
            },
            "openai": {
                "has_api_key": bool(os.getenv("OPENAI_API_KEY", "").strip()),
                "model": os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini"),
                "vision_model": os.getenv("OPENAI_VISION_MODEL_NAME", os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")),
            },
        },
        "indexing_status": build_indexing_status(),
    }


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    """Return progress for a background indexing job."""
    job = get_job_snapshot(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return job


@app.post("/api/upload")
async def upload_notes(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    start_page: int | None = Form(None),
    end_page: int | None = Form(None),
    ocr_mode: str = Form("balanced"),
    ocr_engine: str = Form("paddle"),
    smart_background: bool = Form(False),
    initial_batch_size: int = Form(5),
    background_batch_size: int = Form(5),
) -> dict:
    """Receive PDFs, extract text, chunk text, embed chunks, and store vectors."""
    global latest_job_id

    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

    try:
        clear_vector_database()
        latest_job_id = None

        saved_paths = []
        for uploaded_file in files:
            file_bytes = await uploaded_file.read()
            saved_path = save_pdf_bytes(uploaded_file.filename or "uploaded.pdf", file_bytes, UPLOAD_DIR)
            saved_paths.append(saved_path)

        total_pages_by_file = {pdf_path.name: count_pdf_pages(pdf_path) for pdf_path in saved_paths}
        total_pdf_pages = sum(total_pages_by_file.values())
        requested_start_page = start_page or 1
        requested_end_page = end_page or max(total_pages_by_file.values())

        if initial_batch_size < 1:
            raise ValueError("Initial batch size must be 1 or greater.")

        if background_batch_size < 1:
            raise ValueError("Background batch size must be 1 or greater.")

        if smart_background:
            first_batch_end = min(requested_start_page + initial_batch_size - 1, requested_end_page)
            page_count, chunk_count, ocr_page_count = process_page_batch(
                saved_paths=saved_paths,
                start_page=requested_start_page,
                end_page=first_batch_end,
                ocr_mode=ocr_mode,
                ocr_engine=ocr_engine,
            )

            job_id = str(uuid4())
            latest_job_id = job_id

            with jobs_lock:
                jobs[job_id] = {
                    "job_id": job_id,
                    "status": "running" if first_batch_end < requested_end_page else "complete",
                    "file_count": len(saved_paths),
                    "total_pages": requested_end_page,
                    "indexed_pages": first_batch_end,
                    "current_page": first_batch_end,
                    "chunk_count": chunk_count,
                    "ocr_page_count": ocr_page_count,
                    "ocr_mode": ocr_mode,
                    "ocr_engine": ocr_engine,
                    "message": "First batch is ready. You can ask questions now.",
                }

            if first_batch_end < requested_end_page:
                background_tasks.add_task(
                    continue_background_indexing,
                    job_id,
                    saved_paths,
                    first_batch_end + 1,
                    requested_end_page,
                    ocr_mode,
                    ocr_engine,
                    background_batch_size,
                )
            else:
                update_job(job_id, message="All selected pages are indexed.")

            return {
                "message": "First batch processed. Background indexing is running.",
                "job_id": job_id,
                "smart_background": True,
                "chunk_count": chunk_count,
                "page_count": page_count,
                "file_count": len(saved_paths),
                "ocr_page_count": ocr_page_count,
                "ocr_mode": ocr_mode,
                "ocr_engine": ocr_engine,
                "start_page": requested_start_page,
                "end_page": requested_end_page,
                "total_pdf_pages": total_pdf_pages,
                "indexed_pages": first_batch_end,
            }

        pages = load_uploaded_pdfs(
            saved_pdf_paths=saved_paths,
            start_page=start_page,
            end_page=end_page,
            ocr_mode=ocr_mode,
            ocr_engine=ocr_engine,
        )
        chunk_count, ocr_page_count = store_pages_in_vector_database(pages)

        return {
            "message": "Notes processed successfully.",
            "chunk_count": chunk_count,
            "page_count": len(pages),
            "file_count": len(saved_paths),
            "ocr_page_count": ocr_page_count,
            "ocr_mode": ocr_mode,
            "ocr_engine": ocr_engine,
            "start_page": start_page,
            "end_page": end_page,
            "total_pdf_pages": total_pdf_pages,
            "smart_background": False,
        }
    except Exception as error:
        raise_http_error(error)


@app.post("/api/ask")
def ask_question(request: QuestionRequest) -> dict:
    """Answer a student question using retrieved note chunks."""
    try:
        provider = resolve_provider(request.provider)
        answer, sources = answer_question_from_notes(
            question=request.question,
            provider=provider,
            api_key=get_api_key(provider, request.api_key),
        )
        return {"answer": answer, "sources": sources, "indexing_status": build_indexing_status()}
    except Exception as error:
        raise_http_error(error)


@app.post("/api/study-task")
def study_task(request: StudyTaskRequest) -> dict:
    """Generate summary, exam answer, short notes, MCQs, or viva questions."""
    try:
        provider = resolve_provider(request.provider)
        answer = generate_study_material(
            task_name=request.task_name,
            instruction=request.instruction,
            provider=provider,
            api_key=get_api_key(provider, request.api_key),
        )
        return {"answer": answer}
    except Exception as error:
        raise_http_error(error)
