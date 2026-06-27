---
title: Scholar Mate AI
emoji: "📚"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
app_file: app.py
base_path: /
fullWidth: true
pinned: false
startup_duration_timeout: 1h
suggested_hardware: cpu-upgrade
short_description: RAG notes assistant with OCR and AI answers.
tags:
  - rag
  - fastapi
  - docker
  - chromadb
  - openai
  - gemini
  - ocr
  - pdf
  - education
  - study-assistant
---

# Scholar_Mate AI: RAG-Based Academic Notes Assistant

Scholar_Mate AI is a beginner-friendly RAG project. It uses a vanilla JavaScript frontend and a Python FastAPI backend. Students can upload typed PDFs, scanned PDFs, and clear handwritten PDF notes, then ask questions, summarize notes, generate exam answers, create short notes, generate MCQs, and prepare viva questions.

The answer must come only from uploaded notes. If the uploaded notes do not contain the answer, the assistant is instructed to say:

> I could not find this information in the uploaded document.

## Project Metadata

| Field | Details |
| --- | --- |
| Project name | Scholar_Mate AI |
| Category | RAG-based academic notes assistant |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | Vanilla HTML, CSS, JavaScript |
| Vector database | ChromaDB |
| Embeddings | SentenceTransformers `sentence-transformers/all-MiniLM-L6-v2` |
| LLM providers | Gemini, OpenAI |
| OCR engines | PaddleOCR, OpenAI Vision OCR, Auto OCR |
| Supported uploads | Typed PDFs, scanned PDFs, clear handwritten PDF notes |
| Main features | Upload notes, ask questions, summarize, exam answers, short notes, MCQs, viva questions |
| Deployment | Local Python environment or Docker Compose |
| Runtime entrypoint | `uvicorn app:app --host 0.0.0.0 --port 7860` |
| Environment file | `.env` |
| Persistent data | `data/uploads`, `data/chroma_db`, `data/ocr_pages`, `data/ocr_text`, `data/paddle_cache`, `data/hf_cache` |

## Folder Structure

```text
Scholar_Mate/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .env.example
|-- frontend/
|   |-- index.html
|   |-- styles.css
|   `-- script.js
|-- data/
|   |-- uploads/
|   `-- chroma_db/
`-- src/
    |-- __init__.py
    |-- config.py
    |-- pdf_loader.py
    |-- text_utils.py
    |-- vector_store.py
    |-- prompts.py
    |-- llm_service.py
    `-- rag_pipeline.py
```

## What Each File Does

`app.py` is the FastAPI backend. It serves the frontend and provides API routes for uploading notes, asking questions, and generating study material.

`frontend/index.html` contains the page structure for the browser app.

`frontend/styles.css` contains all styling for the vanilla web interface.

`frontend/script.js` contains all browser logic. It switches pages, sends uploads to the backend, asks questions, shows answers, and displays source chunks.

`src/config.py` stores shared settings such as folder paths, chunk size, embedding model name, ChromaDB collection name, and Gemini model name.

`src/pdf_loader.py` validates PDF uploads, saves them into `data/uploads`, and extracts text page by page using `pypdf`.

`src/ocr_service.py` renders scanned PDF pages as images and uses PaddleOCR, OpenAI Vision, or Auto OCR to extract text when normal PDF text extraction finds nothing.

`src/text_utils.py` uses LangChain's `RecursiveCharacterTextSplitter` to split long page text into smaller chunks.

`src/vector_store.py` loads the SentenceTransformer embedding model, converts chunks into embeddings, stores them in ChromaDB, and performs similarity search.

`src/prompts.py` contains strict prompt templates that tell Gemini to answer only from uploaded notes.

`src/llm_service.py` connects to Gemini or OpenAI. It uses the selected provider, the model in `.env`, and configured fallbacks.

`src/rag_pipeline.py` connects retrieval and generation.

## Installation Steps

1. Open a terminal in this project folder.

2. Create a virtual environment:

```bash
python3 -m venv .venv
```

3. Activate the virtual environment:

```bash
source .venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Create a `.env` file:

```bash
cp .env.example .env
```

6. Add your Gemini or OpenAI API key in `.env`:

```text
GEMINI_API_KEY=your_real_gemini_api_key_here
GEMINI_MODEL_NAME=gemini-2.5-flash
OPENAI_API_KEY=your_real_openai_api_key_here
OPENAI_MODEL_NAME=gpt-4o-mini
OPENAI_VISION_MODEL_NAME=gpt-4o-mini
ANONYMIZED_TELEMETRY=False
```

You can use either provider. In the sidebar, choose Gemini or OpenAI. If the key input is empty, the backend uses `GEMINI_API_KEY` for Gemini or `OPENAI_API_KEY` for OpenAI from `.env`.

For scanned or handwritten PDFs, the app can use PaddleOCR locally, OpenAI Vision through your OpenAI key, or Auto mode. Large scanned PDFs can take time because every page is rendered and read as an image.

The upload screen includes controls for large PDFs:

- **Start page** and **End page**: process a smaller range, such as pages 1-10.
- **Fast OCR**: quicker, lower image quality.
- **Balanced OCR**: default setting.
- **Accurate OCR**: slower, higher image quality for difficult handwriting.
- **OCR engine**: choose PaddleOCR, OpenAI Vision, or Auto. Auto tries PaddleOCR first and falls back to OpenAI Vision when local OCR cannot read enough text.
- **Smart background indexing**: indexes the first few pages immediately, lets the user ask questions, and continues indexing the remaining pages in the background.
- **OCR text cache**: once a scanned page is OCRed, the extracted text is saved and reused on future uploads of the same page, mode, and engine.

7. Run the FastAPI server:

```bash
uvicorn app:app --reload
```

8. Open the app:

```text
http://127.0.0.1:8000
```

If your terminal still points to Anaconda tools, run the server with the virtual environment path:

```bash
.venv/bin/uvicorn app:app --reload
```

## Run With Docker

Make sure your `.env` file exists first:

```bash
cp .env.example .env
```

Add your API keys to `.env`, then build and start the app:

```bash
docker compose up --build
```

Open the app:

```text
http://127.0.0.1:8000
```

Run in the background:

```bash
docker compose up -d --build
```

View logs:

```bash
docker compose logs -f
```

Stop the app:

```bash
docker compose down
```

The Docker setup mounts local `data/` folders into the container so uploads, ChromaDB, OCR text, PaddleOCR cache, and Hugging Face model cache persist between container restarts. The `.env` file is loaded at runtime through Docker Compose and is not copied into the image.

## Step-by-Step Execution Guide

1. Start the FastAPI server.
2. Open `http://127.0.0.1:8000`.
3. Go to **Upload Notes**.
4. Upload one or more PDF files.
5. For large PDFs, enter a start page and end page, then choose an OCR mode and OCR engine.
6. Keep **Smart background indexing** enabled for large scanned or handwritten PDFs.
7. Click **Process uploaded notes**.
8. The backend processes the first batch and stores it in ChromaDB.
9. You can start asking questions while the remaining pages continue indexing.
10. The progress panel shows indexed pages and background job status.
11. Select **Gemini** or **OpenAI** in the sidebar.
12. Go to **Ask Questions**.
13. Type a question about the uploaded notes.
14. The app retrieves the most relevant chunks indexed so far.
15. The selected AI provider receives the retrieved chunks and your question.
16. The final answer and source context are shown in the browser.

## How RAG Works in This Project

RAG means Retrieval-Augmented Generation.

In this project:

1. **Upload**: The student uploads PDF notes in the browser.
2. **Extract**: FastAPI receives the PDFs and `pypdf` extracts readable text page by page.
3. **OCR fallback**: If a page is scanned or handwritten and has no embedded text, PyMuPDF renders it as an image and the selected OCR engine extracts text from that image.
4. **Chunk**: LangChain splits long text into smaller chunks.
5. **Embed**: SentenceTransformers converts each chunk into a numerical vector.
6. **Store**: ChromaDB stores the vectors with source metadata like file name, page number, and extraction method.
7. **Retrieve**: The user question is converted into an embedding and compared with stored chunks.
8. **Generate**: The best chunks and question are sent to the selected AI provider.
9. **Ground**: The prompt tells the selected AI provider to answer only from retrieved context.
10. **Reference**: The frontend displays page numbers and chunk text used for the answer.

## Important API Flow

When PDFs are uploaded:

```text
POST /api/upload
-> save_pdf_bytes()
-> process first batch
-> store first chunks in ChromaDB
-> continue remaining batches in background when smart indexing is enabled
```

When progress is checked:

```text
GET /api/jobs/{job_id}
-> returns status, indexed pages, total pages, chunks, and current message
```

When a question is asked:

```text
POST /api/ask
-> answer_question_from_notes()
-> search_relevant_chunks()
-> question_answer_prompt()
-> generate_text()
```

When study material is generated:

```text
POST /api/study-task
-> generate_study_material()
-> get_all_stored_chunks()
-> study_task_prompt()
-> generate_text()
```

## Sample Questions for Testing

- What is the main topic of these notes?
- Explain the most important concept in simple words.
- List the key points from chapter 1.
- What definitions are given in the uploaded notes?
- Which topics are important for exams?
- Generate 5 MCQs from these notes.
- Create viva questions from this chapter.

## Error Handling Included

The app handles:

- No file uploaded.
- Wrong file type.
- Empty PDFs.
- Scanned PDFs with no readable text.
- Clear handwritten notes through PaddleOCR or OpenAI Vision fallback.
- Missing Gemini or OpenAI API key.
- Asking questions before processing notes.
- Gemini/OpenAI model fallback when one model is unavailable.

## Handwritten Notes Support

The app supports clear handwritten notes through PaddleOCR fallback, OpenAI Vision OCR, or Auto mode.

Best results come from:

- Clear dark handwriting.
- Good lighting.
- Straight pages.
- High-resolution scans.
- One language per page where possible.

Very messy handwriting, shadows, tilted photos, and crowded diagrams may reduce OCR accuracy. For very large handwritten PDFs, process page ranges first, for example pages 1-10, then 11-20. Splitting the PDF into smaller chapters is also helpful.

OCR text is cached in `data/ocr_text`. If you process the same PDF page again with the same OCR mode and engine, the app reuses cached text instead of running OCR again.

PaddleOCR runs in a separate worker process. This protects the FastAPI server from native PaddlePaddle crashes on macOS. If an OCR worker fails, the app should show an OCR error instead of closing the whole Python app.

## Future Improvements

- Improve OCR with handwriting-specific preprocessing and page-level progress updates.
- Support PPTX, DOCX, and TXT files.
- Add user login and separate vector databases per user.
- Add chat history.
- Add downloadable summaries and MCQ sheets.
- Add better reranking for retrieved chunks.
- Add citation links that jump to exact PDF pages.
- Add local LLM or Ollama options.
- Add automatic topic detection.
- Add evaluation using test questions and expected answers.

## Interview Explanation

Scholar_Mate AI is a RAG-based academic assistant. It solves the problem of searching through large notes manually. A student uploads PDF notes and asks questions from them.

The backend extracts text from PDFs, splits it into chunks, creates embeddings using SentenceTransformers, and stores the embeddings in ChromaDB. When the user asks a question, the question is embedded and compared with stored chunks. The most relevant chunks are sent to Gemini or OpenAI with a strict prompt. The selected provider generates an answer only from the retrieved context.

This reduces hallucination because the LLM is grounded in uploaded notes. The app also shows source references such as file name, page number, and chunk text, so students can verify the answer.
