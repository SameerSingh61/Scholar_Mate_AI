"""Prompt templates that keep Gemini grounded in the uploaded notes."""

from src.config import NOT_FOUND_MESSAGE


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with source labels."""
    context_parts = []

    for chunk in chunks:
        source = (
            f"Source: {chunk['source_file']}, "
            f"Page: {chunk['page_number']}, "
            f"Chunk: {chunk['chunk_id']}"
        )
        context_parts.append(f"{source}\nContent: {chunk['text']}")

    return "\n\n---\n\n".join(context_parts)


def question_answer_prompt(question: str, chunks: list[dict]) -> str:
    """Create the strict RAG prompt for normal question answering."""
    context = build_context(chunks)

    return f"""
You are Scholar_Mate AI, an academic notes assistant.

Rules:
1. Answer only from the provided document context.
2. If the answer is not present in the context, reply exactly:
{NOT_FOUND_MESSAGE}
3. Do not use outside knowledge.
4. Keep the answer clear and student-friendly.
5. Mention the page numbers used at the end.

Document context:
{context}

Student question:
{question}

Final answer:
""".strip()


def study_task_prompt(task_name: str, instruction: str, notes_context: str) -> str:
    """Create prompts for summary, exam answers, short notes, MCQs, and viva."""
    return f"""
You are Scholar_Mate AI, an academic notes assistant.

Task: {task_name}

Rules:
1. Use only the uploaded notes context below.
2. Do not add outside facts.
3. If the notes do not contain enough information, say:
{NOT_FOUND_MESSAGE}
4. Keep the output useful for students.

Instruction:
{instruction}

Uploaded notes context:
{notes_context}

Output:
""".strip()
