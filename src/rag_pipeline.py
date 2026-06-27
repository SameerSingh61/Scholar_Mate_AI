"""High-level functions that connect retrieval with Gemini generation."""

from src.llm_service import generate_text
from src.prompts import question_answer_prompt, study_task_prompt
from src.vector_store import get_all_stored_chunks, search_relevant_chunks


def answer_question_from_notes(question: str, provider: str, api_key: str) -> tuple[str, list[dict]]:
    """Retrieve relevant chunks and generate an answer from those chunks."""
    relevant_chunks = search_relevant_chunks(question)
    prompt = question_answer_prompt(question, relevant_chunks)
    answer = generate_text(prompt, provider, api_key)
    return answer, relevant_chunks


def generate_study_material(task_name: str, instruction: str, provider: str, api_key: str) -> str:
    """Generate summaries, exam answers, notes, MCQs, or viva questions."""
    notes_context = get_all_stored_chunks()
    prompt = study_task_prompt(task_name, instruction, notes_context)
    return generate_text(prompt, provider, api_key)
