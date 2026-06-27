"""Gemini API wrapper used by the app."""

import os

import google.generativeai as genai
from openai import OpenAI

from src.config import (
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL_NAME,
    OPENAI_FALLBACK_MODELS,
    OPENAI_MODEL_NAME,
)


def collect_model_names() -> list[str]:
    """Build a model list from settings and the Gemini API model catalog."""
    preferred_model = os.getenv("GEMINI_MODEL_NAME", GEMINI_MODEL_NAME)
    model_names = [preferred_model]

    for fallback_model in GEMINI_FALLBACK_MODELS:
        if fallback_model not in model_names:
            model_names.append(fallback_model)

    try:
        for model_info in genai.list_models():
            supported_methods = getattr(model_info, "supported_generation_methods", [])
            model_name = getattr(model_info, "name", "")

            if "generateContent" not in supported_methods:
                continue

            short_name = model_name.replace("models/", "")
            if short_name not in model_names:
                model_names.append(short_name)
    except Exception:
        pass

    return model_names


def generate_with_gemini(prompt: str, api_key: str) -> str:
    """Send a prompt to Gemini and return the generated text."""
    if not api_key or not api_key.strip():
        raise ValueError("Missing Gemini API key. Add it in the sidebar before generating answers.")

    genai.configure(api_key=api_key)
    errors = []

    for model_name in collect_model_names():
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            answer = getattr(response, "text", "").strip()

            if answer:
                return answer

            errors.append(f"{model_name}: empty response")
        except Exception as error:
            errors.append(f"{model_name}: {error}")

    error_text = "\n".join(errors)
    raise RuntimeError(f"Gemini could not generate a response with the available models:\n{error_text}")


def collect_openai_model_names() -> list[str]:
    """Build OpenAI model fallback order from settings."""
    preferred_model = os.getenv("OPENAI_MODEL_NAME", OPENAI_MODEL_NAME)
    model_names = [preferred_model]

    for fallback_model in OPENAI_FALLBACK_MODELS:
        if fallback_model not in model_names:
            model_names.append(fallback_model)

    return model_names


def generate_with_openai(prompt: str, api_key: str) -> str:
    """Send a prompt to OpenAI and return the generated text."""
    if not api_key or not api_key.strip():
        raise ValueError("Missing OpenAI API key. Add OPENAI_API_KEY to .env or paste a key in the sidebar.")

    client = OpenAI(api_key=api_key.strip())
    errors = []

    for model_name in collect_openai_model_names():
        try:
            response = client.responses.create(
                model=model_name,
                input=prompt,
            )
            answer = getattr(response, "output_text", "").strip()

            if answer:
                return answer

            errors.append(f"{model_name}: empty response")
        except Exception as error:
            errors.append(f"{model_name}: {error}")

    error_text = "\n".join(errors)
    raise RuntimeError(f"OpenAI could not generate a response with the available models:\n{error_text}")


def generate_text(prompt: str, provider: str, api_key: str) -> str:
    """Route generation to the selected LLM provider."""
    normalized_provider = (provider or "gemini").strip().lower()

    if normalized_provider == "openai":
        return generate_with_openai(prompt, api_key)

    if normalized_provider == "gemini":
        return generate_with_gemini(prompt, api_key)

    raise ValueError("Unsupported AI provider. Choose Gemini or OpenAI.")
