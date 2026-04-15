"""LLM client adapters and provider factory."""

from __future__ import annotations

import time
from typing import Callable, Optional, TypeVar

from google import genai
from openai import OpenAI

from core_types import ChatHistory, LLMClient


T = TypeVar("T")

RESOURCE_RETRY_WAIT_SECONDS = 10
RESOURCE_RETRY_MAX_ATTEMPTS = 5


def _build_gemini_messages(prompt: str, chat_history: Optional[ChatHistory]) -> list[dict]:
    """Build Gemini API message format with role and parts."""
    messages: list[dict] = []
    if chat_history:
        for pair in chat_history:
            question = pair["question"].strip()
            answer = pair["answer"].strip()
            if question:
                messages.append({"role": "user", "parts": [{"text": question}]})
            if answer:
                messages.append({"role": "model", "parts": [{"text": answer}]})
    messages.append({"role": "user", "parts": [{"text": prompt}]})
    return messages


def _build_chat_messages(prompt: str, chat_history: Optional[ChatHistory]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if chat_history:
        for pair in chat_history:
            question = pair["question"].strip()
            answer = pair["answer"].strip()
            if question:
                messages.append({"role": "user", "content": question})
            if answer:
                messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": prompt})
    return messages


def _is_resource_exhausted_text(error_text: str) -> bool:
    normalized = error_text.strip().lower()
    indicators = (
        "resource exhausted",
        "429",
        "too many requests",
        "rate limit",
        "quota",
        "retry later",
    )
    return any(indicator in normalized for indicator in indicators)


def _call_with_resource_retry(operation: Callable[[], T]) -> T:
    for attempt in range(1, RESOURCE_RETRY_MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            if (
                _is_resource_exhausted_text(str(error))
                and attempt < RESOURCE_RETRY_MAX_ATTEMPTS
            ):
                sleep_for = (
                    RESOURCE_RETRY_WAIT_SECONDS
                    if attempt == 1
                    else RESOURCE_RETRY_WAIT_SECONDS * 2
                )
                time.sleep(sleep_for)
                continue
            raise


class GeminiClientAdapter:
    """Adapter for Google Gemini client."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        messages = _build_gemini_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=messages,
            )
        )
        return (response.text or "").strip()

    def generate_stream(self, prompt: str, chat_history: Optional[ChatHistory] = None):
        messages = _build_gemini_messages(prompt, chat_history)
        stream = _call_with_resource_retry(
            lambda: self._client.models.generate_content_stream(
                model=self._model,
                contents=messages,
            )
        )
        for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text


class GroqClientAdapter:
    """Adapter for Groq client."""

    def __init__(self, api_key: str, model: str) -> None:
        from groq import Groq

        self._client = Groq(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        messages = _build_chat_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.chat.completions.create(
                model=self._model,
                messages=messages,
            )
        )
        content = response.choices[0].message.content
        return (content or "").strip()

    def generate_stream(self, prompt: str, chat_history: Optional[ChatHistory] = None):
        messages = _build_chat_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                stream=True,
            )
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class LocalVLLMClientAdapter:
    """Adapter for local vLLM server (OpenAI-compatible)."""

    def __init__(self, model: str, base_url: str) -> None:
        self._client = OpenAI(api_key="local-server", base_url=base_url)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        messages = _build_chat_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0,
            )
        )
        return (response.choices[0].message.content or "").strip()

    def generate_stream(self, prompt: str, chat_history: Optional[ChatHistory] = None):
        messages = _build_chat_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0,
                stream=True,
            )
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def get_llm_client(
    provider: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
) -> LLMClient:
    """Get a provider-specific LLM client adapter."""
    normalized_provider = provider.strip().lower()
    if normalized_provider == "gemini":
        return GeminiClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "groq":
        return GroqClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "local":
        return LocalVLLMClientAdapter(model=model, base_url=base_url)
    raise ValueError(f"Unsupported LLM provider: {provider}")
