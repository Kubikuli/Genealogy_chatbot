"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/clients.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    LLM client adapters for all supported providers and provider factory.
"""


from __future__ import annotations
import time
from typing import Callable, Optional, Any
from google import genai
from openai import OpenAI

from .types import ChatHistory, LLMClient


# Base wait time and max retries in case of resource exhaustion errors (API rate limiting)
RESOURCE_RETRY_WAIT_SECONDS = 10
RESOURCE_RETRY_MAX_ATTEMPTS = 5


def _build_gemini_messages(prompt: str, chat_history: Optional[ChatHistory]) -> list[dict]:
    """Builds a chat history in expected Gemini format with roles and parts."""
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
    """Build OpenAI-compatible message format with role and content."""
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
    """
    Check if an error message indicates resource exhaustion or rate limiting.
    Returns True if the error indicates being rate limited.
    """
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


def _call_with_resource_retry(operation: Callable[[], Any]) -> Any:
    """Execute an operation with retry logic.

    Automatically retries on rate limiting or resource exhaustion errors,
    with exponential backoff that doubles the wait time with each retry.

    Args:
        operation: Callable that performs the operation to retry.

    Returns:
        The result of the operation if successful.

    Raises:
        Exception: Re-raises the original exception if max retries exceeded or error is not resource-related.
    """
    for attempt in range(1, RESOURCE_RETRY_MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            if (
                _is_resource_exhausted_text(str(error))
                and attempt < RESOURCE_RETRY_MAX_ATTEMPTS
            ):
                sleep_for = RESOURCE_RETRY_WAIT_SECONDS * (2 ** (attempt - 1))
                time.sleep(sleep_for)
                continue
            raise


class GeminiClientAdapter:
    """Adapter for Google Gemini client."""

    def __init__(self, api_key: str, model: str) -> None:
        """Initialize Gemini client adapter."""
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        """Generate a response.

        Returns:    The model's generated response text.
        """
        messages = _build_gemini_messages(prompt, chat_history)
        response = _call_with_resource_retry(
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=messages,
            )
        )
        return (response.text or "").strip()

    def generate_stream(self, prompt: str, chat_history: Optional[ChatHistory] = None):
        """Stream a continuous response.

        Yields:
            Text chunks from the model response.
        """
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
        """Initialize Groq client adapter."""
        from groq import Groq

        self._client = Groq(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        """Generate a response from the Groq model.

        Returns:
            The model's generated response text.
        """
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
        """Stream a continuous response from the Groq model.

        Yields:
            Text chunks from the model response.
        """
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


class OpenAIClientAdapter:
    """Adapter for OpenAI GPT client."""

    def __init__(self, api_key: str, model: str) -> None:
        """Initialize OpenAI client adapter."""
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        """Generate a response from the OpenAI model.

        Returns:
            The model's generated response text.
        """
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
        """Stream a continuous response from the OpenAI model.

        Yields:
            Text chunks from the model response.
        """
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
        """Initialize local vLLM client adapter."""
        self._client = OpenAI(api_key="local-server", base_url=base_url)
        self._model = model

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        """Generate a response from the local vLLM model.

        Returns:
            The model's generated response text.
        """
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
        """Stream a continuous response from the local vLLM model.

        Yields:
            Text chunks from the model response.
        """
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
    """Get LLM client for the specified provider.

    Returns:
        An LLMClient adapter instance for the specified provider.

    Raises:
        ValueError: If provider is not supported.
    """
    normalized_provider = provider.strip().lower()
    if normalized_provider == "google":
        return GeminiClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "groq":
        return GroqClientAdapter(api_key=api_key, model=model)
    if normalized_provider in {"gpt", "openai"}:
        return OpenAIClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "local":
        return LocalVLLMClientAdapter(model=model, base_url=base_url)
    raise ValueError(f"Unsupported LLM provider: {provider}")
