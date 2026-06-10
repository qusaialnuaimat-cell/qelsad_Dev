"""
QlSAD Azure OpenAI Client
===========================
Production-grade async wrapper around the Azure OpenAI REST API.

Capabilities:
  - Chat completions (GPT-4o / GPT-4 Turbo) with full streaming support
  - Structured JSON output mode (function-calling / response_format)
  - Text embeddings (text-embedding-3-large)
  - Token counting via tiktoken (pre-flight budget checks)
  - Exponential-backoff retry on 429 / 500 / 503
  - Per-request timeout with configurable ceiling
  - Cost tracking (tokens in / out per request)
  - Streaming generator that yields delta chunks as strings

Design:
  Uses httpx.AsyncClient directly against the Azure OpenAI REST API instead
  of the openai Python SDK. This avoids SDK version pinning issues and gives
  us full control over retry logic, headers, and streaming.

Usage::

    from backend.services.ai.client import AzureOpenAIClient

    client = AzureOpenAIClient()

    # Standard completion
    response = await client.chat(
        messages=[{"role": "user", "content": "Describe the Zelten Formation."}],
        system="You are a Libyan petroleum geologist.",
    )
    print(response.content)

    # Streaming
    async for chunk in client.chat_stream(messages=[...]):
        print(chunk, end="", flush=True)

    # Embeddings
    vector = await client.embed("Sirte Basin carbonate reservoir Zelten Eocene")
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import httpx
import tiktoken

from backend.config.settings import get_settings
from backend.core.exceptions import AIServiceError, ConfigurationError
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_CHAT_MODEL = "gpt-4o"
_DEFAULT_EMBED_MODEL = "text-embedding-3-large"
_DEFAULT_EMBED_DIMENSIONS = 1536
_MAX_RETRIES = 4
_RETRY_BASE = 2.0             # seconds — exponential: 2, 4, 8, 16
_DEFAULT_TIMEOUT = 120.0
_STREAM_TIMEOUT = 300.0


# ---------------------------------------------------------------------------
# Response data classes
# ---------------------------------------------------------------------------

@dataclass
class ChatResponse:
    """Parsed response from a chat completion request."""
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str
    response_id: str
    latency_s: float

    @property
    def is_complete(self) -> bool:
        return self.finish_reason in ("stop", "function_call", "tool_calls")


@dataclass
class EmbeddingResponse:
    """Parsed response from an embedding request."""
    vector: list[float]
    model: str
    prompt_tokens: int
    dimensions: int


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class AzureOpenAIClient:
    """
    Async Azure OpenAI client for QlSAD's AI workflows.

    A single shared instance is used per application lifecycle.
    Create via ``get_openai_client()`` singleton accessor.

    Args:
        endpoint:    Azure OpenAI endpoint URL.
        api_key:     Azure OpenAI API key.
        deployment:  Chat model deployment name.
        api_version: Azure OpenAI API version string.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str | None = None,
        api_version: str | None = None,
    ) -> None:
        settings = get_settings()
        self._endpoint = (endpoint or settings.azure_openai_endpoint).rstrip("/")
        self._api_key = api_key or settings.azure_openai_api_key
        self._deployment = deployment or settings.azure_openai_deployment or _DEFAULT_CHAT_MODEL
        self._api_version = api_version or settings.azure_openai_api_version
        self._http: httpx.AsyncClient | None = None

        # Token encoder — tiktoken uses cl100k_base for GPT-4 models
        try:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoder = None

        logger.debug(
            "azure_openai_client_init",
            endpoint=self._endpoint[:30] + "..." if self._endpoint else "unset",
            deployment=self._deployment,
        )

    # ------------------------------------------------------------------
    # Configuration guard
    # ------------------------------------------------------------------

    def _assert_configured(self) -> None:
        if not self._endpoint or not self._api_key:
            raise ConfigurationError(
                "Azure OpenAI credentials are not configured. "
                "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env.",
                details={"endpoint_set": bool(self._endpoint), "key_set": bool(self._api_key)},
            )

    # ------------------------------------------------------------------
    # HTTP client lifecycle
    # ------------------------------------------------------------------

    async def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT)
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.is_closed:
            await self._http.aclose()

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Count tokens in a string using the cl100k_base encoder."""
        if self._encoder is None:
            # Rough estimate when tiktoken unavailable: ~4 chars per token
            return len(text) // 4
        return len(self._encoder.encode(text))

    def count_messages_tokens(self, messages: list[dict[str, str]]) -> int:
        """
        Count the total token budget for a messages list.
        Each message has ~4 overhead tokens (role/content framing).
        """
        total = 3  # priming tokens
        for msg in messages:
            total += 4
            for key, val in msg.items():
                total += self.count_tokens(str(val))
        return total

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: str | None = None,   # "json_object" for structured output
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        stop: list[str] | None = None,
        user: str | None = None,
    ) -> ChatResponse:
        """
        Execute a chat completion and return the full response.

        Args:
            messages:        Conversation history (role/content dicts).
            system:          System prompt prepended to the messages list.
            temperature:     Sampling temperature (0 = deterministic).
            max_tokens:      Maximum tokens to generate.
            response_format: ``"json_object"`` to enable structured JSON mode.
            tools:           OpenAI function / tool definitions.
            tool_choice:     Tool selection strategy.
            stop:            Stop sequences.
            user:            End-user identifier (for Azure abuse monitoring).

        Returns:
            A ``ChatResponse`` with the assistant message and token usage.

        Raises:
            AIServiceError:     on API errors after all retries.
            ConfigurationError: if credentials are not set.
        """
        self._assert_configured()

        # Prepend system message
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload: dict[str, Any] = {
            "messages": full_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = {"type": response_format}
        if tools:
            payload["tools"] = tools
        if tool_choice:
            payload["tool_choice"] = tool_choice
        if stop:
            payload["stop"] = stop
        if user:
            payload["user"] = user

        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={self._api_version}"
        )

        t0 = time.perf_counter()
        raw = await self._post_with_retry(url, payload)
        latency = time.perf_counter() - t0

        choice = raw["choices"][0]
        usage = raw.get("usage", {})
        msg = choice.get("message", {})

        # Handle tool call response vs plain content
        content = msg.get("content") or ""
        if not content and msg.get("tool_calls"):
            # Return raw JSON for tool_call responses so callers can parse
            content = json.dumps(msg["tool_calls"])

        return ChatResponse(
            content=content,
            model=raw.get("model", self._deployment),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", ""),
            response_id=raw.get("id", ""),
            latency_s=round(latency, 3),
        )

    # ------------------------------------------------------------------
    # Streaming chat
    # ------------------------------------------------------------------

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion, yielding delta content chunks.

        Usage::

            async for chunk in client.chat_stream(messages):
                print(chunk, end="", flush=True)

        Yields:
            String content delta fragments as they arrive from Azure.
        """
        self._assert_configured()

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload: dict[str, Any] = {
            "messages": full_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={self._api_version}"
        )

        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

        http = await self._get_http()
        async with http.stream(
            "POST",
            url,
            json=payload,
            headers=headers,
            timeout=_STREAM_TIMEOUT,
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise AIServiceError(
                    f"Stream request failed: HTTP {response.status_code}",
                    model=self._deployment,
                )
            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

    # ------------------------------------------------------------------
    # Structured (JSON) completion
    # ------------------------------------------------------------------

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        system: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """
        Chat completion with JSON response_format enforced.

        The model is instructed to return only valid JSON.
        The response is parsed and returned as a Python dict.

        Raises:
            AIServiceError: if the response cannot be parsed as JSON.
        """
        system_with_json = (system or "") + "\n\nRespond ONLY with valid JSON. No markdown, no explanation."
        response = await self.chat(
            messages,
            system=system_with_json.strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            response_format="json_object",
        )
        try:
            cleaned = response.content.strip()
            # Strip markdown code fences if present
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise AIServiceError(
                f"Model returned invalid JSON: {exc}. Content: {response.content[:200]}",
                model=self._deployment,
            ) from exc

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embed(
        self,
        text: str,
        *,
        model: str = "text-embedding-3-large",
        dimensions: int = _DEFAULT_EMBED_DIMENSIONS,
    ) -> EmbeddingResponse:
        """
        Generate a text embedding vector.

        Args:
            text:       Input text to embed (max ~8192 tokens).
            model:      Embedding model deployment name.
            dimensions: Output vector dimensions (1536 for ada-002, 3072 for 3-large).

        Returns:
            ``EmbeddingResponse`` with the embedding vector.
        """
        self._assert_configured()

        payload: dict[str, Any] = {
            "input": text[:8000],   # safety truncation
            "model": model,
        }
        if "3-large" in model or "3-small" in model:
            payload["dimensions"] = dimensions

        url = (
            f"{self._endpoint}/openai/deployments/{model}"
            f"/embeddings?api-version={self._api_version}"
        )

        raw = await self._post_with_retry(url, payload)

        vector = raw["data"][0]["embedding"]
        usage = raw.get("usage", {})

        return EmbeddingResponse(
            vector=vector,
            model=raw.get("model", model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            dimensions=len(vector),
        )

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str = "text-embedding-3-large",
        dimensions: int = _DEFAULT_EMBED_DIMENSIONS,
        batch_size: int = 16,
    ) -> list[EmbeddingResponse]:
        """
        Embed a list of texts in parallel batches.

        Args:
            texts:      List of strings to embed.
            batch_size: Concurrent requests per batch.

        Returns:
            List of ``EmbeddingResponse`` in the same order as input texts.
        """
        results: list[EmbeddingResponse] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = await asyncio.gather(
                *[self.embed(t, model=model, dimensions=dimensions) for t in batch],
                return_exceptions=False,
            )
            results.extend(batch_results)
        return results

    # ------------------------------------------------------------------
    # Internal HTTP with retry
    # ------------------------------------------------------------------

    async def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """POST JSON payload with exponential-backoff retry."""
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

        http = await self._get_http()
        last_exc: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = await http.post(url, json=payload, headers=headers)

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", _RETRY_BASE ** attempt))
                    logger.warning(
                        "openai_rate_limited",
                        retry_after=retry_after,
                        attempt=attempt,
                    )
                    await asyncio.sleep(retry_after)
                    continue

                if response.status_code in (500, 502, 503):
                    wait = _RETRY_BASE ** attempt
                    logger.warning(
                        "openai_server_error",
                        status=response.status_code,
                        wait=wait,
                        attempt=attempt,
                    )
                    await asyncio.sleep(wait)
                    continue

                if response.status_code >= 400:
                    try:
                        err_body = response.json()
                        err_msg = err_body.get("error", {}).get("message", response.text)
                    except Exception:
                        err_msg = response.text
                    raise AIServiceError(
                        f"Azure OpenAI error HTTP {response.status_code}: {err_msg}",
                        model=self._deployment,
                    )

                data: dict[str, Any] = response.json()
                logger.debug(
                    "openai_request_success",
                    url=url[:60],
                    tokens=data.get("usage", {}).get("total_tokens", "?"),
                )
                return data

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                wait = _RETRY_BASE ** attempt
                logger.warning(
                    "openai_network_error",
                    error=str(exc),
                    attempt=attempt,
                    wait=wait,
                )
                last_exc = exc
                await asyncio.sleep(wait)

        raise AIServiceError(
            f"Azure OpenAI request failed after {_MAX_RETRIES} attempts. "
            f"Last error: {last_exc}",
            model=self._deployment,
        )


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_openai_client: AzureOpenAIClient | None = None


def get_openai_client() -> AzureOpenAIClient:
    """Return the shared ``AzureOpenAIClient`` singleton."""
    global _openai_client
    if _openai_client is None:
        _openai_client = AzureOpenAIClient()
    return _openai_client


async def close_openai_client() -> None:
    """Dispose the client HTTP session — call in app shutdown lifespan."""
    global _openai_client
    if _openai_client:
        await _openai_client.close()
        _openai_client = None
