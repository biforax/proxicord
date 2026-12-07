"""Embedding provider integration for Proxicord (OpenAI-compatible & custom)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Union

DEFAULT_EMBED_MODEL = "text-embedding-3-small"
DEFAULT_EMBED_ENDPOINT = "https://api.openai.com/v1/embeddings"


class ProxicordEmbedError(RuntimeError):
    """Raised when embedding configuration or an embedding API call fails."""


EmbedCallable = Callable[[str], Sequence[float]]


@dataclass
class EmbeddingConfig:
    """Configuration for an OpenAI-compatible HTTP embeddings endpoint."""

    api_key: Optional[str] = None
    model: str = DEFAULT_EMBED_MODEL
    endpoint: str = DEFAULT_EMBED_ENDPOINT
    timeout_s: float = 30.0
    extra_headers: Optional[Dict[str, str]] = None


class Embedder:
    """Real HTTP embedding client (OpenAI-compatible `/v1/embeddings`) or custom callable.

    Never fabricates or mocks embeddings: if neither `api_key` (or `OPENAI_API_KEY`)
    nor a custom `embed_fn` is provided, raises `ProxicordEmbedError`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout_s: float = 30.0,
        extra_headers: Optional[Dict[str, str]] = None,
        embed_fn: Optional[EmbedCallable] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.environ.get("L2_EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self.endpoint = (
            endpoint or os.environ.get("L2_EMBED_ENDPOINT") or DEFAULT_EMBED_ENDPOINT
        )
        self.timeout_s = timeout_s
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._embed_fn = embed_fn

    def _resolve_api_key(self) -> str:
        key = self.api_key if self.api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not key or not key.strip():
            raise ProxicordEmbedError(
                "No embedding API key configured. Pass api_key=... to "
                "proxicord.configure_embedding(...) / Embedder(...), set "
                "OPENAI_API_KEY, or pass a custom embed_fn."
            )
        return key.strip()

    def embed(self, text: str) -> List[float]:
        """Embed a single text string into a float vector."""
        if not isinstance(text, str) or not text:
            raise ProxicordEmbedError("text must be a non-empty string")
        if self._embed_fn is not None:
            vec = [float(x) for x in self._embed_fn(text)]
            if not vec:
                raise ProxicordEmbedError("custom embed_fn returned an empty vector")
            return vec
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed one or more texts in a single API call."""
        items = list(texts)
        if not items:
            raise ProxicordEmbedError("texts must not be empty")
        for i, t in enumerate(items):
            if not isinstance(t, str) or not t:
                raise ProxicordEmbedError(f"texts[{i}] must be a non-empty string")

        if self._embed_fn is not None:
            out: List[List[float]] = []
            for t in items:
                vec = [float(x) for x in self._embed_fn(t)]
                if not vec:
                    raise ProxicordEmbedError("custom embed_fn returned an empty vector")
                out.append(vec)
            return out

        key = self._resolve_api_key()
        payload = json.dumps(
            {
                "model": self.model,
                "input": items[0] if len(items) == 1 else items,
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            **self.extra_headers,
        }
        req = urllib.request.Request(
            self.endpoint, data=payload, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            raise ProxicordEmbedError(
                f"Embedding provider returned HTTP {exc.code}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ProxicordEmbedError(
                f"Embedding request failed ({self.endpoint}): {exc.reason}"
            ) from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProxicordEmbedError(f"Invalid JSON from embedding provider: {exc}") from exc

        data = parsed.get("data")
        if not isinstance(data, list) or len(data) != len(items):
            raise ProxicordEmbedError(
                f"Expected {len(items)} embeddings in response, got {type(data).__name__}"
            )

        # Preserve input order when provider returns explicit index fields.
        ordered = sorted(data, key=lambda d: int(d.get("index", 0))) if all(isinstance(d, dict) for d in data) else data
        vectors: List[List[float]] = []
        for entry in ordered:
            emb = entry.get("embedding") if isinstance(entry, dict) else None
            if not isinstance(emb, list) or not emb:
                raise ProxicordEmbedError("Embedding entry missing non-empty 'embedding' list")
            vectors.append([float(x) for x in emb])
        return vectors


_default_embedder: Optional[Embedder] = None


def configure_embedding(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    endpoint: Optional[str] = None,
    timeout_s: float = 30.0,
    extra_headers: Optional[Dict[str, str]] = None,
    embed_fn: Optional[EmbedCallable] = None,
) -> Embedder:
    """Configure and return the process-wide default Proxicord embedder."""
    global _default_embedder
    _default_embedder = Embedder(
        api_key=api_key,
        model=model,
        endpoint=endpoint,
        timeout_s=timeout_s,
        extra_headers=extra_headers,
        embed_fn=embed_fn,
    )
    return _default_embedder


def get_embedder() -> Embedder:
    """Return the configured default embedder, or a fresh env-backed Embedder."""
    return _default_embedder if _default_embedder is not None else Embedder()


def embed(
    text: Union[str, Sequence[str]],
    *,
    embedder: Optional[Embedder] = None,
) -> Union[List[float], List[List[float]]]:
    """Embed a string or sequence of strings using the active embedder."""
    client = embedder or get_embedder()
    if isinstance(text, str):
        return client.embed(text)
    return client.embed_batch(text)
