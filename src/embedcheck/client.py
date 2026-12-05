"""HTTP clients for embedding servers.

Three request shapes cover the servers we test:

- ``openai``: ``POST /v1/embeddings`` (vLLM, TEI, Ollama, Infinity, LiteLLM, ...)
- ``ollama``: ``POST /api/embed`` (Ollama's native API)
- ``tei``:    ``POST /embed`` with ``normalize: false`` (TEI's native API; returns unnormalized
  vectors, which separates "the pooling is wrong" from "the normalization is wrong")

Every call returns an :class:`EmbedResponse` and never raises on HTTP or decoding errors: an error
is itself a finding (a 500 on one Malayalam sentence is exactly what we are looking for).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx
import numpy as np

API_KINDS = ("openai", "ollama", "tei")


@dataclass
class EmbedResponse:
    vectors: np.ndarray | None  # shape (len(inputs), dim) in input order, or None on error
    status: int
    latency_s: float
    error: str | None = None
    # openai API only: the response's `index` fields were not 0..n-1 in order. Not wrong by the spec
    # (we reorder by index), but worth knowing when we look for ordering bugs.
    reordered: bool = False
    prompt_tokens: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.vectors is not None


class EmbedClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api: str = "openai",
        timeout_s: float = 300.0,
        max_connections: int = 64,
        headers: dict[str, str] | None = None,
    ):
        if api not in API_KINDS:
            raise ValueError(f"api must be one of {API_KINDS}, got {api!r}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api = api
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
            headers=headers or {},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> EmbedClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def _request(self, inputs: list[str]) -> tuple[str, dict]:
        if self.api == "openai":
            return "/v1/embeddings", {"model": self.model, "input": inputs, "encoding_format": "float"}
        if self.api == "ollama":
            return "/api/embed", {"model": self.model, "input": inputs, "truncate": True}
        return "/embed", {"inputs": inputs, "normalize": False, "truncate": True}

    def _parse(self, body, n: int) -> tuple[np.ndarray, bool, int | None]:
        reordered, tokens = False, None
        if self.api == "openai":
            data = body["data"]
            indices = [d.get("index", i) for i, d in enumerate(data)]
            reordered = indices != list(range(len(data)))
            if sorted(indices) != list(range(n)):
                raise ValueError(f"response indices {indices[:10]}... do not cover 0..{n - 1}")
            rows = [None] * n
            for i, d in zip(indices, data, strict=True):
                rows[i] = d["embedding"]
            tokens = (body.get("usage") or {}).get("prompt_tokens")
        elif self.api == "ollama":
            rows = body["embeddings"]
            tokens = body.get("prompt_eval_count")
        else:
            rows = body
        if len(rows) != n:
            raise ValueError(f"sent {n} inputs, got {len(rows)} vectors")
        return np.asarray(rows, dtype=np.float64), reordered, tokens

    async def embed(self, inputs: list[str]) -> EmbedResponse:
        path, payload = self._request(inputs)
        t0 = time.perf_counter()
        try:
            r = await self._client.post(self.base_url + path, json=payload)
        except httpx.HTTPError as e:
            return EmbedResponse(None, 0, time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            return EmbedResponse(None, r.status_code, dt, error=r.text[:500])
        try:
            vecs, reordered, tokens = self._parse(r.json(), len(inputs))
        except (ValueError, KeyError, TypeError) as e:
            return EmbedResponse(None, r.status_code, dt, error=f"bad response: {e}")
        return EmbedResponse(vecs, r.status_code, dt, reordered=reordered, prompt_tokens=tokens)

    async def embed_many(self, batches: list[list[str]], concurrency: int = 1) -> list[EmbedResponse]:
        """Send each batch as one request, at most `concurrency` requests in flight. Order preserved."""
        sem = asyncio.Semaphore(concurrency)

        async def one(batch: list[str]) -> EmbedResponse:
            async with sem:
                return await self.embed(batch)

        return list(await asyncio.gather(*(one(b) for b in batches)))
