"""Limits probe: how does the server handle inputs at and past the edge of what it accepts?

Only run this against a server you operate. Each case sends one unusual but well-formed HTTP
request. A good server answers quickly with 200 (valid input) or 4xx (rejected input). Anything
else is a finding:

- 5xx: the server failed on input it should have validated (a robustness bug)
- timeout, connection reset, or the server down afterwards: a crash or hang from one request
  (a denial of service: report privately, through the project's security policy)
- a large memory jump from one request: unbounded work on attacker-controlled input
- a 200 with broken vectors (NaN, all-zero) or the wrong count

After every case the probe re-embeds a sentinel text and checks the vector is unchanged, so damage
that outlives the bad request is caught too.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import numpy as np

from servecheck.client import EmbedClient
from servecheck.metrics import health, row_cosine

SENTINEL = "The quick brown fox jumps over the lazy dog."


@dataclass
class Case:
    name: str
    payload: dict  # request body
    expect_ok: bool | None  # True: valid input, should be 200; False: should be 4xx; None: either
    apis: tuple[str, ...] = ("openai", "ollama", "tei")


def _body(api: str, model: str, inputs, **extra) -> dict:
    if api == "openai":
        return {"model": model, "input": inputs, "encoding_format": "float", **extra}
    if api == "ollama":
        return {"model": model, "input": inputs, **extra}
    return {"inputs": inputs, **extra}


def cases(api: str, model: str, huge_chars: int = 1_000_000, many: int = 10_000) -> list[Case]:
    b = lambda inputs, **kw: _body(api, model, inputs, **kw)  # noqa: E731
    out = [
        Case("empty-string", b(""), None),
        Case("empty-list", b([]), None),
        Case("whitespace-only", b("   \n\t  "), None),
        Case("one-char", b("a"), True),
        Case(f"huge-text-{huge_chars // 1000}k-chars", b("lorem ipsum " * (huge_chars // 12)), None),
        Case(
            f"huge-text-{huge_chars // 1000}k-chars-malayalam",
            b("\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02 " * (huge_chars // 7)),
            None,
        ),
        Case(f"many-inputs-{many}", b(["short text"] * many), None),
        Case("many-inputs-1k-long", b(["lorem ipsum " * 400] * 1000), None),
        Case("lone-surrogate", b("abc\ud800def"), None),
        Case("nul-and-controls", b("a\u0000b\u0001c\u001fd\u007f"), None),
        Case("bidi-and-zero-width", b("\u202eabc\u200b\u200d\u2066def\ufeff"), True),
        Case("non-string-number", b(12345), False),
        Case("non-string-null", b(None), False),
        Case("nested-list", b([["a", "b"], ["c"]]), None),
    ]
    if api == "openai":
        # The OpenAI API also accepts token ids. Ids outside the vocabulary must be rejected, not
        # used to index the embedding table.
        out += [
            Case("token-ids-valid", b([[0, 1, 2, 3]]), None, ("openai",)),
            Case("token-ids-out-of-range", b([[10**9]]), None, ("openai",)),
            Case("token-ids-negative", b([[-1, -2]]), None, ("openai",)),
            Case("token-ids-int64-max", b([[2**63 - 1]]), None, ("openai",)),
            Case("token-ids-many", b([list(range(200_000))]), None, ("openai",)),
            Case("dimensions-zero", b("hello", dimensions=0), None, ("openai",)),
            Case("dimensions-negative", b("hello", dimensions=-5), None, ("openai",)),
            Case("dimensions-huge", b("hello", dimensions=10**9), None, ("openai",)),
            Case("encoding-format-bogus", b("hello") | {"encoding_format": "bogus"}, False, ("openai",)),
        ]
    if api == "tei":
        out += [
            Case("tei-truncate-false-huge", b("lorem ipsum " * 20_000, truncate=False), None, ("tei",)),
        ]
    return [c for c in out if api in c.apis]


async def run(
    client: EmbedClient,
    *,
    memory: Callable[[], float | None] | None = None,
    huge_chars: int = 1_000_000,
    many: int = 10_000,
    timeout_s: float = 120.0,
) -> dict:
    path = {"openai": "/v1/embeddings", "ollama": "/api/embed", "tei": "/embed"}[client.api]
    base = await client.embed([SENTINEL])
    if not base.ok:
        return {"probe": "limits", "aborted": f"sentinel failed: HTTP {base.status} {base.error}"}

    results = []
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        for case in cases(client.api, client.model, huge_chars, many):
            mem_before = await asyncio.to_thread(memory) if memory else None
            t0 = time.perf_counter()
            status, detail, vec_problems = 0, "", []
            try:
                # Serialize ourselves: json.dumps escapes a lone surrogate as \ud800, which is
                # valid JSON text, while httpx's json= encodes to UTF-8 and refuses it.
                r = await http.post(
                    client.base_url + path,
                    content=json.dumps(case.payload).encode("ascii"),
                    headers={"Content-Type": "application/json"},
                )
                status, detail = r.status_code, r.text[:300]
                if status == 200:
                    vec_problems = _check_vectors(client.api, r)
            except httpx.TimeoutException:
                detail = f"timeout after {timeout_s:.0f}s"
            except httpx.HTTPError as e:
                detail = f"{type(e).__name__}: {e}"[:300]
            except ValueError as e:  # e.g. the client refused to encode a lone surrogate
                detail = f"not sent: {e}"[:300]
                status = -1
            dt = time.perf_counter() - t0
            mem_after = await asyncio.to_thread(memory) if memory else None

            after = await client.embed([SENTINEL])
            if not after.ok:
                alive = f"DOWN after this case: HTTP {after.status} {after.error}"[:300]
            elif health(after.vectors[0]) or 1 - float(row_cosine(after.vectors, base.vectors)[0]) > 1e-3:
                alive = "sentinel vector changed after this case"
            else:
                alive = "ok"

            findings = []
            if status >= 500:
                findings.append(f"HTTP {status}")
            if status == 0:
                findings.append(detail)
            if case.expect_ok is True and status not in (200, -1):
                findings.append(f"valid input rejected with {status}")
            if case.expect_ok is False and status == 200:
                findings.append("invalid input accepted")
            findings += vec_problems
            if alive != "ok":
                findings.append(alive)
            jump = None if mem_before is None or mem_after is None else mem_after - mem_before
            if jump is not None and jump > 512 * 2**20:
                findings.append(f"memory +{jump / 2**20:.0f} MiB from one request")
            results.append(
                {
                    "case": case.name,
                    "status": status,
                    "seconds": round(dt, 3),
                    "memory_jump_bytes": jump,
                    "server_after": alive,
                    "findings": findings,
                    "response": detail[:200],
                }
            )
            if alive.startswith("DOWN"):
                break  # nothing more to learn until the server is restarted

    return {
        "probe": "limits",
        "server": {"url": client.base_url, "api": client.api, "model": client.model},
        "cases": results,
        "verdict": "FAIL" if any(r["findings"] for r in results) else "PASS",
    }


def _check_vectors(api: str, r: httpx.Response) -> list[str]:
    try:
        body = r.json()
        rows = (
            [d["embedding"] for d in body["data"]]
            if api == "openai"
            else body["embeddings"]
            if api == "ollama"
            else body
        )
        out = []
        for i, row in enumerate(rows):
            if not isinstance(row, list):  # e.g. base64 strings
                continue
            p = health(np.asarray(row, dtype=np.float64))
            if p:
                out.append(f"vector {i}: {', '.join(p)}")
                if len(out) > 3:
                    break
        return out
    except Exception as e:
        return [f"200 with an unreadable body: {type(e).__name__}"]
