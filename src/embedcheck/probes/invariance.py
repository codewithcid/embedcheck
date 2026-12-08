"""Invariance probe: does a text get the same vector no matter what it is sent with?

A text's embedding must not depend on the other texts in its request, on its position in the
batch, or on how many requests are in flight. Servers break this through padding without a
correct attention mask, wrong pooling over mixed-length batches, buffers shared between requests,
or responses matched to the wrong request under load. None of these needs a reference to see:
we compare the server with itself.

1. Baseline: every text in a pool is sent alone, ``repeats`` times. The spread between repeats is
   the server's own noise floor.
2. Scenarios: the same texts are sent inside batches of several sizes (shuffled, mixed lengths,
   duplicates), sequentially and then with many requests in flight.
3. Every returned vector is compared with its own baseline. Small drift is normal on GPU servers
   that are not batch-invariant; a large deviation is a bug, and a vector that matches a different
   text's baseline better than its own is crossed wires (a race or an ordering bug).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from embedcheck.client import EmbedClient
from embedcheck.metrics import health, row_cosine

SEVERE = 1e-2  # 1 - cosine above this is a wrong vector, not numerical drift


@dataclass
class Scenario:
    name: str
    batch_size: int
    concurrency: int
    rounds: int
    duplicates: bool = False


DEFAULT_SCENARIOS = [
    Scenario("batch-2", 2, 1, 1),
    Scenario("batch-8", 8, 1, 1),
    Scenario("batch-32", 32, 1, 1),
    Scenario("batch-8-duplicates", 8, 1, 1, duplicates=True),
    Scenario("concurrent-16x1", 1, 16, 2),
    Scenario("concurrent-16x8", 8, 16, 2),
    Scenario("concurrent-64x4", 4, 64, 2),
]


def pick_pool(corpus: list[tuple[str, str]], size: int, seed: int = 0) -> list[str]:
    """A mix of lengths: the longest texts force padding, short ones get padded the most."""
    texts = sorted({t for t, _ in corpus}, key=len)
    if len(texts) <= size:
        return texts
    rng = random.Random(seed)
    longest = texts[-max(1, size // 10) :]
    shortest = texts[: max(1, size // 10)]
    middle = rng.sample(texts[len(shortest) : -len(longest)], size - len(longest) - len(shortest))
    return shortest + middle + longest


def _batches(pool_size: int, sc: Scenario, rng: random.Random) -> list[list[int]]:
    """Index batches covering the pool `sc.rounds` times, shuffled so neighbours and positions vary."""
    out = []
    for _ in range(sc.rounds):
        order = list(range(pool_size))
        rng.shuffle(order)
        for s in range(0, pool_size, sc.batch_size):
            b = order[s : s + sc.batch_size]
            if sc.duplicates and len(b) > 1:
                b = b[: len(b) // 2] * 2  # each text twice in the same request
                rng.shuffle(b)
            out.append(b)
    return out


async def run(
    client: EmbedClient,
    pool: list[str],
    *,
    scenarios: list[Scenario] | None = None,
    repeats: int = 3,
    seed: int = 0,
    drift_tol: float = 1e-4,
) -> dict:
    scenarios = scenarios or DEFAULT_SCENARIOS
    rng = random.Random(seed)

    # 0. Texts the server refuses on their own with a 4xx (e.g. longer than its max length) cannot be
    # compared with anything, and they would fail every batch they land in: leave them out and say so.
    screen = await client.embed_many([[t] for t in pool], concurrency=1)
    excluded = [
        {"text_preview": t[:120], "error": f"HTTP {x.status}: {x.error}"[:300]}
        for t, x in zip(pool, screen, strict=True)
        if 400 <= x.status < 500
    ]
    pool = [t for t, x in zip(pool, screen, strict=True) if not 400 <= x.status < 500]
    n = len(pool)

    # 1. Baseline, one text per request, sequential.
    base_runs = []
    errors: list[dict] = []
    for r in range(repeats):
        resps = await client.embed_many([[t] for t in pool], concurrency=1)
        bad = [i for i, x in enumerate(resps) if not x.ok]
        for i in bad:
            errors.append(
                {
                    "scenario": f"baseline-{r}",
                    "texts": [i],
                    "error": f"HTTP {resps[i].status}: {resps[i].error}",
                }
            )
        if bad:
            return {"probe": "invariance", "aborted": "baseline requests failed", "errors": errors[:20]}
        base_runs.append(np.vstack([x.vectors for x in resps]))
    baseline = base_runs[0]
    noise = (
        max(float(np.nanmax(1 - row_cosine(baseline, run_))) for run_ in base_runs[1:])
        if repeats > 1
        else 0.0
    )
    # Cosine hides differences of an ulp or so; servers that promise batch invariance are judged on bits.
    baseline_bitwise_stable = all(np.array_equal(baseline, run_) for run_ in base_runs[1:])
    unhealthy = [{"text": i, "problems": health(baseline[i])} for i in range(n) if health(baseline[i])]
    tol = max(drift_tol, 10 * noise)

    unit = baseline / np.linalg.norm(baseline, axis=1, keepdims=True).clip(1e-30)

    results = []
    findings = []
    for sc in scenarios:
        batches = _batches(n, sc, rng)
        resps = await client.embed_many([[pool[i] for i in b] for b in batches], concurrency=sc.concurrency)
        devs = []
        counts = {
            "checks": 0,
            "drift": 0,
            "severe": 0,
            "crossed": 0,
            "errors": 0,
            "unhealthy": 0,
            "dup_mismatch": 0,
            "bit_identical": 0,
        }
        for b, resp in zip(batches, resps, strict=True):
            if not resp.ok:
                counts["errors"] += 1
                errors.append({"scenario": sc.name, "texts": b, "error": f"HTTP {resp.status}: {resp.error}"})
                continue
            cos = row_cosine(resp.vectors, baseline[b])
            for pos, (i, c, v) in enumerate(zip(b, cos, resp.vectors, strict=True)):
                counts["checks"] += 1
                if health(v):
                    counts["unhealthy"] += 1
                    findings.append(
                        {
                            "scenario": sc.name,
                            "kind": "unhealthy",
                            "text": i,
                            "position": pos,
                            "batch": b,
                            "detail": health(v),
                        }
                    )
                    continue
                counts["bit_identical"] += bool(np.array_equal(v, baseline[i]))
                d = 1 - float(c)
                devs.append(d)
                if d > tol:
                    counts["drift"] += 1
                if d > SEVERE:
                    counts["severe"] += 1
                    vu = v / np.linalg.norm(v)
                    best = int(np.argmax(unit @ vu))
                    kind = "crossed" if best != i and float(unit[best] @ vu) > float(c) else "severe"
                    counts["crossed"] += kind == "crossed"
                    findings.append(
                        {
                            "scenario": sc.name,
                            "kind": kind,
                            "text": i,
                            "position": pos,
                            "batch": b,
                            "deviation": d,
                            "matches_text": best if kind == "crossed" else None,
                        }
                    )
            if sc.duplicates:
                seen: dict[int, np.ndarray] = {}
                for i, v in zip(b, resp.vectors, strict=True):
                    if i in seen and not np.array_equal(seen[i], v):
                        if 1 - float(row_cosine(seen[i][None], v[None])[0]) > tol:
                            counts["dup_mismatch"] += 1
                    seen.setdefault(i, v)
        dv = np.array(devs) if devs else np.array([np.nan])
        results.append(
            {
                "scenario": sc.name,
                "batch_size": sc.batch_size,
                "concurrency": sc.concurrency,
                **counts,
                "max_deviation": float(np.nanmax(dv)),
                "p99_deviation": float(np.nanquantile(dv, 0.99)),
                "median_deviation": float(np.nanmedian(dv)),
            }
        )

    severe_total = sum(r["severe"] + r["unhealthy"] + r["errors"] for r in results)
    return {
        "probe": "invariance",
        "server": {"url": client.base_url, "api": client.api, "model": client.model},
        "pool": {
            "size": n,
            "min_chars": min(map(len, pool)),
            "max_chars": max(map(len, pool)),
            "excluded": excluded,
        },
        "noise_floor": noise,
        "drift_tolerance": tol,
        "baseline_bitwise_stable": baseline_bitwise_stable,
        "verdict": "FAIL"
        if severe_total or unhealthy
        else ("DRIFT" if any(r["drift"] for r in results) else "PASS"),
        "baseline_unhealthy": unhealthy,
        "scenarios": results,
        "findings": [dict(f, text_preview=pool[f["text"]][:120]) for f in findings[:100]],
        "errors": errors[:50],
    }
