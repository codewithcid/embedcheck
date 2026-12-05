"""Soak probe: does the server stay correct and bounded under sustained load?

Sends a long stream of requests (mixed batch sizes and lengths, many in flight) and watches three
things over time:

1. Memory. The server's memory is sampled during the run (a Docker container, a process tree, or
   the GPU). After a warm-up, memory should be flat; a steady climb against requests served is a
   leak. We fit a line to the samples after warm-up and report growth per 1,000 requests.
2. Correctness. A few sentinel texts are embedded before the load and again at checkpoints during
   it, each alone in its own request. They must keep their vectors. Servers that break under
   sustained load (zero vectors, stale buffers, corrupted caches) fail here.
3. Service. Error rate and latency per window, so slow degradation shows up as a trend.
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import subprocess
import time

import numpy as np

from servecheck.client import EmbedClient
from servecheck.metrics import health, row_cosine

# --- memory samplers: each returns bytes, or None when unavailable -------------------------------


def _parse_size(s: str) -> float:
    units = {"b": 1, "kib": 2**10, "mib": 2**20, "gib": 2**30, "kb": 1e3, "mb": 1e6, "gb": 1e9}
    s = s.strip().lower()
    for u in sorted(units, key=len, reverse=True):
        if s.endswith(u):
            return float(s[: -len(u)]) * units[u]
    return float(s)


def docker_memory(container: str) -> float | None:
    """Container memory as `docker stats` reports it (cgroup usage minus page cache)."""
    try:
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", container],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        return _parse_size(json.loads(out.splitlines()[0])["MemUsage"].split("/")[0])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError, KeyError):
        return None


def process_memory(pid: int) -> float | None:
    """Resident memory of a process and all its children (Ollama runs models in child processes)."""
    try:
        import psutil

        p = psutil.Process(pid)
        return float(sum(q.memory_info().rss for q in [p, *p.children(recursive=True)]))
    except Exception:
        return None


def gpu_memory() -> float | None:
    """Total GPU memory in use. Per-process numbers are not available under WSL, so this counts
    everything on the GPU: keep other GPU work off the machine during a soak."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        return float(out.split()[0]) * 2**20
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


# --- the probe ------------------------------------------------------------------------------------


def _slope(r: np.ndarray, m: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Least-squares slope, its t-statistic and the residuals."""
    slope, intercept = np.polyfit(r, m, 1)
    resid = m - (slope * r + intercept)
    # t-statistic of the slope: how many standard errors it is away from zero. It grows with the
    # number of samples, so a long run separates a real trend from allocator noise.
    sxx = float(((r - r.mean()) ** 2).sum())
    se = float(np.sqrt((resid**2).sum() / max(len(r) - 2, 1) / sxx)) if sxx else float("inf")
    return float(slope), (float(slope / se) if se and np.isfinite(se) else 0.0), resid


def _growth(samples: list[tuple[int, float]], warmup_requests: int, idle: list[float] | None = None) -> dict:
    """Memory against requests served, after warm-up: the overall slope, the slope over the last
    half of the run (warm-up creep flattens out there, a leak does not) and, if the memory was
    sampled again after the load stopped, how much of the growth was kept (an allocator that trims
    when idle gives it back, a leak does not)."""
    pts = [(r, m) for r, m in samples if r >= warmup_requests and m is not None]
    if len(pts) < 5:
        return {"samples_after_warmup": len(pts), "bytes_per_1k_requests": None}
    r, m = np.array(pts, dtype=np.float64).T
    slope, t, resid = _slope(r, m)
    fitted_growth = float(slope * (r[-1] - r[0]))
    late = r >= np.median(r)
    late_slope, late_t = (None, None)
    if late.sum() >= 5 and np.ptp(r[late]) > 0:
        late_slope, late_t, _ = _slope(r[late], m[late])
    idle_bytes = float(np.median(idle[-3:])) if idle else None
    return {
        "samples_after_warmup": len(pts),
        "start_bytes": float(m[0]),
        "end_bytes": float(m[-1]),
        "max_bytes": float(m.max()),
        "bytes_per_1k_requests": float(slope * 1000),
        "fitted_growth_bytes": fitted_growth,
        "fit_residual_std_bytes": float(resid.std()),
        "slope_t": t,
        "late_bytes_per_1k_requests": None if late_slope is None else late_slope * 1000,
        "late_slope_t": late_t,
        "idle_bytes": idle_bytes,
        "retained_bytes": None if idle_bytes is None else idle_bytes - float(m[0]),
    }


def leaking(g: dict, min_growth_bytes: float = 32 * 2**20, min_growth_fraction: float = 0.02) -> bool:
    """A leak suspect needs three things. Memory rises with requests served, clearly (t > 5) and by
    a practical amount (over 32 MiB and 2% of where it started). It is still rising over the last
    half of the run (t > 3), so warm-up that has levelled off is not reported. And the growth is
    still held after the load stops, so an allocator that trims when idle is not reported. The last
    two checks are skipped when there is not enough data for them."""
    if g.get("bytes_per_1k_requests") is None:
        return False
    floor = max(min_growth_bytes, min_growth_fraction * g["start_bytes"])
    big = g["fitted_growth_bytes"] > floor
    still_rising = g.get("late_slope_t") is None or g["late_slope_t"] > 3
    kept = g.get("retained_bytes") is None or g["retained_bytes"] > floor
    return g["slope_t"] > 5 and big and still_rising and kept


async def run(
    client: EmbedClient,
    texts: list[str],
    *,
    requests: int = 20_000,
    concurrency: int = 32,
    max_batch: int = 16,
    sentinels: int = 8,
    checkpoints: int = 20,
    sample_every_s: float = 2.0,
    memory: dict | None = None,
    warmup_fraction: float = 0.2,
    idle_s: float = 60.0,
    seed: int = 0,
) -> dict:
    """`memory` picks the sampler: {"docker": name} | {"pid": pid} | {"gpu": True}, or None.
    After the load, memory is sampled for `idle_s` more seconds with no requests (0 to skip)."""
    rng = random.Random(seed)
    sample_fns = []
    for kind, arg in (memory or {}).items():
        if kind == "docker":
            sample_fns.append(("docker", lambda a=arg: docker_memory(a)))
        elif kind == "pid":
            sample_fns.append(("process", lambda a=int(arg): process_memory(a)))
        elif kind == "gpu" and arg:
            sample_fns.append(("gpu", gpu_memory))

    # Texts the server refuses on their own with a 4xx (e.g. longer than its max length) would make
    # every batch they land in fail by design: leave them out of the load and report them.
    screen = await client.embed_many([[t] for t in texts], concurrency=8)
    excluded = [
        {"text_preview": t[:120], "error": f"HTTP {x.status}: {x.error}"[:300]}
        for t, x in zip(texts, screen, strict=True)
        if 400 <= x.status < 500
    ]
    texts = [t for t, x in zip(texts, screen, strict=True) if not 400 <= x.status < 500]

    sent_texts = rng.sample(texts, min(sentinels, len(texts)))
    first = await client.embed_many([[t] for t in sent_texts], concurrency=1)
    if not all(x.ok for x in first):
        return {
            "probe": "soak",
            "aborted": "sentinel baseline failed",
            "errors": [x.error for x in first if not x.ok][:5],
        }
    base = np.vstack([x.vectors for x in first])

    done = 0
    errors: list[dict] = []
    latencies: list[tuple[int, float]] = []
    mem: dict[str, list[tuple[int, float]]] = {name: [] for name, _ in sample_fns}
    sentinel_log: list[dict] = []
    stop = asyncio.Event()

    async def sampler():
        while not stop.is_set():
            for name, fn in sample_fns:
                v = await asyncio.to_thread(fn)
                if v is not None:
                    mem[name].append((done, v))
            try:
                await asyncio.wait_for(stop.wait(), timeout=sample_every_s)
            except asyncio.TimeoutError:
                pass

    async def check_sentinels(at: int):
        resps = await client.embed_many([[t] for t in sent_texts], concurrency=1)
        bad = []
        for k, r in enumerate(resps):
            if not r.ok:
                bad.append({"sentinel": k, "error": f"HTTP {r.status}: {r.error}"[:200]})
            elif health(r.vectors[0]):
                bad.append({"sentinel": k, "problem": health(r.vectors[0])})
            else:
                d = 1 - float(row_cosine(r.vectors, base[k : k + 1])[0])
                if d > 1e-3:
                    bad.append({"sentinel": k, "deviation": d})
        sentinel_log.append({"after_requests": at, "failures": bad})

    sem = asyncio.Semaphore(concurrency)

    async def one(i: int):
        nonlocal done
        batch = rng.sample(texts, rng.randint(1, min(max_batch, len(texts))))
        async with sem:
            r = await client.embed(batch)
        done += 1
        if not r.ok:
            errors.append({"request": i, "status": r.status, "error": (r.error or "")[:200]})
        elif any(health(v) for v in r.vectors):
            errors.append({"request": i, "status": r.status, "error": "unhealthy vector in 200 response"})
        latencies.append((i, r.latency_s))

    sampler_task = asyncio.create_task(sampler())
    t0 = time.perf_counter()
    step = max(1, requests // checkpoints)
    for start in range(0, requests, step):
        await asyncio.gather(*(one(i) for i in range(start, min(start + step, requests))))
        await check_sentinels(done)
    elapsed = time.perf_counter() - t0
    stop.set()
    await sampler_task

    # Idle: no requests, keep sampling, to see whether the memory comes back.
    idle: dict[str, list[float]] = {name: [] for name, _ in sample_fns}
    if sample_fns and idle_s > 0:
        t_idle = time.perf_counter()
        while time.perf_counter() - t_idle < idle_s:
            await asyncio.sleep(min(sample_every_s, idle_s))
            for name, fn in sample_fns:
                v = await asyncio.to_thread(fn)
                if v is not None:
                    idle[name].append(v)

    windows = []
    lat = np.array([x for _, x in sorted(latencies)])
    for w in np.array_split(np.arange(len(lat)), 10):
        if len(w):
            windows.append(
                {
                    "from_request": int(w[0]),
                    "p50_s": float(np.median(lat[w])),
                    "p99_s": float(np.quantile(lat[w], 0.99)),
                }
            )
    warmup = int(requests * warmup_fraction)
    growth = {name: _growth(s, warmup, idle.get(name)) for name, s in mem.items()}
    sentinel_failures = sum(len(c["failures"]) for c in sentinel_log)
    leak_suspect = [name for name, g in growth.items() if leaking(g)]
    return {
        "probe": "soak",
        "server": {"url": client.base_url, "api": client.api, "model": client.model},
        "settings": {
            "requests": requests,
            "concurrency": concurrency,
            "max_batch": max_batch,
            "sentinels": len(sent_texts),
            "memory": list(mem),
            "idle_s": idle_s,
        },
        "excluded": excluded,
        "elapsed_s": elapsed,
        "requests_per_s": requests / elapsed if elapsed else None,
        "errors": len(errors),
        "first_errors": errors[:20],
        "sentinel_failures": sentinel_failures,
        "sentinel_checks": sentinel_log,
        "latency_windows": windows,
        "memory_growth": growth,
        "memory_samples": {k: v[:: max(1, len(v) // 400)] for k, v in mem.items()},
        "leak_suspect": leak_suspect,
        "verdict": "FAIL" if errors or sentinel_failures else ("LEAK?" if leak_suspect else "PASS"),
    }
