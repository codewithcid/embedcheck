"""Each probe must catch the bug class it claims to, and must not cry wolf on a correct server.

The fault server wraps a real (tiny) sentence-transformers model, so these tests download it once.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest

from embedcheck import corpus
from embedcheck.client import EmbedClient
from embedcheck.probes import invariance, parity
from embedcheck.reference import build

MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"  # mean pooling, no Normalize
NORM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # mean pooling + Normalize

TEXTS = corpus.edge() + [
    (s, "mix")
    for s in [
        "A short one.",
        "The quick brown fox jumps over the lazy dog near the river bank in the early morning light.",
        "\u0d0e\u0d28\u0d3f\u0d15\u0d4d\u0d15\u0d4d \u0d35\u0d3f\u0d36\u0d15\u0d4d\u0d15\u0d41\u0d28\u0d4d\u0d28\u0d41",
        "\u092e\u0941\u091d\u0947 \u092d\u0942\u0916 \u0932\u0917\u0940 \u0939\u0948, \u091a\u0932\u094b \u0916\u093e\u0928\u093e \u0916\u093e\u0924\u0947 \u0939\u0948\u0902",
        "Bonjour, comment allez-vous aujourd'hui ?",
        "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u5427\u3002",
        "ok",
        "Embeddings should not depend on their neighbours in a batch, nor on how busy the server is.",
    ]
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server:
    def __init__(self, model: str, faults: set[str]):
        import uvicorn

        from embedcheck.faultserver import create_app

        self.port = _free_port()
        cfg = uvicorn.Config(create_app(model, faults), host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 120
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("fault server did not start")
            time.sleep(0.05)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture(scope="module")
def ref():
    return build(MODEL, TEXTS)


@pytest.fixture(scope="module")
def norm_ref():
    return build(NORM_MODEL, TEXTS)


def _serve(faults: set[str], model: str = MODEL):
    srv = _Server(model, faults)
    return srv


def _parity(srv, ref, **kw):
    async def go():
        async with EmbedClient(srv.url, "m") as c:
            return await parity.run(c, ref, **kw)

    return asyncio.run(go())


def _invariance(srv, **kw):
    async def go():
        async with EmbedClient(srv.url, "m") as c:
            return await invariance.run(c, [t for t, _ in TEXTS], **kw)

    return asyncio.run(go())


def test_clean_server_passes(ref):
    srv = _serve(set())
    try:
        res = _parity(srv, ref)
        assert res["overall"]["failing"] == 0, res["worst"][:3]
        assert res["overall"]["min"] > 0.9999
        inv = _invariance(srv)
        assert inv["verdict"] in ("PASS", "DRIFT"), inv["scenarios"]
        assert all(s["severe"] == 0 and s["crossed"] == 0 for s in inv["scenarios"])
        # One text per request on a server that encodes under a lock: the same bits, not just
        # the same direction.
        assert inv["baseline_bitwise_stable"]
        alone = next(s for s in inv["scenarios"] if s["scenario"] == "concurrent-16x1")
        assert alone["bit_identical"] == alone["checks"] > 0
    finally:
        srv.stop()


def test_cls_pooling_caught_by_parity(ref):
    srv = _serve({"cls"})
    try:
        res = _parity(srv, ref)
        assert res["overall"]["failing"] > len(TEXTS) // 2
    finally:
        srv.stop()


def test_padding_leak_caught_by_invariance_not_by_single_requests(ref):
    srv = _serve({"pad-leak"})
    try:
        # One text per request has no padding, so the bug is invisible...
        assert _parity(srv, ref, batch_size=1, concurrency=1)["overall"]["failing"] == 0
        # ...until texts of different lengths share a batch.
        assert _parity(srv, ref, batch_size=8)["overall"]["failing"] > 0
        inv = _invariance(srv)
        assert inv["verdict"] == "FAIL"
        assert sum(s["severe"] for s in inv["scenarios"] if s["batch_size"] > 1) > 0
    finally:
        srv.stop()


def test_race_caught_under_concurrency_only(ref):
    srv = _serve({"race"})
    try:
        assert _parity(srv, ref, batch_size=1, concurrency=1)["overall"]["failing"] == 0
        inv = _invariance(srv)
        assert inv["verdict"] == "FAIL"
        sequential = [s for s in inv["scenarios"] if s["concurrency"] == 1]
        concurrent = [s for s in inv["scenarios"] if s["concurrency"] > 1]
        assert all(s["crossed"] == 0 and s["errors"] == 0 for s in sequential)
        assert sum(s["crossed"] + s["errors"] for s in concurrent) > 0
    finally:
        srv.stop()


def test_short_truncation_hits_only_long_texts(ref):
    srv = _serve({"trunc-32"})
    try:
        res = _parity(srv, ref)
        failing = {lab for lab, s in res["labels"].items() if s["failing"]}
        assert {"edge:long-latin", "edge:long-malayalam"} <= failing
        assert "edge:ascii" not in failing
    finally:
        srv.stop()


def test_missing_normalization_caught(norm_ref):
    srv = _serve({"no-norm"}, NORM_MODEL)
    try:
        res = _parity(srv, norm_ref)
        assert res["overall"]["failing"] == len(TEXTS)
        assert all("normalizes" in " ".join(it["problems"]) for it in res["worst"])
        # Same direction, so cosine alone would have passed it.
        assert res["overall"]["min"] > 0.9999
    finally:
        srv.stop()


class _ProcServer:
    """The fault server in its own process, so memory samples count the server and nothing else."""

    def __init__(self, faults: set[str], model: str = MODEL):
        import subprocess
        import sys
        import urllib.request

        self.port = _free_port()
        cmd = [sys.executable, "-m", "embedcheck.faultserver", model, "--port", str(self.port)]
        for f in sorted(faults):
            cmd += ["--fault", f]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 180
        while True:
            try:
                urllib.request.urlopen(self.url + "/docs", timeout=2)
                break
            except OSError:
                if self.proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError("fault server process did not start") from None
                time.sleep(0.25)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=30)


def _soak(faults: set[str], **kw):
    from embedcheck.probes import soak

    srv = _ProcServer(faults)

    async def go():
        async with EmbedClient(srv.url, "m") as c:
            return await soak.run(
                c,
                [t for t, _ in TEXTS[:-2]],
                memory={"pid": srv.proc.pid},
                sample_every_s=0.1,
                concurrency=8,
                max_batch=4,
                checkpoints=10,
                **{"idle_s": 3.0, **kw},
            )

    try:
        return asyncio.run(go())
    finally:
        srv.stop()


def test_soak_clean_server():
    res = _soak(set(), requests=800)
    assert res["errors"] == 0 and res["sentinel_failures"] == 0, res["first_errors"]
    assert res["verdict"] == "PASS", res["memory_growth"]


def test_soak_catches_leak():
    res = _soak({"leak"}, requests=800)
    g = res["memory_growth"]["process"]
    # 256 KiB retained per request = 250 MiB per 1k requests (sentinel requests leak too).
    assert g["bytes_per_1k_requests"] > 200 * 2**20
    assert g["late_slope_t"] > 3  # still rising at the end
    assert g["retained_bytes"] > 100 * 2**20  # and not given back when idle
    assert res["verdict"] == "LEAK?", res["first_errors"]


def test_soak_does_not_report_memory_given_back_when_idle():
    # Same growth under load as `leak`, but released after 1 s without requests: allocator
    # behaviour (TEI trims pages like this), not a leak.
    res = _soak({"hoard"}, requests=800)
    g = res["memory_growth"]["process"]
    assert g["bytes_per_1k_requests"] > 200 * 2**20 and g["slope_t"] > 5
    assert g["retained_bytes"] < 32 * 2**20
    assert res["verdict"] == "PASS", (g, res["first_errors"])


def test_soak_does_not_report_warmup_that_levels_off():
    # Memory grows for the first 600 requests and then stays put: a cache filling up. The old
    # check (overall slope only) reported this as a leak. 1400 requests put the end of the growth
    # well before the middle of the run, where the last-half slope starts. The probe's own warm-up
    # window is off so that all of the growth is measured (with it, about half would be skipped
    # and the overall slope would only sometimes clear t > 5).
    res = _soak({"warmup"}, requests=1400, warmup_fraction=0.0)
    g = res["memory_growth"]["process"]
    assert g["fitted_growth_bytes"] > 32 * 2**20 and g["slope_t"] > 5
    assert g["late_slope_t"] < 3
    assert res["verdict"] == "PASS", (g, res["first_errors"])


def test_soak_catches_decay_under_sustained_load():
    res = _soak({"decay"}, requests=800)
    assert res["verdict"] == "FAIL"
    assert res["sentinel_failures"] > 0
    first_bad = next(c for c in res["sentinel_checks"] if c["failures"])
    assert first_bad["after_requests"] >= 240  # fine at first, broken later


def test_limits_runs_and_keeps_server_alive():
    from embedcheck.probes import limits

    srv = _serve(set())
    try:

        async def go():
            async with EmbedClient(srv.url, "m") as c:
                return await limits.run(c, huge_chars=20_000, many=500, timeout_s=60)

        res = asyncio.run(go())
        names = {c["case"] for c in res["cases"]}
        assert "token-ids-out-of-range" in names and "lone-surrogate" in names
        # The fault server does no input validation, so it must show up as findings, not crash the probe.
        assert all(c["server_after"] == "ok" for c in res["cases"])
        assert any(c["status"] >= 500 or c["status"] == 422 for c in res["cases"])
    finally:
        srv.stop()


def test_reference_roundtrip_keeps_dotted_names(tmp_path):
    import numpy as np

    from embedcheck.reference import Reference

    ref = Reference(["a", "b"], ["x", "y"], np.ones((2, 4), dtype=np.float32), np.array([3, 4]), {"m": 1})
    for given in ("qwen3-emb-0.6b", "qwen3-emb-0.6b.npz", "qwen3-emb-0.6b.json"):
        ref.save(tmp_path / given)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["qwen3-emb-0.6b.json", "qwen3-emb-0.6b.npz"]
        back = Reference.load(tmp_path / given)
        assert back.texts == ref.texts and back.meta == {"m": 1}
        np.testing.assert_array_equal(back.vectors, ref.vectors)
