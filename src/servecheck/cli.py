"""servecheck command line.

servecheck ref MODEL --corpus sib200:20 --corpus edge --out refs/e5-small
servecheck parity --ref refs/e5-small --url http://localhost:8000 --model intfloat/e5-small
servecheck invariance --url http://localhost:8000 --model intfloat/e5-small --corpus sib200:5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from servecheck import corpus as corpora
from servecheck import report


def _server_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", required=True, help="server base URL, e.g. http://localhost:8000")
    p.add_argument("--model", required=True, help="model name the server expects in requests")
    p.add_argument("--api", default="openai", choices=["openai", "ollama", "tei"])
    p.add_argument("--out", help="write the full JSON result here")


def _write(res: dict, out: str | None) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


async def _parity(a) -> dict:
    from servecheck.client import EmbedClient
    from servecheck.probes import parity
    from servecheck.reference import Reference

    ref = Reference.load(a.ref)
    async with EmbedClient(a.url, a.model, a.api) as c:
        return await parity.run(
            c, ref, batch_size=a.batch_size, concurrency=a.concurrency, threshold=a.threshold, raw=a.raw
        )


async def _invariance(a) -> dict:
    from servecheck.client import EmbedClient
    from servecheck.probes import invariance

    pool = invariance.pick_pool(corpora.load_many(a.corpus), a.pool, seed=a.seed)
    async with EmbedClient(a.url, a.model, a.api) as c:
        return await invariance.run(c, pool, repeats=a.repeats, seed=a.seed)


async def _soak(a) -> dict:
    from servecheck.client import EmbedClient
    from servecheck.probes import soak

    memory = {}
    if a.docker:
        memory["docker"] = a.docker
    if a.pid:
        memory["pid"] = a.pid
    if a.gpu:
        memory["gpu"] = True
    texts = [t for t, _ in corpora.load_many(a.corpus)]
    async with EmbedClient(a.url, a.model, a.api) as c:
        return await soak.run(
            c,
            texts,
            requests=a.requests,
            concurrency=a.concurrency,
            max_batch=a.max_batch,
            memory=memory,
            idle_s=a.idle_s,
            seed=a.seed,
        )


async def _limits(a) -> dict:
    from servecheck.client import EmbedClient
    from servecheck.probes import limits, soak

    memory = None
    if a.docker:
        memory = lambda: soak.docker_memory(a.docker)  # noqa: E731
    elif a.pid:
        memory = lambda: soak.process_memory(a.pid)  # noqa: E731
    async with EmbedClient(a.url, a.model, a.api, timeout_s=a.timeout) as c:
        return await limits.run(c, memory=memory, huge_chars=a.huge_chars, many=a.many, timeout_s=a.timeout)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(
        prog="servecheck", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("ref", help="compute reference vectors with sentence-transformers")
    r.add_argument("model")
    r.add_argument("--corpus", action="append", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--revision")
    r.add_argument("--prompt", help="literal prefix, e.g. 'query: '")
    r.add_argument("--prompt-name", help="named prompt from the model's config")
    r.add_argument("--device", default="cpu")
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--trust-remote-code", action="store_true")

    pa = sub.add_parser("parity", help="compare a server with a reference")
    _server_args(pa)
    pa.add_argument("--ref", required=True)
    pa.add_argument("--batch-size", type=int, default=8)
    pa.add_argument("--concurrency", type=int, default=4)
    pa.add_argument("--threshold", type=float, default=0.999)
    pa.add_argument(
        "--raw", action="store_true", help="server returns unnormalized vectors; compare norms too"
    )

    iv = sub.add_parser("invariance", help="check a server against itself across batches and concurrency")
    _server_args(iv)
    iv.add_argument("--corpus", action="append", default=None)
    iv.add_argument("--pool", type=int, default=200)
    iv.add_argument("--repeats", type=int, default=3)
    iv.add_argument("--seed", type=int, default=0)

    so = sub.add_parser("soak", help="sustained load: memory growth, sentinel vectors, errors, latency")
    _server_args(so)
    so.add_argument("--corpus", action="append", default=None)
    so.add_argument("--requests", type=int, default=20_000)
    so.add_argument("--concurrency", type=int, default=32)
    so.add_argument("--max-batch", type=int, default=16)
    so.add_argument("--docker", help="container name whose memory to sample")
    so.add_argument("--pid", type=int, help="server process id whose memory (with children) to sample")
    so.add_argument("--gpu", action="store_true", help="sample total GPU memory with nvidia-smi")
    so.add_argument(
        "--idle-s",
        type=float,
        default=60.0,
        help="keep sampling memory this long after the load stops, to see if it is given back (0 to skip)",
    )
    so.add_argument("--seed", type=int, default=0)

    li = sub.add_parser("limits", help="edge-of-contract inputs (run only against servers you operate)")
    _server_args(li)
    li.add_argument("--docker", help="container name whose memory to sample")
    li.add_argument("--pid", type=int, help="server process id whose memory to sample")
    li.add_argument("--huge-chars", type=int, default=1_000_000)
    li.add_argument("--many", type=int, default=10_000)
    li.add_argument("--timeout", type=float, default=120.0)

    a = p.parse_args(argv)
    if a.cmd == "ref":
        from servecheck.reference import build

        corpus = corpora.load_many(a.corpus)
        ref = build(
            a.model,
            corpus,
            revision=a.revision,
            prompt=a.prompt,
            prompt_name=a.prompt_name,
            device=a.device,
            batch_size=a.batch_size,
            trust_remote_code=a.trust_remote_code,
        )
        ref.save(a.out)
        print(
            f"wrote {len(ref.texts)} reference vectors ({ref.meta['dim']}-d, pooling={ref.meta['pooling']}, "
            f"normalizes={ref.meta['normalizes']}) to {a.out}.npz/.json"
        )
    elif a.cmd == "parity":
        res = asyncio.run(_parity(a))
        _write(res, a.out)
        print(report.parity(res))
        sys.exit(1 if res["overall"]["failing"] else 0)
    elif a.cmd == "invariance":
        a.corpus = a.corpus or ["sib200:3", "edge"]
        res = asyncio.run(_invariance(a))
        _write(res, a.out)
        print(report.invariance(res))
        sys.exit(1 if res.get("verdict") == "FAIL" or res.get("aborted") else 0)
    elif a.cmd == "limits":
        res = asyncio.run(_limits(a))
        _write(res, a.out)
        print(report.limits(res))
        sys.exit(0 if res.get("verdict") == "PASS" else 1)
    else:
        a.corpus = a.corpus or ["sib200:3", "edge"]
        res = asyncio.run(_soak(a))
        _write(res, a.out)
        print(report.soak(res))
        sys.exit(0 if res.get("verdict") == "PASS" else 1)


if __name__ == "__main__":
    main()
