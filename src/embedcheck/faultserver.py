"""A small embedding server with bugs you can switch on, to prove each probe catches what it claims.

It wraps a sentence-transformers model (fp32, CPU by default) behind the OpenAI ``/v1/embeddings``
and TEI ``/embed`` APIs. Faults model bugs real servers have had:

- ``cls``:       CLS pooling where the model declares mean pooling
- ``pad-leak``:  mean pooling over padding positions too, so a vector depends on the longest text
                 in its batch
- ``race``:      results parked in a buffer shared by all requests while the handler yields, so a
                 concurrent request can return another request's vectors
- ``trunc-32``:  truncation at 32 tokens instead of the model's max_seq_length
- ``no-norm``:   skip the model's Normalize module
- ``leak``:      keep 256 KiB per request forever (a request-scoped object that is never released)
- ``decay``:     after 300 requests, return all-zero vectors with HTTP 200 (state corrupted under
                 sustained load)
- ``hoard``:     keep 256 KiB per request while busy and release it all after 1 s without requests
                 (an allocator that holds pages under load and trims them when idle; not a leak)
- ``warmup``:    keep 256 KiB per request for the first 600 requests only (a cache filling up and
                 then staying full; not a leak)

Run: ``python -m embedcheck.faultserver MODEL --fault pad-leak --port 8811``
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import threading
import time

import numpy as np

FAULTS = ("cls", "pad-leak", "race", "trunc-32", "no-norm", "leak", "decay", "hoard", "warmup")
DECAY_AFTER = 300
WARMUP_REQUESTS = 600
HOARD_IDLE_S = 1.0


def _trim_heap() -> None:
    """Give freed heap memory back to the OS.

    glibc keeps freed blocks of this size in the process heap, so without this the memory would
    stay resident on Linux. Windows' heap returns it on free; elsewhere this does nothing.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def create_app(model_id: str, faults: set[str], device: str = "cpu"):
    import torch
    from fastapi import FastAPI
    from sentence_transformers import SentenceTransformer

    unknown = faults - set(FAULTS)
    if unknown:
        raise ValueError(f"unknown faults {sorted(unknown)}; choose from {FAULTS}")
    model = SentenceTransformer(model_id, device=device, model_kwargs={"torch_dtype": torch.float32})
    normalizes = any(type(m).__name__ == "Normalize" for m in model)
    # The same modules minus Normalize: unnormalized vectors, which we normalize ourselves on request.
    raw = SentenceTransformer(modules=[m for m in model if type(m).__name__ != "Normalize"], device=device)
    lock = threading.Lock()
    shared: dict[str, np.ndarray] = {}
    retained: list[bytearray] = []  # the `leak` fault's never-freed allocations
    served = [0]
    hoarded: list[bytearray] = []  # the `hoard` fault's allocations, released when idle
    last_request = [time.monotonic()]

    if "hoard" in faults:

        def trimmer():
            while True:
                time.sleep(HOARD_IDLE_S / 4)
                if hoarded and time.monotonic() - last_request[0] > HOARD_IDLE_S:
                    hoarded.clear()
                    _trim_heap()

        threading.Thread(target=trimmer, daemon=True).start()

    def encode(texts: list[str], normalize: bool) -> tuple[np.ndarray, int]:
        # Everything that touches the tokenizer stays under the lock: a fast tokenizer's
        # padding/truncation settings are shared state, and two threads using it at once corrupt
        # each other's batches.
        with lock, torch.no_grad():
            max_len = 32 if "trunc-32" in faults else model.max_seq_length
            n_tokens = sum(
                len(x) for x in raw.tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]
            )
            if faults & {"cls", "pad-leak"}:
                tok = raw.tokenizer(
                    texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
                ).to(device)
                hidden = raw[0].auto_model(**tok).last_hidden_state
                # cls: first token. pad-leak: average every position, padding included.
                vecs = (hidden[:, 0] if "cls" in faults else hidden.mean(dim=1)).float().cpu().numpy()
            else:
                old = raw.max_seq_length
                raw.max_seq_length = max_len
                try:
                    vecs = raw.encode(texts, convert_to_numpy=True, batch_size=len(texts))
                finally:
                    raw.max_seq_length = old
            if normalize:
                vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs, n_tokens

    async def run(texts: list[str], normalize: bool | None) -> tuple[np.ndarray, int]:
        # None = what the model itself does (OpenAI API); TEI's /embed passes its `normalize` flag.
        normalize = normalizes if normalize is None else normalize
        vecs, n_tokens = await asyncio.to_thread(encode, texts, normalize and "no-norm" not in faults)
        if "race" in faults:
            shared["out"] = vecs
            await asyncio.sleep(0.002)  # yield: another request may overwrite the buffer here
            vecs = shared["out"]
        served[0] += 1
        last_request[0] = time.monotonic()
        if "leak" in faults or ("warmup" in faults and served[0] <= WARMUP_REQUESTS):
            retained.append(bytearray(range(256)) * 1024)  # 256 KiB, non-zero so the pages are committed
        if "hoard" in faults:
            hoarded.append(bytearray(range(256)) * 1024)
        if "decay" in faults and served[0] > DECAY_AFTER:
            vecs = np.zeros_like(vecs)
        return vecs, n_tokens

    app = FastAPI()

    @app.post("/v1/embeddings")
    async def openai_embed(body: dict):
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        vecs, n_tokens = await run(inputs, None)
        return {
            "object": "list",
            "model": body.get("model", model_id),
            "data": [
                {"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)
            ],
            "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens},
        }

    @app.post("/embed")
    async def tei_embed(body: dict):
        inputs = body["inputs"] if isinstance(body["inputs"], list) else [body["inputs"]]
        vecs, _ = await run(inputs, body.get("normalize", True))
        return vecs.tolist()

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--fault", action="append", default=[], choices=FAULTS)
    p.add_argument("--port", type=int, default=8811)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    uvicorn.run(
        create_app(a.model, set(a.fault), a.device), host="127.0.0.1", port=a.port, log_level="warning"
    )


if __name__ == "__main__":
    main()
