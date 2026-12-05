"""Parity probe: does the server return the reference vector for each text?

Every text is sent to the server and its vector compared with the reference by cosine similarity.
A server running in fp16/bf16 lands around 0.999-0.99999; a pooling, prompt, truncation or
tokenization bug lands well below that, and usually only for some languages or scripts. So
results are grouped by label and a label is flagged when it falls below the threshold or sits far
below the other labels.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from embedcheck.client import EmbedClient
from embedcheck.metrics import health, row_cosine, row_norm, summarize
from embedcheck.reference import Reference


async def run(
    client: EmbedClient,
    ref: Reference,
    *,
    batch_size: int = 8,
    concurrency: int = 4,
    threshold: float = 0.999,
    raw: bool = False,
) -> dict:
    """`raw=True` means the server is expected to return unnormalized vectors (e.g. TEI /embed with
    normalize=false), so their norms are compared with the reference too."""
    n = len(ref.texts)
    starts = list(range(0, n, batch_size))
    responses = await client.embed_many([ref.texts[s : s + batch_size] for s in starts], concurrency)

    dim = ref.vectors.shape[1]
    got = np.full((n, dim), np.nan)
    errors: dict[int, str] = {}
    server_tokens: dict[int, int] = {}
    reordered = 0
    for s, resp in zip(starts, responses, strict=True):
        idx = range(s, min(s + batch_size, n))
        if not resp.ok:
            for i in idx:
                errors[i] = f"HTTP {resp.status}: {resp.error}"
            continue
        if resp.vectors.shape[1] != dim:
            for i in idx:
                errors[i] = f"dimension {resp.vectors.shape[1]} != reference {dim}"
            continue
        got[list(idx)] = resp.vectors
        reordered += resp.reordered
        if batch_size == 1 and resp.prompt_tokens is not None:
            server_tokens[s] = resp.prompt_tokens

    cos = row_cosine(got, ref.vectors)
    ratio = row_norm(got) / (row_norm(ref.vectors) if raw else 1.0)
    must_be_unit = not raw and bool(ref.meta.get("normalizes"))
    disputed = {k for k in (ref.meta.get("disputed") or {}) if k.isdigit()}

    items = []
    for i in range(n):
        problems = [errors[i]] if i in errors else health(got[i])
        if i not in errors and np.isfinite(cos[i]) and cos[i] < threshold:
            problems.append(f"cosine {cos[i]:.6f} < {threshold}")
        if raw and i not in errors and np.isfinite(ratio[i]) and abs(ratio[i] - 1) > 1e-2:
            problems.append(f"norm ratio {ratio[i]:.4f}")
        elif must_be_unit and i not in errors and np.isfinite(ratio[i]) and abs(ratio[i] - 1) > 1e-3:
            problems.append(f"norm {ratio[i]:.4f}, but the model normalizes")
        # Servers count special tokens differently, so a token mismatch is a lead, not a failure.
        notes = []
        if server_tokens.get(i) and server_tokens[i] != int(ref.tokens[i]):
            notes.append(f"tokens {server_tokens[i]} vs reference {int(ref.tokens[i])}")
        # The reference's own tokenizer disagrees with the model's original one here, so a
        # difference is not evidence against the server. Errors and broken vectors still count.
        is_disputed = str(i) in disputed
        if is_disputed and problems and i not in errors and not health(got[i]):
            notes += [f"reference disputed: {p}" for p in problems]
            problems = []
        items.append(
            {
                "i": i,
                "disputed": is_disputed,
                "label": ref.labels[i],
                "cosine": None if not np.isfinite(cos[i]) else float(cos[i]),
                "norm_ratio": None if not np.isfinite(ratio[i]) else float(ratio[i]),
                "ref_tokens": int(ref.tokens[i]),
                "server_tokens": server_tokens.get(i),
                "problems": problems,
                "notes": notes,
            }
        )

    by_label: dict[str, list[int]] = defaultdict(list)
    for i, lab in enumerate(ref.labels):
        by_label[lab].append(i)
    overall = summarize(cos)
    labels = {}
    for lab, idx in sorted(by_label.items()):
        s = summarize(cos[idx])
        s["errors"] = sum(i in errors for i in idx)
        s["failing"] = sum(bool(items[i]["problems"]) for i in idx)
        s["token_mismatch"] = sum(any(n.startswith("tokens") for n in items[i]["notes"]) for i in idx)
        labels[lab] = s

    worst = sorted(
        (it for it in items if it["problems"]),
        key=lambda it: (it["cosine"] is not None, it["cosine"] if it["cosine"] is not None else 0.0),
    )
    return {
        "probe": "parity",
        "server": {"url": client.base_url, "api": client.api, "model": client.model},
        "reference": {
            k: ref.meta.get(k) for k in ("model", "revision", "prompt", "max_seq_length", "pooling")
        },
        "settings": {
            "batch_size": batch_size,
            "concurrency": concurrency,
            "threshold": threshold,
            "raw": raw,
        },
        "overall": overall
        | {
            "errors": len(errors),
            "failing": sum(bool(it["problems"]) for it in items),
            "reordered_responses": reordered,
            "token_mismatch": sum(any(n.startswith("tokens") for n in it["notes"]) for it in items),
            "reference_disputed": len(disputed),
            "disputed_and_differs": sum(
                any(n.startswith("reference disputed") for n in it["notes"]) for it in items
            ),
        },
        "labels": labels,
        "worst": [dict(it, text=ref.texts[it["i"]][:300]) for it in worst[:50]],
        "disputed_items": [
            dict(it, text=ref.texts[it["i"]][:300], tokens=ref.meta["disputed"][str(it["i"])])
            for it in items
            if it["disputed"]
        ][:50],
    }
