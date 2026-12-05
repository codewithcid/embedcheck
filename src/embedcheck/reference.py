"""Reference vectors: what the model is supposed to return, computed once with sentence-transformers.

A reference is two files next to each other:

- ``<name>.npz``: ``vectors`` (float32, unnormalized, shape (n, dim)) and ``tokens`` (token count per
  text after the model's own truncation)
- ``<name>.json``: the texts, labels and everything needed to reproduce the vectors (model id and
  resolved revision, prompt, max_seq_length, library versions, whether the model normalizes)

Vectors are stored unnormalized so a server that skips normalization can be told apart from one
that pools wrongly. Probes compare directions (cosine) unless told the server should return raw
vectors.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Reference:
    texts: list[str]
    labels: list[str]
    vectors: np.ndarray
    tokens: np.ndarray
    meta: dict

    @classmethod
    def load(cls, path: str | Path) -> Reference:
        p = _stem(path)
        meta = json.loads(Path(f"{p}.json").read_text(encoding="utf-8"))
        arrays = np.load(f"{p}.npz")
        texts, labels = meta.pop("texts"), meta.pop("labels")
        return cls(texts, labels, arrays["vectors"], arrays["tokens"], meta)

    def save(self, path: str | Path) -> None:
        p = _stem(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f"{p}.npz", vectors=self.vectors.astype(np.float32), tokens=self.tokens)
        doc = dict(self.meta, texts=self.texts, labels=self.labels)
        Path(f"{p}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def _stem(path: str | Path) -> Path:
    """`refs/x` or `refs/x.npz` / `refs/x.json` -> `refs/x`. Only those two suffixes are stripped, so a
    name with a dot in it (`qwen3-emb-0.6b`) is kept whole."""
    p = Path(path)
    return p.with_suffix("") if p.suffix in (".npz", ".json") else p


def build(
    model_id: str,
    corpus: list[tuple[str, str]],
    *,
    revision: str | None = None,
    prompt: str | None = None,
    prompt_name: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    trust_remote_code: bool = False,
) -> Reference:
    """Encode `corpus` exactly as sentence-transformers would, in fp32."""
    import sentence_transformers
    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_id,
        revision=revision,
        device=device,
        trust_remote_code=trust_remote_code,
        model_kwargs={"torch_dtype": torch.float32},
    )
    texts = [t for t, _ in corpus]
    labels = [lab for _, lab in corpus]
    # encode(normalize_embeddings=False) still runs a Normalize module that is part of the
    # pipeline, so encode with the same modules minus Normalize to keep the vectors truly raw.
    raw = SentenceTransformer(modules=[m for m in model if type(m).__name__ != "Normalize"], device=device)
    raw.prompts = model.prompts
    vectors = raw.encode(
        texts,
        prompt=prompt,
        prompt_name=prompt_name,
        batch_size=batch_size,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 200,
    )
    # Token counts as the model sees them: prompt included, truncated to max_seq_length.
    full_prompt = (
        prompt if prompt is not None else (model.prompts.get(prompt_name, "") if prompt_name else "")
    )
    tok = model.tokenizer([full_prompt + t for t in texts], truncation=True, max_length=model.max_seq_length)
    tokens = np.array([len(ids) for ids in tok["input_ids"]], dtype=np.int32)

    try:
        resolved = HfApi().model_info(model_id, revision=revision).sha
    except Exception:  # offline or local path
        resolved = revision
    module_names = [type(m).__name__ for m in model]
    disputed = tokenizer_disputes(model_id, resolved, [full_prompt + t for t in texts], model.tokenizer)
    meta = {
        "model": model_id,
        "revision": resolved,
        "prompt": full_prompt,
        "max_seq_length": model.max_seq_length,
        "modules": module_names,
        "normalizes": "Normalize" in module_names,
        "pooling": _pooling_mode(model),
        "dim": int(vectors.shape[1]),
        "dtype": "float32",
        "device": device,
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        # Texts where the HF tokenizer used for the reference disagrees with the model's original
        # SentencePiece model: a server that differs from the reference there may be the right one.
        "disputed": disputed,
    }
    return Reference(texts, labels, np.asarray(vectors, dtype=np.float32), tokens, meta)


SP_FILES = ("sentencepiece.bpe.model", "spiece.model", "tokenizer.model", "sentencepiece.model")


def tokenizer_disputes(model_id: str, revision: str | None, texts: list[str], hf_tokenizer) -> dict:
    """Compare three tokenizations of each text: transformers (what the reference used), the repo's
    tokenizer.json run directly by the `tokenizers` library (what TEI and other Rust/JS servers use),
    and the original SentencePiece model, if the repo ships one.

    transformers can rebuild the tokenizer pipeline in code instead of reading tokenizer.json, so the
    two HF paths can disagree with each other as well as with the original. Returns
    {str(index): {"hf": [...], "tokenizer_json": [...], "original": [...]}} for texts where any of
    them differ, or {"skipped": reason}. WordPiece and byte-level BPE models have no separate
    original, so only SentencePiece models (XLM-R, mT5, e5, bge-m3, ...) are checked.
    """
    try:
        import sentencepiece as spm
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        return {"skipped": "sentencepiece not installed"}
    try:
        files = set(HfApi().list_repo_files(model_id, revision=revision))
    except Exception as e:  # offline or local path
        return {"skipped": f"cannot list repo files: {type(e).__name__}"}
    name = next((f for f in SP_FILES if f in files), None)
    if name is None:
        return {"skipped": "no SentencePiece model in the repo"}
    sp = spm.SentencePieceProcessor(model_file=hf_hub_download(model_id, name, revision=revision))
    tj = None
    if "tokenizer.json" in files:
        from tokenizers import Tokenizer

        tj = Tokenizer.from_file(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    out = {}
    for i, t in enumerate(texts):
        hf, orig = hf_tokenizer.tokenize(t), sp.encode(t, out_type=str)
        raw = tj.encode(t, add_special_tokens=False).tokens if tj is not None else orig
        if hf != orig or raw != orig:
            out[str(i)] = {"hf": hf[:64], "tokenizer_json": raw[:64], "original": orig[:64]}
    return out


def _pooling_mode(model) -> str | None:
    for m in model:
        if type(m).__name__ == "Pooling":
            return getattr(m, "pooling_mode", None) or next(
                (
                    k.removeprefix("pooling_mode_")
                    for k, v in m.get_config_dict().items()
                    if k.startswith("pooling_mode_") and v
                ),
                None,
            )
    return None
