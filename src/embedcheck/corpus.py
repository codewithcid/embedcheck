"""Inputs to send to a server. Every corpus is a list of (text, label) pairs; labels group the report.

- ``sib200[:N]``: the first N test sentences of each of the 205 SIB-200 languages (FLORES-200,
  CC BY-SA 4.0), downloaded at run time. Labels are language codes such as ``mal_Mlym``.
- ``edge``: short deterministic inputs that servers handle differently from the reference library:
  zero-width characters, combining marks, emoji sequences, whitespace, very long inputs.
- a file path: ``.txt`` (one text per line), ``.json`` (list of strings or of {"text", "label"})
  or ``.jsonl``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ZWNJ, ZWJ, NBSP = "\u200c", "\u200d", "\u00a0"


def sib200(per_language: int = 60) -> list[tuple[str, str]]:
    from huggingface_hub import HfApi, hf_hub_download

    files = [
        f for f in HfApi().list_repo_files("Davlan/sib200", repo_type="dataset") if f.endswith("/test.tsv")
    ]
    out: list[tuple[str, str]] = []
    for f in sorted(files):
        path = hf_hub_download("Davlan/sib200", f, repo_type="dataset")
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
        lang = f.split("/")[-2]
        out += [(r["text"], lang) for r in rows[:per_language] if r.get("text")]
    return out


def edge() -> list[tuple[str, str]]:
    """Inputs where tokenization, truncation or normalization choices change the vector."""
    long_en = " ".join(["The committee reviewed the proposal and asked for a revised budget."] * 120)
    long_ml = " ".join(
        ["\u0d15\u0d2e\u0d4d\u0d2e\u0d3f\u0d31\u0d4d\u0d31\u0d3f \u0d2c\u0d1c\u0d31\u0d4d\u0d31\u0d4d"] * 300
    )
    return [
        ("hello world", "edge:ascii"),
        ("Hello World", "edge:case"),
        ("HELLO WORLD", "edge:case"),
        ("  hello   world  ", "edge:whitespace"),
        (f"hello{NBSP}world", "edge:nbsp"),
        ("hello\tworld\nnext line", "edge:control-ws"),
        ("caf\u00e9 r\u00e9sum\u00e9", "edge:nfc"),
        ("cafe\u0301 re\u0301sume\u0301", "edge:nfd"),
        (f"\u0d05\u0d35\u0d7b{ZWJ}", "edge:zwj-malayalam"),
        (f"\u0d15\u0d4d{ZWNJ}\u0d37", "edge:zwnj-malayalam"),
        (f"\u0915\u094d{ZWJ}\u0937", "edge:zwj-devanagari"),
        (f"\u0645\u06cc{ZWNJ}\u062e\u0648\u0627\u0647\u0645", "edge:zwnj-persian"),
        ("\u0d15\u0d46\u0d3e\u0d33\u0d4d\u0d33\u0d3e\u0d02", "edge:decomposed-vowel-sign"),
        ("\U0001f468\u200d\U0001f469\u200d\U0001f467 family \U0001f44d\U0001f3fd", "edge:emoji"),
        ("x", "edge:one-char"),
        ("?", "edge:one-char"),
        ("def f(x):\n    return x ** 2  # square", "edge:code"),
        ("https://example.com/path?q=1&r=2#frag", "edge:url"),
        ("12,345.67 \u0967\u0968\u0969 \u0d67\u0d68\u0d69", "edge:digits"),
        (long_en, "edge:long-latin"),
        (long_ml, "edge:long-malayalam"),
    ]


def from_file(path: str | Path) -> list[tuple[str, str]]:
    p = Path(path)
    label = p.stem
    if p.suffix == ".txt":
        return [(line, label) for line in p.read_text(encoding="utf-8").splitlines() if line]
    text = p.read_text(encoding="utf-8")
    rows = (
        json.loads(text) if p.suffix == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
    )
    return [(r, label) if isinstance(r, str) else (r["text"], r.get("label", label)) for r in rows]


def load(spec: str) -> list[tuple[str, str]]:
    if spec == "edge":
        return edge()
    if spec.startswith("sib200"):
        return sib200(int(spec.split(":")[1]) if ":" in spec else 60)
    if Path(spec).exists():
        return from_file(spec)
    sys.exit(f"unknown corpus {spec!r}: use 'edge', 'sib200[:N]' or a file path")


def load_many(specs: list[str]) -> list[tuple[str, str]]:
    """Concatenate corpora, dropping exact duplicate texts (the first label wins)."""
    seen: set[str] = set()
    out = []
    for spec in specs:
        for text, label in load(spec):
            if text not in seen:
                seen.add(text)
                out.append((text, label))
    return out
