# embedcheck

Check that a model server returns what the model is supposed to return.

An embedding server can answer every request with HTTP 200 and still be wrong: for some scripts
only, only when a short text shares a batch with a long one, only after hours of load, or only for
inputs at the edge of its contract. `embedcheck` looks for those failures from the outside, over
HTTP, with any server that speaks the OpenAI `/v1/embeddings`, Ollama `/api/embed` or TEI `/embed`
API.

| probe | compares | finds |
|---|---|---|
| `parity` | server vs a sentence-transformers fp32 reference, per language | pooling, prompt, truncation, tokenization and normalization bugs |
| `invariance` | server vs itself: alone, in batches, with duplicates, under concurrency; by cosine and bit for bit | padding leaks, batch-dependent pooling, shared buffers, crossed responses, broken batch-invariance modes |
| `soak` | sustained load: memory, sentinel vectors re-checked at checkpoints, errors, latency | memory leaks, state that degrades under load, error bursts |
| `limits` | edge-of-contract inputs, each followed by a liveness check | crashes, 5xx for bad input, hangs, memory spikes (run only against servers you operate) |

## What it found

Runs on an RTX 3050 laptop GPU (4 GB) against BAAI/bge-m3 (CLS pooling, XLM-R) and
Qwen/Qwen3-Embedding-0.6B (last-token pooling), with 2,038 SIB-200 sentences in 205 languages plus
edge cases.

| server | bge-m3 | Qwen3-Embedding-0.6B |
|---|---|---|
| Ollama 0.40 | server-side failures returned as HTTP 400, so clients don't retry them ([ollama#20160](https://github.com/ollama/ollama/pull/20160), fix) | text that isn't NFC-normalized gets different embeddings: Bengali, Punjabi, Devanagari nukta, decomposed accents ([ollama#20191](https://github.com/ollama/ollama/issues/20191)) |
| TEI 1.10.1 (GPU) | clean; the remaining deviation is TEI's deliberate tanh GeLU | clean |
| vLLM 0.34 | clean | clean; batch-dependent at about 1e-4 in bf16. With `VLLM_BATCH_INVARIANT=1`, up to 7% of vectors still differ from the single-request result by an ulp, from the final normalization ([vllm#72091](https://github.com/vllm-project/vllm/pull/72091), fix) |

Two findings were in libraries rather than servers:

- transformers v5 tokenizes bge-m3 input that ends in whitespace differently from v4 and from
  TEI (median cosine 0.9976, down to 0.956), reported with measurements on
  [transformers#50674](https://github.com/huggingface/transformers/issues/50674).
- llama.cpp's fix for missing NFC normalization is opt-in through a GGUF key that no Qwen model in
  the Ollama library has, raised on
  [llama.cpp#30708](https://github.com/ggml-org/llama.cpp/pull/30708).

## Usage

```bash
pip install -e ".[ref,soak]"

# 1. reference vectors (once per model)
embedcheck ref BAAI/bge-m3 --corpus sib200:10 --corpus edge --device cuda --out refs/bge-m3

# 2. the server against the reference (--raw also checks vector norms)
embedcheck parity --ref refs/bge-m3 --url http://localhost:8080 --model bge-m3 --api tei --raw

# 3. the server against itself
embedcheck invariance --url http://localhost:8080 --model bge-m3 --api tei --corpus sib200:10

# 4. 20k requests, sampling the container's memory and the GPU's
embedcheck soak --url http://localhost:8080 --model bge-m3 --api tei --corpus sib200:10 \
    --requests 20000 --docker tei --gpu

# 5. edge-of-contract inputs, only against a server you operate
embedcheck limits --url http://localhost:8080 --model bge-m3 --api tei --docker tei
```

Every command takes `--out FILE` to save the full JSON result.

## How it avoids false alarms

- **The reference is checked first.** Each text is tokenized three ways: transformers, the repo's
  `tokenizer.json` run directly (what Rust and JS servers use), and the original SentencePiece
  model when there is one. Texts on which they disagree are reported as disputed, not counted
  against the server.
- **Reference vectors are raw.** They are computed without the model's Normalize module, so a
  server that skips normalization can be told apart from one that pools wrongly.
- **Precision is taken into account.** An fp16 server typically matches the fp32 reference to
  1e-5, a bf16 one to about 1e-3, and a quantized one less closely. Set `--threshold` to suit.
- **A leak needs three signals:** memory rising with requests served (t > 5, over 32 MiB), still
  rising over the last half of the run, and still held after the load stops (`--idle-s`).
  Allocator warm-up and memory that is trimmed later are not reported.
- **Inputs a server refuses on their own** (e.g. longer than its max length) are left out of
  `invariance` and `soak` and listed, instead of failing every batch they land in.
- **Run `limits` from inside the server's network for very large bodies.** Docker Desktop's port
  forwarder on Windows can stall a multi-MB upload that the server has already refused.

## Testing the probes

`python -m embedcheck.faultserver MODEL --fault pad-leak` starts a server with a known bug. Faults:
`cls`, `pad-leak`, `race`, `trunc-32`, `no-norm`, `leak`, `decay`, and two that must *not* be
reported: `hoard` (memory given back when idle) and `warmup` (growth that levels off). The test
suite runs each probe against these and against a clean server.

```bash
pip install -e ".[dev]"
pytest
```

SIB-200 / FLORES-200 sentences (CC BY-SA 4.0) are downloaded at run time and not redistributed.

License: Apache-2.0
