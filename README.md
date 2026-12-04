# servecheck

Check that a model server returns what the model is supposed to return.

An embedding server can answer every request with HTTP 200 and still be wrong: for some scripts
only, only when a short text shares a batch with a long one, or only when many requests are in
flight. `servecheck` looks for those failures from the outside, over HTTP, with any server that
speaks the OpenAI `/v1/embeddings`, Ollama `/api/embed` or TEI `/embed` API.

| probe | compares | finds |
|---|---|---|
| `parity` | server vs sentence-transformers fp32 reference, per language | pooling, prompt, truncation, tokenization and normalization bugs |
| `invariance` | server vs itself: alone, in batches, under concurrency | padding leaks, batch-dependent pooling, shared buffers, crossed responses |

```bash
pip install -e ".[ref]"

# 1. reference vectors (once per model)
servecheck ref intfloat/multilingual-e5-small --corpus sib200:20 --corpus edge --prompt "query: " --out refs/me5s

# 2. the server against the reference
servecheck parity --ref refs/me5s --url http://localhost:8000 --model intfloat/multilingual-e5-small

# 3. the server against itself
servecheck invariance --url http://localhost:8000 --model intfloat/multilingual-e5-small --corpus sib200:3
```

`python -m servecheck.faultserver MODEL --fault pad-leak` starts a server with a known bug; the test
suite uses it to show each probe catches the bug class it claims to.

SIB-200 / FLORES-200 sentences (CC BY-SA 4.0) are downloaded at run time and not redistributed.

License: Apache-2.0
