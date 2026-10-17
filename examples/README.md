# examples

- `chat.sh` — a chat in the terminal: a system prompt, and `--think` only for the models that have a block.
- `web/index.html` — one static page against `pinfer serve`: streaming, reasoning, JSON mode, tokens/s. Open it from disk.
- `extract.py` — fields out of prose with `response_format: json_object`, thinking off and on. Standard library only.
- `rag.py` — nearest sentences in a corpus and which passage answers a question, over `/v1/embeddings` on an embedding model (`pinfer serve models/qwen3-embedding-0.6b.pnf -p 8001`); `--rerank URL` sends the top passages through a second server on the reranker (`pinfer serve models/qwen3-reranker-0.6b.pnf -p 8002 -n 32`). Standard library only.
- `bench.sh` — `pinfer bench` over ssh, N runs per model, printed as a markdown table.
- `bench-record.sh` — `pinfer bench --json` here, three runs per model, one JSON record per line with the machine described by its parts, for sharing results.
- `intent/` — see its own README.
