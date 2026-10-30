# examples

- `chat.sh` — a chat in the terminal: a system prompt, and `--think` only for the models that have a block.
- `web/chat.html` — the chat `pinfer serve` gives at `/`: streaming, reasoning, JSON mode, pictures, tokens/s.
- `web/ocr.html` — the workspace `pinfer serve` gives at `/` instead for a file that reads pages: its tasks, a region drawn on a page, a queue of pages.
- `web/common.css`, `web/common.js` — what the two pages share: the brand, the frame, Markdown and math, the settings, the server's state. The build puts them into each page (`web/inline.awk`), so each is one file as served; the sources open from disk as they are, and either page is a start for one of your own.
- `extract.py` — fields out of prose with `response_format: json_object`, thinking off and on. Standard library only.
- `rag.py` — nearest sentences in a corpus and which passage answers a question, over `/v1/embeddings` on an embedding model (`pinfer serve models/qwen3-embedding-0.6b.pnf -p 8001`); `--rerank URL` sends the top passages through a second server on the reranker (`pinfer serve models/qwen3-reranker-0.6b.pnf -p 8002 -n 32`). Standard library only.
- `bench.sh` — `pinfer bench` over ssh, N runs per model, printed as a markdown table.
- `bench-record.sh` — `pinfer bench --json` here, three runs per model, one JSON record per line with the machine described by its parts, for sharing results.
- `intent/` — see its own README.
