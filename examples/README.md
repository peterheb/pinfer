# examples

- `chat.sh` — a chat in the terminal: a system prompt, and `--think` only for the models that have a block.
- `web/index.html` — one static page against `pinfer serve`: streaming, reasoning, JSON mode, tokens/s. Open it from disk.
- `extract.py` — fields out of prose with `response_format: json_object`, thinking off and on. Standard library only.
- `bench.sh` — `pinfer bench` over ssh, N runs per model, printed as a markdown table.
- `intent/` — see its own README.
