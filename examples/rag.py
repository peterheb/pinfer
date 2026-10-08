#!/usr/bin/env python3
"""Nearest sentences and best answer, out of `pinfer serve` on an embedding model.

    ./pinfer serve models/qwen3-embedding-0.6b.pnf -p 8001
    examples/rag.py                                  # the corpus and questions below
    examples/rag.py --ask "what should I pack for the coast?"
    examples/rag.py --server http://pi5:8001 --file notes.txt   # one passage per line
    ./pinfer serve models/qwen3-reranker-0.6b.pnf -p 8002 -n 32   # a second server
    examples/rag.py --rerank http://127.0.0.1:8002               # ...and rerank the top 5

Standard library only. Two things a retrieval demo does, both a cosine over
/v1/embeddings vectors:

  similar   every passage's closest neighbour in the corpus, which is what a
            deduplicator or a "related items" list is made of;
  answer    for each question, the passages ranked by similarity - the top one
            is what a RAG prompt would quote, and the score gap under it says
            how sure the ranking is.
  rerank    with --rerank, the top --top passages go to a reranker with the
            question, which reads each pair together and answers P(yes) - a
            second model and a second server, and the usual second stage of a
            retrieval pipeline: the embedder is cheap and recalls, the
            reranker is per pair and decides.

Both embedders here are asymmetric: a *query* is prefixed with the model's
instruction and a *passage* with its document prompt, if it has one.
Qwen3-Embedding's query prompt is "Instruct: ...\\nQuery:" and its passages go
bare; EmbeddingGemma 2's are "task: search result | query: " and "title: none
| text: ". The converter records both in the file's metadata (`pinfer info`)
and the server hands them out on /v1/models, which is where this reads them:
the embeddings request has no field for which side a text is on, so the
client prepends. The vectors come back unit length, so the dot product is the
cosine.
"""
import argparse, json, sys, urllib.request

CORPUS = [
    "The ferry to the island runs every two hours from the north pier, weather permitting.",
    "Boats leave for the island from the northern jetty roughly every 120 minutes unless the sea is rough.",
    "Sourdough needs a long, cool proof; twelve hours in the fridge gives a more open crumb.",
    "A Raspberry Pi 5 with 4 GB of RAM runs a 1B-parameter model at about 20 tokens a second.",
    "The library closes at eight on weekdays and at five on Saturdays.",
    "Our return policy allows a full refund within thirty days if the item is unused.",
    "Photosynthesis converts light, water and carbon dioxide into glucose and oxygen.",
    "To reset the router, hold the recessed button for ten seconds until the lights blink.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War.",
    "Kneading develops gluten; a wetter dough can instead be stretched and folded during the bulk rise.",
    "Quantising weights to eight bits costs almost no accuracy and halves the memory a model needs.",
    "Children under twelve travel free on the ferry when accompanied by an adult.",
    "Mitochondria produce most of a cell's ATP through oxidative phosphorylation.",
    "Refunds are issued to the original payment method and take three to five business days.",
    "If the router's status light stays red after a reset, the ISP line is probably down.",
    "The museum's late opening is on Thursdays, when it stays open until ten.",
    "The Peace of Augsburg in 1555 let each prince choose his territory's religion.",
    "Pack a windproof layer for the coast; the temperature drops fast when the fog rolls in.",
    "A 4-bit build of the same model fits in half the bytes and loses a little perplexity.",
    "The bakery sells out of rye by noon most Saturdays.",
]

QUESTIONS = [
    "How often does the boat to the island go?",
    "Do kids pay for the ferry?",
    "How do I get my money back?",
    "What does a Pi 5 manage with a small language model?",
    "Why won't my internet come back after restarting the router?",
    "When did the Thirty Years' War end?",
    "How do I get a more open crumb in my bread?",
]


def prompts(server):
    """The model's query and document prompts, from /v1/models."""
    with urllib.request.urlopen(server + "/v1/models", timeout=60) as r:
        info = json.load(r)["data"][0].get("pinfer", {}).get("embed")
    if info is None:
        sys.exit("%s is not serving an embedding model" % server)
    return info.get("query_prompt", ""), info.get("document_prompt", "")


def embed(server, texts):
    """One request for the whole list; the server embeds them in order."""
    body = json.dumps({"model": "pinfer", "input": texts}).encode()
    req = urllib.request.Request(server + "/v1/embeddings", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    vecs = [None] * len(texts)
    for d in out["data"]:
        vecs[d["index"]] = d["embedding"]
    return vecs, out["usage"]["prompt_tokens"]


def rerank(server, query, docs, top_n=None):
    """/v1/rerank: results come back sorted by relevance_score, indexed into docs."""
    body = {"model": "pinfer", "query": query, "documents": docs}
    if top_n:
        body["top_n"] = top_n
    req = urllib.request.Request(server + "/v1/rerank", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return [(x["index"], x["relevance_score"]) for x in out["results"]], out["usage"]["total_tokens"]


def cosine(a, b):
    """The vectors are unit length, so this is the dot product; the norms are
    divided out anyway so a server that returns raw vectors ranks the same."""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def short(s, n=72):
    return s if len(s) <= n else s[:n - 1] + "…"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--file", help="passages, one per line, instead of the built-in corpus")
    ap.add_argument("--ask", action="append", help="a question (repeatable); default: the built-in ones")
    ap.add_argument("--top", type=int, default=3, help="passages shown per question")
    ap.add_argument("--no-prefix", action="store_true", help="send questions and passages without the model's prompts")
    ap.add_argument("--rerank", metavar="URL", help="a `pinfer serve` on a reranker; the top passages go through it")
    a = ap.parse_args()

    corpus = CORPUS
    if a.file:
        corpus = [l.strip() for l in open(a.file, encoding="utf-8") if l.strip()]
    questions = a.ask or QUESTIONS
    qp, dp = ("", "") if a.no_prefix else prompts(a.server)

    pv, ptok = embed(a.server, [dp + p for p in corpus])
    qv, qtok = embed(a.server, [qp + q for q in questions])
    dims = len(pv[0])
    print("%d passages and %d questions embedded in %d dimensions (%d tokens)\n"
          % (len(corpus), len(questions), dims, ptok + qtok))

    # similar: each passage's nearest neighbour, listed once per pair
    print("== nearest neighbours in the corpus")
    seen = set()
    pairs = []
    for i in range(len(corpus)):
        j = max((k for k in range(len(corpus)) if k != i), key=lambda k: cosine(pv[i], pv[k]))
        if (j, i) in seen:
            continue
        seen.add((i, j))
        pairs.append((cosine(pv[i], pv[j]), i, j))
    for s, i, j in sorted(pairs, reverse=True)[:8]:
        print("  %.3f  %s\n         %s" % (s, short(corpus[i]), short(corpus[j])))

    # answer: the passages ranked for each question
    print("\n== which passage answers the question")
    for q, v in zip(questions, qv):
        ranked = sorted(range(len(corpus)), key=lambda k: -cosine(v, pv[k]))
        print("\n  Q: %s" % q)
        top = ranked[:a.top]
        gap = cosine(v, pv[top[0]]) - cosine(v, pv[top[1]]) if len(top) > 1 else 0.0
        for rank, k in enumerate(top):
            mark = "->" if rank == 0 else "  "
            print("  %s %.3f  %s" % (mark, cosine(v, pv[k]), short(corpus[k])))
        print("     margin over the runner-up: %.3f" % gap)
        if a.rerank:
            # the reranker reads the bare question: its prompt carries its own
            # instruction, and it never sees the embedder's prefix
            res, ntok = rerank(a.rerank, q, [corpus[k] for k in top])
            print("     reranked (%d tokens):" % ntok)
            for rank, (i, s) in enumerate(res):
                moved = "" if top[i] == top[rank] else "  (was #%d)" % (i + 1)
                print("  %s %.3f  %s%s" % ("=>" if rank == 0 else "  ", s, short(corpus[top[i]]), moved))


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as e:
        sys.exit("cannot reach the server: %s (start one with: ./pinfer serve models/qwen3-embedding-0.6b.pnf -p 8001)" % e)
