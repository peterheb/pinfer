#!/usr/bin/env python3
"""Pull structured fields out of prose with `pinfer serve`, thinking off and on.

    ./pinfer serve models/qwen3.5-0.8b.pnf -p 8000
    examples/extract.py                        # the three samples below
    examples/extract.py --text note.txt        # a file instead
    examples/extract.py --server http://pi5:8000

Standard library only. response_format json_object means the answer is one
valid JSON value and nothing else, so json.loads is the whole check.
"""
import argparse, json, sys, urllib.request

SAMPLES = [
    ("product review",
     "product, rating_out_of_5, price, pros (list), cons (list), recommended (true or false)",
     """Bought the Kestrel 40L pack for three weeks in Patagonia. The frame carries
     weight beautifully - 18 kg on day four and my shoulders were fine. The hip belt
     pockets are too small for a phone, and the rain cover tore at the seam within a
     fortnight. Still the best pack I have owned, at 140 pounds. Four stars, and I
     would buy it again."""),
    ("meeting note",
     "date, attendees (list), decisions (list), action_items (list of objects with owner and task)",
     """Standup, 14 March. Present: Ana, Devi, Marcus, and Priya dialled in from
     Lisbon. We agreed to cut the Postgres migration from the April release and ship
     it in May instead. Devi will write the rollback plan by Friday. Marcus takes the
     flaky integration test - he thinks it is clock skew in CI. Ana is off next week,
     so Priya covers the on-call rota."""),
    ("event announcement",
     "title, date, start_time, end_time, venue, price, registration_url",
     """The Fifth Annual Small Models Meetup is at the Brunswick Centre on Saturday 6
     September, doors at 10:00 and talks from 10:30 until 17:00. Tickets are 25
     pounds, 10 for students, and registration closes on 30 August at
     https://smallmodels.example/2026. Lunch is included; the venue is step-free."""),
]
FILE_FIELDS = "title, summary, key_points (list), people (list), dates (list)"


def extract(server, fields, text, thinking):
    body = {
        "messages": [
            {"role": "system", "content":
                "Extract the fields from the user's text. Reply with one JSON object "
                "and exactly these keys: " + fields + ". Use null for anything the "
                "text does not say."},
            {"role": "user", "content": " ".join(text.split())},
        ],
        "response_format": {"type": "json_object"},
        "enable_thinking": thinking,
        "think_budget": 160,   # a small model will otherwise reason for a while
        "max_tokens": 400,
        "temperature": 0,
    }
    req = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        msg = json.load(r)["choices"][0]["message"]
    return msg.get("content", ""), msg.get("reasoning_content", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--text", help="a file to extract from instead of the samples")
    ap.add_argument("--no-think", action="store_true", help="skip the thinking pass")
    a = ap.parse_args()

    samples = SAMPLES
    if a.text:
        samples = [(a.text, FILE_FIELDS, open(a.text).read())]

    failed = 0
    for name, fields, text in samples:
        for thinking in [False] if a.no_think else [False, True]:
            label = "%s, thinking %s" % (name, "on" if thinking else "off")
            print("\n=== " + label)
            content, reasoning = extract(a.server, fields, text, thinking)
            if reasoning:
                # a separate field from content: the block never reaches the JSON
                print("reasoning (%d chars): %s..." % (len(reasoning), " ".join(reasoning.split())[:160]))
            try:
                print(json.dumps(json.loads(content), indent=2))
                print("parse: pass")
            except ValueError as e:
                print(repr(content))
                print("parse: FAIL (%s)" % e)
                failed += 1
    print("\n%d failed" % failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
