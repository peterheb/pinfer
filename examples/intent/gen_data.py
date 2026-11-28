#!/usr/bin/env python3
"""Make train.jsonl and val.jsonl: spoken commands paired with the JSON they mean.

    python3 gen_data.py                 # 1500 train, 150 val, seed 7

Templates and device synonyms are crossed with numbers, units, chaining,
casing and a few typos. The split holds out whole paraphrase templates and
whole device-action pairs, so a validation row is phrasing or a combination
the model has never been shown; a random row split would only measure how
well it memorised this generator.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The order every step's keys are written in. One order everywhere means the
# model learns one shape, and a diff of two records is a diff of the content.
KEY_ORDER = ["action", "device", "level", "count", "interval_s", "duration_s"]


def load_devices(path=None):
    with open(path or os.path.join(HERE, "devices.json"), encoding="utf-8") as f:
        return json.load(f)


def system_prompt(dev=None):
    """The one system turn, built from devices.json so the list has one home."""
    dev = dev or load_devices()
    by_kind = {}
    for name, d in dev["devices"].items():
        by_kind.setdefault(d["kind"], []).append(name)
    devices = "; ".join("%s (%s)" % (", ".join(v), k) for k, v in by_kind.items())
    return (
        "You control a Raspberry Pi.\n"
        "Devices: %s.\n"
        "Actions: on, off, toggle, set (level 0-100, led only), blink (count, "
        "interval_s), wait (duration_s), query (device). Any step may add "
        "duration_s, which undoes it after that many seconds.\n"
        "Answer with one JSON object: {\"steps\": [...]}, or "
        "{\"error\": \"unsupported\"} if the request is not about these devices."
        % devices)


def step(action, **kw):
    s = {"action": action}
    for k in KEY_ORDER[1:]:
        if k in kw and kw[k] is not None:
            s[k] = kw[k]
    return s


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


# ------------------------------------------------------------- vocabulary --

# Each device's synonyms. The first is the plain one; the rest are what a
# person types when they are not reading the device list.
SYNONYMS = {
    "led_red": ["the red led", "the red LED", "red led", "the red light",
                "the red one", "the red lamp", "led_red"],
    "led_green": ["the green led", "the green LED", "green led", "the green light",
                  "the green one", "the green lamp", "led_green"],
    "fan": ["the fan", "fan", "the cooling fan", "the extractor fan", "the case fan",
            "the extractor", "the cooler"],
    "pump": ["the pump", "pump", "the water pump", "the irrigation pump",
             "the water", "the watering"],
    "buzzer": ["the buzzer", "buzzer", "the beeper", "the alarm", "the sounder",
               "the noise", "the siren"],
    "temp": ["the temperature", "the temp", "the temp sensor", "the thermometer",
             "how warm it is", "the room temperature"],
    "door": ["the door", "the door sensor", "the door switch", "the door contact"],
}

# Templates per action. The two marked HELD are kept out of training: a
# validation row built from one measures paraphrase, not recall.
HELD = 2

PHRASES = {
    "on": ["turn on {d}", "switch on {d}", "turn {d} on", "power up {d}",
           "light up {d}", "start {d}", "{d} on", "activate {d}", "fire up {d}",
           "get {d} going", "put {d} on", "enable {d}",
           "bring {d} up", "give me {d}"],
    "off": ["turn off {d}", "switch off {d}", "turn {d} off", "power down {d}",
            "stop {d}", "{d} off", "shut down {d}", "kill {d}", "cut {d}",
            "disable {d}", "take {d} off", "no more {d}",
            "shut {d} down", "quit {d}"],
    "toggle": ["toggle {d}", "flip {d}", "switch {d} over", "invert {d}",
               "toggle the state of {d}", "flip {d} over", "change {d}",
               "swap {d} over", "the other way for {d}"],
    "set": ["set {d} to {lvl}", "dim {d} to {lvl}", "put {d} at {lvl}",
            "{d} to {lvl}", "set the brightness of {d} to {lvl}",
            "make {d} {lvl}", "run {d} at {lvl}", "bring {d} to {lvl}",
            "{d} at {lvl}", "adjust {d} to {lvl}",
            "take {d} down to {lvl}", "level {d} at {lvl}"],
    "blink": ["blink {d} {n}", "flash {d} {n}", "pulse {d} {n}",
              "make {d} blink {n}", "blink {d} {n} please", "have {d} flash {n}",
              "blink {d}, {n}", "strobe {d} {n}", "give me {n} on {d}"],
    "wait": ["wait {t}", "wait for {t}", "pause for {t}", "hold for {t}",
             "sleep {t}", "do nothing for {t}", "leave it {t}", "delay {t}"],
    "query": ["what is {d}", "read {d}", "check {d}", "how is {d}",
              "tell me {d}", "what's {d}", "status of {d}", "get {d}",
              "{d}?", "give me a reading from {d}",
              "what does {d} say", "report {d}"],
}

# Phrasing that only makes sense for one kind, added to that kind's pool.
KIND_PHRASES = {
    ("buzzer", "blink"): ["beep {d} {n}", "sound {d} {n}", "buzz {n}"],
    ("buzzer", "on"): ["sound {d}", "make noise"],
    ("led", "on"): ["light {d}"],
    ("relay", "on"): ["run {d}", "switch {d} on now"],
    ("sensor", "query"): ["how {q} is it", "is it {q}"],
}

# The pairs kept entirely out of training. Each is a device doing an action it
# is never trained on, so validation asks whether the schema generalized
# across devices rather than whether this pair was memorised.
HELD_PAIRS = [("pump", "toggle"), ("led_green", "blink"), ("buzzer", "off"),
              ("fan", "query"), ("led_red", "set")]

# (text, seconds). Digits, words, minutes, and the two phrases a person
# reaches for instead of a number.
DURATIONS = [("5 seconds", 5), ("ten seconds", 10), ("10 seconds", 10),
             ("30 seconds", 30), ("thirty seconds", 30), ("half a minute", 30),
             ("a minute", 60), ("one minute", 60), ("2 minutes", 120),
             ("two minutes", 120), ("a couple of minutes", 120),
             ("five minutes", 300), ("5 min", 300), ("15 seconds", 15),
             ("three seconds", 3), ("20s", 20), ("a second", 1),
             ("90 seconds", 90), ("quarter of an hour", 900),
             ("ten minutes", 600)]

# (text, level)
LEVELS = [("50", 50), ("50%", 50), ("half", 50), ("half brightness", 50),
          ("a quarter", 25), ("25%", 25), ("three quarters", 75), ("75", 75),
          ("full", 100), ("full brightness", 100), ("max", 100), ("100%", 100),
          ("20 percent", 20), ("a tenth", 10), ("10%", 10), ("eighty", 80),
          ("80%", 80), ("30", 30), ("a third", 33), ("zero", 0), ("0", 0),
          ("60 percent", 60), ("minimum", 0), ("5%", 5), ("90", 90)]

# (text, count)
COUNTS = [("3 times", 3), ("three times", 3), ("twice", 2), ("2 times", 2),
          ("a couple of times", 2), ("five times", 5), ("5 times", 5),
          ("ten times", 10), ("10 times", 10), ("four times", 4),
          ("once", 1), ("a few times", 3), ("seven times", 7), ("20 times", 20)]

# A quantity is rarely exact in speech. The number is unchanged; only the
# words around it move.
HEDGES = ["", "", "", "", "about {x}", "around {x}", "roughly {x}", "{x} or so",
          "{x} ish", "somewhere near {x}"]

# A command usually arrives with a reason attached, and the reason is not a
# second command. Without these the model reads the comma as another step.
REASONS = [", it's getting hot in here", ", it's too dark", " so i can see",
           ", the soil is dry", " because i can't find the board",
           ", it's overflowing", " - the room is stuffy", ", i'm going out",
           " so i know it's working", ", the plants need it", " for the night"]

# The device is named, then referred to. The command itself says only "it".
PREAMBLES = ["{d} is too loud", "{d} is still on", "{d} has been on all night",
             "{d} is annoying me", "i left {d} running", "{d} is off",
             "i can't hear {d}", "{d} looks wrong"]

# (text, interval_s), appended to a blink
INTERVALS = [(" every 2 seconds", 2), (" every second", 1),
             (" with a half second gap", 0.5), (" at half second intervals", 0.5),
             (" 5 seconds apart", 5), (" every three seconds", 3),
             (" with 2 seconds between", 2), (" slowly, one every 4 seconds", 4)]

# How a duration_s clause is hung off an ordinary step.
FOR_CLAUSE = [" for {t}", " for {t} then off", " for {t} and then off",
              " for the next {t}", ", {t}"]

CONNECTORS = [" and ", " then ", ", ", ", then ", " and then ", ". ",
              ". after that ", ", after that ", "; ", " next ", ", also "]

POLITE_PRE = ["", "", "", "", "please ", "could you ", "can you ", "hey, ",
              "ok ", "i want you to ", "pi, "]
POLITE_POST = ["", "", "", "", "", " please", " thanks", " for me", " now"]
PUNCT = ["", "", "", ".", ".", "!", " "]
QUESTION = ("what", "what's", "how", "is", "status")

# Out of scope: not about these devices at all, or about a device that is not
# on the list. The answer is the error object and nothing else.
OOS = ["what's the weather like tomorrow", "tell me a joke",
       "what time is it", "who won the cup final", "play some music",
       "turn on the kettle", "open the garage door", "switch on the heating",
       "set the thermostat to 21", "start the dishwasher",
       "what is 17 times 4", "remind me to call mum at six",
       "order more filament", "turn on the tv", "dim the kitchen lights",
       "how do i flash an sd card", "write me a python script",
       "send an email to sam", "what is the capital of france",
       "turn on the sprinklers", "unlock the front door",
       "set an alarm for 7am", "book a table for two",
       "translate this into german", "what's on my calendar",
       "increase the volume", "turn the radiator up", "feed the cat",
       "close the blinds", "restart the router", "what's my ip address",
       "install home assistant", "is it going to rain",
       "turn on the porch light", "start the washing machine",
       "power up the laser cutter", "what's the score",
       "make me a coffee", "switch the projector on", "how old is the pi",
       "tell me a story about a fan", "what does gpio mean",
       "run the 3d printer", "turn off the lights upstairs"]
OOS_HELD = 8            # the last N are validation only


def kind_of(dev, name):
    return dev["devices"][name]["kind"]


def templates(dev, action, device, split):
    """The phrase templates this (action, device) may use in this split."""
    pool = list(PHRASES[action])
    extra = KIND_PHRASES.get((kind_of(dev, device), action), []) + \
        KIND_PHRASES.get((device, action), [])
    train, held = pool[:-HELD], pool[-HELD:]
    if split == "train":
        return train + extra
    # A held-out pair is already unseen, so it is asked in familiar words and
    # the row measures one thing; every other validation row gets the held
    # templates, which are the unseen words.
    return train + held if (device, action) in HELD_PAIRS else held


def pairs(dev, action, split):
    """The devices this action may apply to in this split."""
    out = []
    for name, d in dev["devices"].items():
        kinds = dev["actions"][action].get("kinds")
        if kinds and d["kind"] not in kinds:
            continue
        if d["kind"] == "sensor" and action != "query":
            continue
        if action == "query" and d["kind"] != "sensor":
            # a query on an actuator is legal but rare; the held pair is here
            if (name, action) not in HELD_PAIRS:
                continue
        if split == "train" and (name, action) in HELD_PAIRS:
            continue
        out.append(name)
    return out


# ------------------------------------------------------------ one command --

def one(rng, dev, split, device=None, action=None, allow_for=True):
    """One command and its step list, or None if the split has nothing here."""
    # "wait" has no device, so a uniform draw over the actions would make a
    # fifth of the set the one step with the least in it.
    actions = [a for a in PHRASES if pairs(dev, a, split) or a == "wait"]
    weights = [1 if a == "wait" else 3 for a in actions]
    action = action or rng.choices(actions, weights)[0]
    if action == "wait":
        t, secs = rng.choice(DURATIONS)
        pool = templates(dev, "wait", "temp", split)
        if not pool:
            return None
        return rng.choice(pool).format(t=t), [step("wait", duration_s=secs)], None

    cands = pairs(dev, action, split)
    if device and device in cands:
        cands = [device]
    if not cands:
        return None
    device = rng.choice(cands)
    pool = templates(dev, action, device, split)
    if not pool:
        return None
    tpl = rng.choice(pool)

    slots = {"d": rng.choice(SYNONYMS[device])}
    st = step(action, device=device)
    if "{lvl}" in tpl:
        text, level = rng.choice(LEVELS)
        slots["lvl"] = (rng.choice(HEDGES) or "{x}").format(x=text)
        st = step("set", device=device, level=level)
    if "{n}" in tpl:
        text, count = rng.choice(COUNTS)
        slots["n"] = text
        st = step("blink", device=device, count=count)
        if rng.random() < 0.25:
            itext, iv = rng.choice(INTERVALS)
            st["interval_s"] = iv
            tpl = tpl + itext
    if "{q}" in tpl:
        slots["q"] = {"temp": "warm", "door": "open"}.get(device, "on")
    text = tpl.format(**slots)
    if action in ("on", "off", "toggle") and rng.random() < 0.10:
        pre = rng.choice(PREAMBLES).format(d=slots["d"])
        text = pre + ", " + text.replace(slots["d"], "it", 1)

    # duration_s: do it, wait, undo it. Only on the actions where undoing
    # means something, and never on top of a step that already has a count.
    if allow_for and action in ("on", "set", "toggle") and "count" not in st \
            and rng.random() < 0.18:
        t, secs = rng.choice(DURATIONS)
        text = text + rng.choice(FOR_CLAUSE).format(t=t)
        st["duration_s"] = secs
    return text, [st], device


def chain(rng, dev, split):
    """Two or three commands joined the way a person joins them."""
    r = rng.random()
    n = 2 if r < 0.55 else (3 if r < 0.88 else 4)
    parts, steps, last = [], [], None
    for i in range(n):
        got = one(rng, dev, split, allow_for=(i == 0 and rng.random() < 0.3))
        if got is None:
            return None
        text, st, device = got
        # "turn on the pump, wait 10 seconds, then turn it off": the second
        # mention of the same device is a pronoun, which is most of what makes
        # a chain hard.
        if device and device == last and rng.random() < 0.6:
            for syn in SYNONYMS[device]:
                if syn in text:
                    text = text.replace(syn, "it", 1)
                    break
        if steps and st == steps[-1]:
            continue                    # "turn it off, switch it off" is one step
        parts.append(text)
        steps += st
        last = device or last
    text = parts[0]
    for p in parts[1:]:
        text += rng.choice(CONNECTORS) + p
    return text, steps


# -------------------------------------------------------------- roughening --

def typo(rng, s):
    """One keyboard-shaped mistake: a dropped letter, a swap, or a doubling."""
    words = s.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 3]
    if not idx:
        return s
    i = rng.choice(idx)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    kind = rng.randrange(3)
    if kind == 0:
        w = w[:j] + w[j + 1:]
    elif kind == 1:
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    else:
        w = w[:j] + w[j] + w[j:]
    words[i] = w
    return " ".join(words)


def rough(rng, s, reason=True):
    """Politeness, casing, punctuation, and sometimes a mistake."""
    pre = rng.choice(POLITE_PRE)
    # "can you what is the temperature" is not English: the prefixes that want
    # a verb after them are dropped in front of a question.
    if pre.rstrip().endswith(("to", "you")) and s.split(" ")[0] in QUESTION:
        pre = ""
    s = pre + s + rng.choice(POLITE_POST)
    if reason and rng.random() < 0.12:
        s = s + rng.choice(REASONS)
    r = rng.random()
    if r < 0.07:
        s = typo(rng, s)
    elif r < 0.10:
        s = s.replace(" the ", " ", 1)          # a dropped word
    r = rng.random()
    if r < 0.22:
        s = s[0].upper() + s[1:]
    elif r < 0.25:
        s = s.upper()
    return (s + rng.choice(PUNCT)).strip()


# ------------------------------------------------------------------- build --

def record(system, text, obj):
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": text},
                         {"role": "assistant", "content": dumps(obj)}]}


def build(rng, dev, split, n, system, seen):
    out = []
    oos_pool = OOS[:-OOS_HELD] if split == "train" else OOS[-OOS_HELD:]
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        r = rng.random()
        if r < 0.12:
            text = rough(rng, rng.choice(oos_pool), reason=False)
            obj = {"error": "unsupported"}
        else:
            got = chain(rng, dev, split) if r < 0.58 else None
            if got is None:
                got = one(rng, dev, split)
                if got is None:
                    continue
                got = (got[0], got[1])
            text = rough(rng, got[0])
            obj = {"steps": got[1]}
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(record(system, text, obj))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args(argv)

    dev = load_devices()
    system = system_prompt(dev)
    seen = set()
    rng = random.Random(a.seed)
    train = build(rng, dev, "train", a.train, system, seen)
    rng = random.Random(a.seed + 1)
    val = build(rng, dev, "val", a.val, system, seen)

    for name, rows in (("train", train), ("val", val)):
        path = os.path.join(a.out, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(dumps(r) + "\n")
        oos = sum(1 for r in rows
                  if "error" in json.loads(r["messages"][2]["content"]))
        multi = sum(1 for r in rows
                    if len(json.loads(r["messages"][2]["content"])
                           .get("steps", [])) > 1)
        print("%-5s %4d rows  %3d out of scope  %3d multi-step  -> %s"
              % (name, len(rows), oos, multi, path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
