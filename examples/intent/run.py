#!/usr/bin/env python3
"""Say something to the Pi; the model turns it into steps and this runs them.

    ./pinfer serve models/lfm2.5-350m.pnf -p 8800 \
        --lora examples/intent/intent-lfm2.5-350m.pna   # in another shell
    python3 run.py "blink the red led 3 times"
    python3 run.py                                      # a prompt loop

With gpiozero importable the steps drive real pins. Without it — a desktop,
no pins — every step is printed with its timing instead, sensors answer with a
made-up reading, and nothing sleeps for more than a second, so a five minute
plan still finishes while you are looking at it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_data import load_devices, system_prompt      # noqa: E402  (same directory)

MAX_SLEEP = 1.0                 # print mode: the wall clock is not the point


# ---------------------------------------------------------------- the pins --

class Pins:
    """gpiozero, one object per device, made the first time it is asked for."""

    def __init__(self, devices):
        import gpiozero
        self.gz = gpiozero
        self.devices = devices
        self.open = {}

    def get(self, name):
        if name not in self.open:
            d = self.devices[name]
            kind, pin = d["kind"], d.get("pin")
            if kind == "led":
                self.open[name] = self.gz.PWMLED(pin)   # PWM, because of `set`
            elif kind == "buzzer":
                self.open[name] = self.gz.Buzzer(pin)
            else:
                self.open[name] = self.gz.OutputDevice(pin)
        return self.open[name]

    def on(self, name):     self.get(name).on()
    def off(self, name):    self.get(name).off()
    def toggle(self, name): self.get(name).toggle()

    def set(self, name, level):
        self.get(name).value = max(0, min(100, level)) / 100.0

    def blink(self, name, count, interval):
        for i in range(count):
            self.on(name)
            time.sleep(interval)
            self.off(name)
            if i + 1 < count:
                time.sleep(interval)

    def query(self, name):
        if self.devices[name]["kind"] != "sensor":
            return "on" if self.get(name).value else "off"
        # Where a real sensor goes: a DS18B20 on 1-wire for temp, a
        # gpiozero.Button on a reed switch for door.
        return "no sensor wired"

    def sleep(self, secs):
        time.sleep(secs)

    def close(self):
        for d in self.open.values():
            d.close()


class Console:
    """The same interface, printed. What a desktop gets."""

    FAKE = {"temp": "21.4 C", "door": "closed"}

    def __init__(self, devices):
        self.devices = devices

    def say(self, s):
        print("    " + s)

    def on(self, name):     self.say("%s: on" % name)
    def off(self, name):    self.say("%s: off" % name)
    def toggle(self, name): self.say("%s: toggle" % name)

    def set(self, name, level):
        self.say("%s: level %d%%" % (name, level))

    def blink(self, name, count, interval):
        self.say("%s: blink x%d, %g s apart" % (name, count, interval))
        self.sleep(count * interval * 2)

    def query(self, name):
        if self.devices[name]["kind"] != "sensor":
            return "off (nothing is driving a pin here)"
        return "%s (made up; a real one would be read here)" % self.FAKE[name]

    def sleep(self, secs):
        time.sleep(min(secs, MAX_SLEEP))

    def close(self):
        pass


def executor(devices):
    try:
        return Pins(devices), "gpiozero"
    except Exception:                       # not installed, or no pins here
        return Console(devices), "print"


# --------------------------------------------------------------- the model --

def ask(server, system, user, lora):
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 0, "max_tokens": 256,
            # the engine's default repeat penalty is 1.05, which is right for
            # prose and wrong here: this schema repeats "action" and "device"
            # on every step by design, and penalising that costs answers.
            "repeat_penalty": 1.0}
    if lora:
        body["lora"] = "" if lora == "none" else lora   # "" = no adapter at all
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def do(ex, devices, step):
    """One step, and its duration_s if it has one."""
    action = step.get("action")
    name = step.get("device")
    if action == "wait":
        secs = float(step.get("duration_s", 0))
        print("    wait %g s" % secs)
        ex.sleep(secs)
        return
    if name not in devices:
        print("    ? no device %r" % name)
        return
    if action == "query":
        print("    %s: %s" % (name, ex.query(name)))
        return
    if action == "on":
        ex.on(name)
    elif action == "off":
        ex.off(name)
    elif action == "toggle":
        ex.toggle(name)
    elif action == "set":
        ex.set(name, int(step.get("level", 100)))
    elif action == "blink":
        ex.blink(name, int(step.get("count", 1)), float(step.get("interval_s", 0.5)))
    else:
        print("    ? no action %r" % action)
        return
    if "duration_s" in step and action != "blink":
        secs = float(step["duration_s"])
        print("    ... %g s" % secs)
        ex.sleep(secs)
        ex.off(name)


def handle(ex, devices, server, system, lora, line):
    try:
        text = ask(server, system, line, lora)
    except urllib.error.URLError as e:
        print("  %s: %s" % (server, e))
        return
    print("  " + text.strip())
    try:
        obj = json.loads(text)
    except ValueError:
        print("    ? not JSON")
        return
    if "error" in obj:
        print("    (nothing to do)")
        return
    for step in obj.get("steps", []):
        do(ex, devices, step)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="http://127.0.0.1:8800")
    ap.add_argument("--lora", default=None,
                    help="a .pna; the default is whatever the server was started "
                         "with, and none is the base model, for contrast")
    ap.add_argument("command", nargs="*")
    a = ap.parse_args(argv)

    dev = load_devices()
    devices = dev["devices"]
    system = system_prompt(dev)
    ex, how = executor(devices)
    said = ("" if not a.lora else ", base model" if a.lora == "none"
            else ", lora %s" % os.path.basename(a.lora))
    print("%s, %s mode%s" % (a.server, how, said))
    lora = a.lora
    try:
        if a.command:
            handle(ex, devices, a.server, system, lora, " ".join(a.command))
            return 0
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                return 0
            if line in ("quit", "exit"):
                return 0
            if line:
                handle(ex, devices, a.server, system, lora, line)
    finally:
        ex.close()


if __name__ == "__main__":
    sys.exit(main())
