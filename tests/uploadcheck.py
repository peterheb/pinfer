"""tools/models-upload.sh against a stand-in for bunny's storage API, which
checks each PUT's AccessKey and Checksum as bunny does and lists a folder as
JSON. Each file must land at ZONE/<12 digits of its SHA-256>/NAME; a second
run must send nothing; --expect must refuse a file that is not the one its
sums list before anything is sent; a listing with another size, a body
changed on the way and a wrong password must each stop the run; and the
password must be in none of the script's output. Standard library and curl.

    python3 tests/uploadcheck.py tools/models-upload.sh
"""
import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

KEY = "the-zone-password-for-this-test"
ZONE = "models-test"


class Zone(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    files, puts, fault = {}, 0, ""   # fault: "", "size" or "corrupt"

    def log_message(self, *args):
        pass

    def answer(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Zone.puts += 1
        if self.headers.get("AccessKey") != KEY:
            return self.answer(401, b'{"HttpCode":401,"Message":"Unauthorized"}')
        if Zone.fault == "corrupt":
            body = body[:-1] + bytes([body[-1] ^ 1])
        if self.headers.get("Checksum") != hashlib.sha256(body).hexdigest().upper():
            return self.answer(400, b'{"HttpCode":400,"Message":"Checksum mismatch"}')
        Zone.files[self.path] = body
        self.answer(201, b'{"HttpCode":201,"Message":"File uploaded."}')

    def do_GET(self):
        if self.headers.get("AccessKey") != KEY:
            return self.answer(401, b'{"HttpCode":401,"Message":"Unauthorized"}')
        d = self.path
        held = [(p[len(d):], b) for p, b in Zone.files.items() if p.startswith(d) and "/" not in p[len(d):]]
        if not held:
            return self.answer(404, b'{"HttpCode":404,"Message":"Object Not Found"}')
        more = 1 if Zone.fault == "size" else 0
        self.answer(200, json.dumps([{"ObjectName": n, "Length": len(b) + more,
                                      "Checksum": hashlib.sha256(b).hexdigest().upper()}
                                     for n, b in held]).encode())


def main():
    script = sys.argv[1]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Zone)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_port
    bad, n, said = [], [0], []

    def check(what, ok, r=None):
        n[0] += 1
        if not ok:
            bad.append("FAIL %s%s" % (what, ": exit %d, %r" % (r.returncode, (r.stdout + r.stderr)[-300:])
                                      if r else ""))

    with tempfile.TemporaryDirectory() as d:
        def put(name, data):
            p = os.path.join(d, name)
            with open(p, "wb") as f:
                f.write(data)
            return p, hashlib.sha256(data).hexdigest()

        def run(*args, key=KEY):
            with open(os.path.join(d, "key"), "w") as f:
                f.write(key + "\n")
            r = subprocess.run(["bash", script, *args], capture_output=True, text=True,
                               env=dict(os.environ, BUNNY_STORAGE_KEY_FILE=os.path.join(d, "key")))
            said.append(r.stdout + r.stderr)
            return r

        def there(path, h, name):
            return Zone.files.get("/%s/%s/%s" % (ZONE, h[:12], name)) == open(path, "rb").read()

        model, hm = put("tiny.pnf", os.urandom(4096))
        text, ht = put("apache-2.0.txt", b"Apache License\nVersion 2.0, January 2004\n")
        r = run(base, ZONE, model, text)
        check("two files at their addresses", r.returncode == 0 and there(model, hm, "tiny.pnf")
              and there(text, ht, "apache-2.0.txt") and r.stdout.count("SHA-256 checked") == 2, r)
        puts = Zone.puts
        r = run(base, ZONE, model, text)
        check("a second run sends nothing", r.returncode == 0 and Zone.puts == puts
              and r.stdout.count("already there") == 2, r)

        good, hg = put("good.pnf", os.urandom(512))
        stale, hs = put("stale.pnf", os.urandom(512))
        sums = os.path.join(d, "sums")
        with open(sums, "w") as f:
            f.write("%s  models/good.pnf\n%s  models/stale.pnf\n" % (hg, "0" * 64))
        r = run("--expect", sums, base, ZONE, good, stale)
        check("--expect refuses a stale copy before anything is sent", r.returncode == 1
              and Zone.puts == puts and "stale.pnf: SHA-256" in r.stderr, r)
        with open(sums, "w") as f:
            f.write("%s  models/good.pnf\n%s  models/stale.pnf\n" % (hg, hs))
        r = run("--expect", sums, base, ZONE, good, stale)
        check("--expect sends the files its sums list", r.returncode == 0 and there(good, hg, "good.pnf")
              and there(stale, hs, "stale.pnf"), r)

        for fault, what in (("size", "a listing with another size"), ("corrupt", "a body changed on the way")):
            Zone.fault = fault
            f, h = put(fault + ".pnf", os.urandom(512))
            r = run(base, ZONE, f)
            check(what + " stops the run", r.returncode != 0, r)
        Zone.fault = ""
        f, h = put("locked.pnf", os.urandom(512))
        r = run(base, ZONE, f, key="not-the-password")
        check("a wrong password stops the run", r.returncode != 0 and not there(f, h, "locked.pnf"), r)
    check("the password is in none of the output", not any(KEY in s for s in said))
    srv.shutdown()
    for line in bad:
        print(line)
    print("uploadcheck: %d of %d checks ok" % (n[0] - len(bad), n[0]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
