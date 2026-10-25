#!/usr/bin/env python3
"""Diff pinfer's tokenizer against HuggingFace `tokenizers` on a tricky corpus.

The pre-tokenizers are hand-coded alternations standing in for a regex engine,
so the only honest test is to encode the same strings with the library the
checkpoint was built with and compare id for id:

    python3 tests/tokcheck.py models/minicpm5-1b.pnf \\
            ~/pi5cpm5/dl/MiniCPM5-1B/tokenizer.json

pinfer is asked for `tokenize <model.pnf> --raw --file <text>`, which prints
one id per line and prepends nothing; the reference is `encode(text,
add_special_tokens=False)`, because a post-processor's bos belongs to the chat
template, not to the tokenizer. The text goes through a file rather than
through argv so that a string which looks like an option is still tested.

The corpus deliberately lives on the seams: contraction suffixes in both
cases, digit runs of one to five (the flavours disagree about where a run is
cut), CJK and emoji (multi-byte pre-tokens that make the BPE heap work), runs
of mixed whitespace and newlines (the `\\s+(?!\\S)` backtrack), leading and
trailing spaces, added tokens spelled out in the middle of text, and the empty
string. `--fuzz N` adds N random strings over the same alphabet, which is
what actually finds a branch ordered wrongly.

Byte strings that are not valid UTF-8 are checked separately: the library only
accepts `str`, so for those the test can only assert that pinfer survives them.
A vocabulary without an <unk> has no token for some of those bytes and drops
them, so an empty result is a correct one.

A string the CLI rejects outright is counted as skipped rather than as a
disagreement, so the summary line tells the two cases apart.
"""
import argparse, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

CJK = "汉字测试，这是一句中文。日本語のテキストもあります。한국어도 있습니다"
EMOJI = "👍🏽 family 👨‍👩‍👧‍👦 flag 🇯🇵 zwj ❤️ plain ✓"


def corpus():
    """The strings both tokenizers must agree on."""
    c = [
        "", " ", "  ", "\n", "\n\n", "\t", " \t \n ", "\r\n", "\r\n\r\n",
        "Hello, world!", "hello world", "HELLO WORLD", "  leading spaces",
        "trailing spaces   ", "   both   ", "a", "A", " a", "a ",
        "The quick brown fox jumps over the lazy dog.",
        "Mixed  double  spaces  between  words.",
        "line one\nline two\nline three",
        "para one\n\npara two\n\n\npara three",
        "indent:\n    four spaces\n\ttab\n",
        "trailing newline\n", "\nleading newline",
        "  \n  ", "a  \n  b", "x\n\n  \n y", "end.\n\n",
        "!!!", "!\n\n", "?!@#$%^&*()", "...", "---", "___", "a--b", "(a)[b]{c}",
        "a,b,c", "1,2,3", "$1,234.56", "50%", "3.14159", "-42", "+7", "1e10",
        "C++ and C#", "foo_bar-baz.qux", "https://example.com/a?b=c&d=e#f",
        '{"key": "value", "n": 123}', "<html><body>hi</body></html>",
        "def f(x):\n    return x * 2\n", "a = b'' if c else d''",
        "naïve café résumé", "Ångström", "ÅÄÖ åäö", "ß ẞ",
        "Привет мир", "مرحبا بالعالم", "שלום עולם", "Ελληνικά",
        CJK, "中文" * 8, "日本語abc英語", "汉字123数字",
        EMOJI, "🙂" * 5, "a🙂b", "🙂 🙂  🙂",
        "½ ¼ ¾ ² ³ ①②③ Ⅷ 〇", "α β γ", "→ ← ↔ ∑ ∫",
        " nbsp ", "   em", "　ideographic",
        "é combining", "à́̂ marks",
        "tab\tsep\tvalues", "null-ish \\0 escape",
        "ALLCAPSWORD", "camelCaseWord", "snake_case_word", "kebab-case-word",
        "word1word2", "2nd 3rd 4th", "x1y2z3",
    ]
    # contractions, both cases, attached and detached
    for s in ["s", "t", "re", "ve", "m", "ll", "d", "S", "T", "RE", "VE", "M", "LL", "D",
              "Re", "rE", "Ve", "Ll", "r", "v", "l", "x"]:
        c.append("it'" + s + " here")
        c.append("It'" + s)
        c.append("'" + s)
    # digit runs of 1..5, bare and in context
    for n in range(1, 6):
        d = "1234567890"[:n]
        c += [d, " " + d, d + " ", "a" + d, d + "a", "a" + d + "b",
              "v" + d + ".0", "(" + d + ")", d + "," + d, "x = " + d + ";"]
    c += ["0", "00", "000", "0000", "00000", "007", "1000000", "999999999",
          "2024-01-31", "12:34:56", "1.2.3.4", "0x1F", "1_000_000"]
    # (?i) folds U+017F, the long s, onto s, so 'ſ is a contraction to
    # every case-insensitive flavour (core/tokenizer.c, contraction_len)
    c += ["it'ſ here", "It'ſ", "'ſ", "don'ſx", "'ſt", "a'ſ'ſ"]
    # whitespace runs before a word, the classic backtracking case
    for n in range(1, 6):
        c += [" " * n + "word", "word" + " " * n, " " * n, "a" + " " * n + "b",
              "\n" * n + "word", "word" + "\n" * n, " " * n + "\n" + " " * n + "b"]
    c += gemma_corpus()
    c += cohere_corpus()
    return c


def cohere_corpus():
    """North's two stages (PN_PRETOK_COHERE): digit runs cut in threes from
    their right end only where the run ends at a word boundary, then o200k's
    cased words. So the seams are what a run is followed by - a letter, a
    superscript, an underscore, a mark, nothing - and where an upper-case
    run hands its last letter to the lower-case run after it. Harmless on
    every other vocabulary, which must agree on them too."""
    c = ["1234", "12345", "123456", "1234567", "12345678901234567890", "1,234,567",
         "1234abc", "abc1234", "1234²", "1234_", "1234.", "1234 5678", "x1234y",
         "1234́", "١٢٣٤٥", "١٢٣٤x", "१२३४५ ५", "12³45", "Ⅻ1234", "½1234",
         "$12345.678", "2024年1234", "a1b22c333d4444e55555",
         "camelCase", "HTTPServer", "iPHONE", "XMLHttpRequest", "McDonald's",
         "ÉCOLE normale", "DŽungla Džungla", "ǅx", "ʰello ʰELLO", "ABCdef GHI",
         "ﬁne ﬂow", "THE'S", "Don'T", "WE'LL'VE",
         "!/\n/", "a+/\n", "--/", "))\r\n/", " .Hello", " ...\n\n", "/ /\n/",
         " ́x", "́́", "x́Ýz"]
    return c


def gemma_corpus():
    """The seams of a SentencePiece vocabulary run as BPE (Gemma): the space
    is U+2581 before BPE, so a typed U+2581 must come out as a space would;
    there is no pre-tokenizer, so a long run with no space is one BPE over
    characters; a character with no token falls back to <0xHH> per byte, and
    the text "<0x41>" is not that byte. Harmless on a byte-level vocabulary,
    which has to agree on them too."""
    return [
        "▁", "▁▁", "a▁b", "▁word", "word▁", "a ▁ b",
        "<0x41>", "<0x0A>", "<0xFF> literal", "<unk>", "▁▁▁   ▁",
        "supercalifragilisticexpialidocious" * 4,
        "nospacesatallinthisrunofwordsjusttoseewhatthemergesdowithit",
        "\u0007bell \u001b[31mred\u001b[0m", "​‌‍﻿",
        "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝕞𝕒𝕥𝕙", "𓀀𓀁 hieroglyphs", "𠀀𠀁𪚥 ext-B", "\U0010fffd private",
        "हिन्दी पाठ", "ภาษาไทย", "ქართული", "ᎠᏍᎦᏯ", "ꦗꦮ",
        "task: search result | query: How often does the boat go?",
        "title: none | text: The ferry runs every two hours.",
        "  two leading", "trailing two  ", "\t\ttabs\t", "a\n\n\n\nb",
        "    def f(x):\n        return x", "1234567890123456789",
    ]


def special_corpus(specials):
    """Added tokens have to be matched literally, and only when they are."""
    c = []
    for s in specials:
        c += [s, s + "hello", "hello" + s, s + s, " " + s + " ",
              s + "\n" + s, "before " + s + " after"]
        c.append(s.replace("|", "!", 1))   # a near miss must not match
    return c


FUZZ_ALPHABET = (
    "abcXY '\t\n\r" + "  " + "0159" + ".,!-?<|>_" + "▁" +"汉語" + "🙂👍🏽" + "éß½→" + " 　"
)


# The second alphabet is case and digits, for the flavours that cut digit
# runs by what follows them and words by case (North's): long runs, the
# word characters that are not letters, a combining mark, the long s.
FUZZ_CASED = "aAbZé 0123456789²_.'sſ́\n/!"


def fuzz(n, seed=1, alphabet=FUZZ_ALPHABET):
    """Random strings over the characters the branches disagree about."""
    import random
    r = random.Random(seed)
    return ["".join(r.choice(alphabet) for _ in range(r.randint(1, 24)))
            for _ in range(n)]


MALFORMED = [
    b"\x80", b"\xff", b"\xc0\x80", b"\xc1\xbf", b"\xf5\x80\x80\x80",
    b"\xe2\x28\xa1", b"hello \x80 world", b"\xed\xa0\x80", b"abc\xff\xfedef",
    b"\xf0\x9f\x99",           # truncated emoji
    b"\xe4\xb8",               # truncated CJK
    b"caf\xe9",                # latin-1 e-acute
]


ID_LINE = re.compile(rb"^ *(\d+)(?:\s|$)", re.M)


class Unsupported(Exception):
    """The CLI would not take the string; not a tokenizer disagreement."""


def pinfer_ids(exe, model, text, path):
    """Run one string through the CLI and return its ids.

    The text goes through `--file` rather than through argv, because a string
    that starts with `-` is otherwise read as an option: `-42` is rejected and
    `--` is accepted as the end of the options, so the prompt goes missing and
    the CLI tokenizes an empty chat template instead. Both look like tokenizer
    disagreements and neither is one.

    `tokenize --raw` skips the chat template; it prints one id per line, and
    optionally the piece beside it, so only the leading integer of each line is
    read and the count printed on stderr says how many there should be.
    """
    if isinstance(text, str):
        text = text.encode("utf-8")
    with open(path, "wb") as f:
        f.write(text)
    r = subprocess.run([exe, "tokenize", model, "--raw", "--file", path],
                       capture_output=True)
    # a refusal is an exit status; a signal is a crash, never a skip
    if r.returncode < 0:
        raise RuntimeError("killed by signal %d" % -r.returncode)
    if r.returncode != 0:
        raise Unsupported(r.stderr.decode("utf-8", "replace").strip()[:120])
    ids = [int(m.group(1)) for m in ID_LINE.finditer(r.stdout)]
    want = re.search(rb"(\d+) tokens", r.stderr)
    if want and int(want.group(1)) != len(ids):
        raise RuntimeError("read %d ids, CLI reported %s" % (len(ids), want.group(1).decode()))
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="the .pnf file")
    ap.add_argument("tokenizer_json", help="the checkpoint's tokenizer.json")
    ap.add_argument("--pinfer", default="./pinfer")
    ap.add_argument("--max-print", type=int, default=10)
    ap.add_argument("--fuzz", type=int, default=500,
                    help="random strings over the same alphabet, 0 to skip"
                         " (one process each, so this is the slow part)")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(args.tokenizer_json)
    specials = [t.content for t in hf.get_added_tokens_decoder().values()]
    texts = corpus() + special_corpus(specials[:24]) + fuzz(args.fuzz) \
        + fuzz(args.fuzz // 2, 2, FUZZ_CASED)

    bad = skipped = 0
    with tempfile.TemporaryDirectory(prefix="pinfer-tok-") as tmp:
        # `--raw` prepends the file's bos where the checkpoint's post_processor
        # would have; the reference is add_special_tokens=False, so calibrate on
        # the empty string and drop it.
        bos = pinfer_ids(args.pinfer, args.model, "", os.path.join(tmp, "text"))

        # One process per string, as many at once as there are cpus. Each is a
        # few milliseconds of opening the file and one encode, and in series
        # the strings were 111 of `make check`'s 452 s on the desktop with one
        # core busy (2026-10-19). Each string writes its own file.
        def ours(i, text):
            try:
                return pinfer_ids(args.pinfer, args.model, text,
                                  os.path.join(tmp, "text%d" % i))
            except (Unsupported, RuntimeError) as e:
                return e
        strings = texts + MALFORMED
        with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
            results = list(ex.map(ours, range(len(strings)), strings))

        for text, got in zip(strings, results):
            if isinstance(got, RuntimeError):
                bad += 1
                print("CRASH %r: %s" % (text, got))
            elif isinstance(got, Unsupported):
                skipped += 1
                if skipped == 1 and isinstance(text, str):
                    print("SKIPPED %r: %s (and %s like it)" % (text, got, "others"))
            elif isinstance(text, str):     # a malformed one need only survive
                want = hf.encode(text, add_special_tokens=False).ids
                if want != got[len(bos):]:
                    bad += 1
                    if bad <= args.max_print:
                        print("MISMATCH %r\n  hf     %s\n  pinfer %s"
                              % (text, want, got[len(bos):]))

    print("%d strings + %d malformed byte strings, %d mismatches, %d skipped"
          % (len(texts), len(MALFORMED), bad, skipped))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
