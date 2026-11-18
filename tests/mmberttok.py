#!/usr/bin/env python3
"""mmBERT's tokenizer against transformers', id for id, with no network and
no transformers at test time.

    tests/mmberttok.py models/mmbert-small.pnf                 # check
    tests/mmberttok.py models/mmbert-small.pnf --write CKPT    # remake the fixture

The strings are made here, deterministically, from a few sentences in each of
the 39 languages mmBERT's fine-tune is meant for (Latin, Cyrillic, Greek, Han,
kana, Hangul, Arabic, Thai, Devanagari scripts) and a fixed seed: whole
sentences, slices of them cut at any character, pairs joined across spaces,
runs of spaces, tabs and newlines, digits, emoji and characters that fall back
to bytes, the <unusedN> markers a fine-tune uses as speaker tags with and
without spaces around them, <mask> (which takes the whitespace before it in
transformers, not in tokenizer.json: core/tokenizer.c), leading and trailing
whitespace, and the empty string. 1,000 and more of them.

The fixture, tests/mmbert/tokgolden.txt, holds for each string only how many
ids transformers' AutoTokenizer gave it (add_special_tokens=False) and the
first 16 hex digits of the SHA-256 of those ids, so it stays a few tens of KB
however long the strings are. --write remakes it from a checkpoint and also
asserts what the check relies on: the strings joined by <unused99> (an added
token, which the generator never writes) tokenise to each string's ids with
255999 between them, so pinfer is run once over the joined text rather than
once per string. A string that disagrees is printed with pinfer's ids; with
--write's checkpoint given as --hf, transformers' too.

Standard library only, so it runs in `make check`.
"""
import argparse, hashlib, os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "mmbert", "tokgolden.txt")
SEP, SEP_ID = "<unused99>", 255999
SEED = 20261118

LANGS = {
    "bg": ["Днес времето в София е слънчево и топло.", "Моля, изпратете ми документите до петък.",
           "Тя чете книга за историята на България."],
    "hr": ["Danas je u Zagrebu sunčano i toplo.", "Molim vas, pošaljite mi dokumente do petka.",
           "Čitala je knjigu o povijesti Hrvatske."],
    "cs": ["Dnes je v Praze slunečno a teplo.", "Prosím, pošlete mi dokumenty do pátku.",
           "Přečetla knihu o dějinách Československa."],
    "da": ["I dag er det solskin og varmt i København.", "Send venligst dokumenterne inden fredag.",
           "Hun læste en bog om Danmarks historie."],
    "nl": ["Vandaag is het zonnig en warm in Amsterdam.", "Stuur me alstublieft de documenten vóór vrijdag.",
           "Ze las een boek over de geschiedenis van Nederland."],
    "en": ["The weather in London is sunny and warm today.", "Please send me the documents by Friday.",
           "She's reading a book about the history of England, isn't she?"],
    "et": ["Täna on Tallinnas päikeseline ja soe.", "Palun saatke mulle dokumendid reedeks.",
           "Ta luges raamatut Eesti ajaloost."],
    "fi": ["Tänään Helsingissä on aurinkoista ja lämmintä.", "Lähettäkää minulle asiakirjat perjantaihin mennessä.",
           "Hän luki kirjaa Suomen historiasta."],
    "fr": ["Aujourd'hui, il fait beau et chaud à Paris.", "Veuillez m'envoyer les documents avant vendredi.",
           "Elle lisait un livre sur l'histoire de la France."],
    "de": ["Heute ist es in Berlin sonnig und warm.", "Bitte schicken Sie mir die Unterlagen bis Freitag.",
           "Sie las ein Buch über die Geschichte Österreichs und der Schweiz."],
    "el": ["Σήμερα ο καιρός στην Αθήνα είναι ηλιόλουστος και ζεστός.",
           "Παρακαλώ στείλτε μου τα έγγραφα μέχρι την Παρασκευή.", "Διάβαζε ένα βιβλίο για την ιστορία της Ελλάδας."],
    "hu": ["Ma Budapesten napos és meleg idő van.", "Kérem, küldje el a dokumentumokat péntekig.",
           "Egy könyvet olvasott Magyarország történelméről."],
    "it": ["Oggi a Roma c'è il sole e fa caldo.", "Per favore, mandami i documenti entro venerdì.",
           "Leggeva un libro sulla storia d'Italia."],
    "lv": ["Šodien Rīgā ir saulains un silts laiks.", "Lūdzu, nosūtiet man dokumentus līdz piektdienai.",
           "Viņa lasīja grāmatu par Latvijas vēsturi."],
    "lt": ["Šiandien Vilniuje saulėta ir šilta.", "Prašau atsiųsti man dokumentus iki penktadienio.",
           "Ji skaitė knygą apie Lietuvos istoriją."],
    "mt": ["Illum it-temp f'Malta huwa xemxi u sħun.", "Jekk jogħġbok ibgħatli d-dokumenti sal-Ġimgħa.",
           "Hija qrat ktieb dwar l-istorja ta' Malta."],
    "pl": ["Dziś w Warszawie jest słonecznie i ciepło.", "Proszę przesłać mi dokumenty do piątku.",
           "Czytała książkę o historii Polski."],
    "pt": ["Hoje em Lisboa está ensolarado e quente.", "Por favor, envie-me os documentos até sexta-feira.",
           "Ela lia um livro sobre a história de Portugal e do Brasil."],
    "ro": ["Astăzi la București este însorit și cald.", "Vă rog să-mi trimiteți documentele până vineri.",
           "Citea o carte despre istoria României."],
    "sk": ["Dnes je v Bratislave slnečno a teplo.", "Prosím, pošlite mi dokumenty do piatku.",
           "Čítala knihu o dejinách Slovenska."],
    "sl": ["Danes je v Ljubljani sončno in toplo.", "Prosim, pošljite mi dokumente do petka.",
           "Brala je knjigo o zgodovini Slovenije."],
    "es": ["Hoy en Madrid hace sol y calor.", "Por favor, envíeme los documentos antes del viernes.",
           "¿Leía un libro sobre la historia de España?"],
    "sv": ["I dag är det soligt och varmt i Stockholm.", "Skicka gärna dokumenten senast på fredag.",
           "Hon läste en bok om Sveriges historia."],
    "ru": ["Сегодня в Москве солнечно и тепло.", "Пожалуйста, пришлите мне документы до пятницы.",
           "Она читала книгу об истории России."],
    "uk": ["Сьогодні в Києві сонячно й тепло.", "Будь ласка, надішліть мені документи до п'ятниці.",
           "Вона читала книжку про історію України."],
    "zh": ["今天北京天气晴朗，很暖和。", "请在星期五之前把文件发给我。", "她在读一本关于中国历史的书。"],
    "yue": ["今日香港天氣好好，好暖。", "唔該你星期五之前將啲文件寄畀我。", "佢喺度睇緊一本講香港歷史嘅書。"],
    "ar": ["الطقس اليوم في القاهرة مشمس ودافئ.", "من فضلك أرسل لي المستندات قبل يوم الجمعة.",
           "كانت تقرأ كتاباً عن تاريخ مصر."],
    "id": ["Hari ini di Jakarta cerah dan hangat.", "Tolong kirimkan dokumen-dokumen itu sebelum hari Jumat.",
           "Dia sedang membaca buku tentang sejarah Indonesia."],
    "ko": ["오늘 서울은 맑고 따뜻합니다.", "금요일까지 서류를 보내 주세요.", "그녀는 한국 역사에 관한 책을 읽고 있었다."],
    "th": ["วันนี้ที่กรุงเทพฯ อากาศแจ่มใสและอบอุ่น", "กรุณาส่งเอกสารให้ฉันภายในวันศุกร์",
           "เธอกำลังอ่านหนังสือเกี่ยวกับประวัติศาสตร์ไทย"],
    "vi": ["Hôm nay ở Hà Nội trời nắng và ấm áp.", "Vui lòng gửi cho tôi các tài liệu trước thứ Sáu.",
           "Cô ấy đang đọc một cuốn sách về lịch sử Việt Nam."],
    "ja": ["今日の東京は晴れていて暖かいです。", "金曜日までに書類を送ってください。", "彼女は日本の歴史についての本を読んでいた。"],
    "tr": ["Bugün İstanbul'da hava güneşli ve sıcak.", "Lütfen belgeleri cumaya kadar bana gönderin.",
           "Türkiye'nin tarihi hakkında bir kitap okuyordu."],
    "hi": ["आज दिल्ली में मौसम धूप वाला और गर्म है।", "कृपया शुक्रवार तक मुझे दस्तावेज़ भेज दीजिए।",
           "वह भारत के इतिहास के बारे में एक किताब पढ़ रही थी।"],
    "ms": ["Hari ini di Kuala Lumpur cuaca cerah dan panas.", "Sila hantar dokumen itu kepada saya sebelum hari Jumaat.",
           "Dia sedang membaca buku tentang sejarah Malaysia."],
    "fil": ["Maaraw at mainit ngayon sa Maynila.", "Pakipadala sa akin ang mga dokumento bago mag-Biyernes.",
            "Nagbabasa siya ng aklat tungkol sa kasaysayan ng Pilipinas."],
    "fa": ["امروز هوای تهران آفتابی و گرم است.", "لطفاً مدارک را تا جمعه برای من بفرستید.",
           "او کتابی دربارهٔ تاریخ ایران می\u200cخواند."],
    "mk": ["Денес во Скопје е сончево и топло.", "Ве молам, испратете ми ги документите до петок.",
           "Таа читаше книга за историјата на Македонија."],
}

SEPARATORS = [" ", "  ", "   ", "\n", "\n\n", "\t", " \n ", ", ", " - ", "\r\n", "\u00a0", "\u3000"]
EXTRAS = ["12", "2026", "3.14159", "1,234,567", "😀", "👨\u200d👩\u200d👧", "🇯🇵", "✓", "\u2581", "\u2581\u2581",
          "\U0001d11e", "\u200b", "é", "<b>", "</td>", "<start_of_turn>", "\t\t", "[@BOS@]"]

EDGES = ["", " ", "  ", "   ", "\n", "\n\n\n", "\t", " \t \n ", "a", " a", "a ", "  a  ", "a  b", "a   b",
         "a\nb", "a \n b", "a\n b", "a \nb", "\n a", "12345", "0", " 0 1 ", "😀", " 😀", "😀😀 😀",
         "\u2581x", "x\u2581y", "x \u2581y", "\u2581\u2581x", "\u2581\u2581\u2581", "<mask>", " <mask>", "  <mask>  x",
         "a<mask>b", "a <mask> b", "\n<mask>", "<mask><mask>", " <mask> <mask> ", "<unused0>",
         " <unused0>", "<unused0> ", "<unused0>x", "x<unused0>", "<unused0> x", "x <unused0>",
         "<unused0><unused1>", "<unused0> <unused1>", "[S1] hello", "<unused1>Hello <unused2> world",
         "<unused7>\n<unused8>", "<bos>", "<eos>", "<pad>x", "a\tb", "\t\tx", "\t x", "x\t", "x\t\t",
         "\r", "\r\n\r\n", "\x7f", "\u00ad", "\ufeffBOM", "\U0010fffd", "\ue000 private",
         "ẞß", "İı", "Ǆǅǆ", "ﬁ ligature", "Ａ全角", "ｶﾀｶﾅ", "x" * 300, "ab" * 200, " " * 40,
         "\n" * 40, "<unused98>" * 3, "<toxicity=0>", "[toxicity=0] fine", "C++ <code>x</code>",
         "https://example.com/a?b=c&d=e#f", '{"key": "value"}']


def strings():
    rnd = random.Random(SEED)
    out = list(EDGES)
    names = list(LANGS)
    for lang in names:
        sents = LANGS[lang]
        out += sents
        for _ in range(24):
            kind = rnd.randrange(8)
            s = rnd.choice(sents)
            if kind == 0:                         # a slice cut at any character
                i = rnd.randrange(len(s)); j = rnd.randrange(i, len(s) + 1)
                s = s[i:j]
            elif kind == 1:                       # two joined, maybe across languages
                t = rnd.choice(sents if rnd.random() < 0.6 else LANGS[rnd.choice(names)])
                s = s + rnd.choice(SEPARATORS) + t
            elif kind == 2:                       # a speaker marker, spaced or not
                n = rnd.randrange(99)
                mark = "<unused%d>" % n
                pad = rnd.choice(["", " ", "  ", "\n"])
                s = mark + pad + s if rnd.random() < 0.5 else s + pad + mark + pad + rnd.choice(sents)
            elif kind == 3:                       # whitespace at either end
                s = rnd.choice(["", " ", "  ", "\n", "\t", " \n"]) + s + rnd.choice(["", " ", "   ", "\n"])
            elif kind == 4:                       # an extra spliced in at a character
                i = rnd.randrange(len(s) + 1)
                e = rnd.choice(EXTRAS)
                s = s[:i] + rnd.choice(["", " "]) + e + rnd.choice(["", " "]) + s[i:]
            elif kind == 5:                       # a word masked
                words = s.split(" ")
                k = rnd.randrange(len(words))
                words[k] = "<mask>"
                s = " ".join(words)
            elif kind == 6:                       # spaces doubled or newlines for spaces
                s = s.replace(" ", rnd.choice(["  ", "\n", " \t", "\u00a0"]))
            else:                                 # case changed (a no-op outside the cased scripts)
                s = s.upper() if rnd.random() < 0.5 else s.lower()
            out.append(s)
    assert not any(SEP in s for s in out)
    return out


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def pinfer_joined(exe, model, texts):
    """pinfer's ids for every text, from one tokenize over the joined input,
    cut at the separator token."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "joined.txt")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(SEP.join(texts))
        r = subprocess.run([exe, "tokenize", model, "--raw", "--file", path],
                           capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("pinfer tokenize failed: %s" % r.stderr.strip()[-300:])
    ids = [int(x) for x in r.stdout.split()]
    out, cur = [], []
    for i in ids:
        if i == SEP_ID:
            out.append(cur); cur = []
        else:
            cur.append(i)
    out.append(cur)
    if len(out) != len(texts):
        raise SystemExit("pinfer gave %d runs for %d texts" % (len(out), len(texts)))
    return out


def hf_ids(ckpt, texts):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ckpt)
    return tok, [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--pinfer", default=os.path.join(HERE, "..", "pinfer"))
    ap.add_argument("--write", metavar="CKPT", help="remake the fixture from this checkpoint")
    ap.add_argument("--hf", metavar="CKPT", help="on a disagreement, show transformers' ids too")
    args = ap.parse_args()
    texts = strings()

    if args.write:
        tok, ref = hf_ids(args.write, texts)
        joined = tok(SEP.join(texts), add_special_tokens=False)["input_ids"]
        flat = [i for k, r in enumerate(ref) for i in ([SEP_ID] if k else []) + r]
        if joined != flat:
            raise SystemExit("the joined strings do not tokenise to the strings' ids: "
                             "the check's premise fails on this tokenizer")
        with open(FIXTURE, "w") as f:
            f.write("# tests/mmberttok.py: per string, its id count and sha256[:16] of the ids "
                    "(AutoTokenizer, add_special_tokens=False). seed %d\n" % SEED)
            for r in ref:
                f.write("%d %s\n" % (len(r), digest(r)))
        print("wrote %s: %d strings, %d ids" % (FIXTURE, len(ref), sum(map(len, ref))))

    want = [l.split() for l in open(FIXTURE) if not l.startswith("#")]
    if len(want) != len(texts):
        raise SystemExit("%s holds %d strings and the generator makes %d: remake it with --write"
                         % (FIXTURE, len(want), len(texts)))
    got = pinfer_joined(args.pinfer, args.model, texts)
    ref = hf_ids(args.hf, texts)[1] if args.hf else None
    bad = 0
    for k, (t, g, (n, h)) in enumerate(zip(texts, got, want)):
        if len(g) == int(n) and digest(g) == h:
            continue
        bad += 1
        if bad <= 20:
            print("string %d %r\n  pinfer %s" % (k, t[:60], g[:24]))
            if ref:
                print("  hf     %s" % ref[k][:24])
    print("%d strings, %d ids: %d disagree" % (len(texts), sum(map(len, got)), bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
