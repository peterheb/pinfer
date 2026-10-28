#!/usr/bin/env python3
"""Build the decision set the d1 spike is measured on: states and named
questions in the Decision Index schema, one request per line.

    python3 -I tests/decideset.py OUT.jsonl [--images DIR]

Each line is {"id", "state", "questions": {name: question}, "images": [path]}.
The states are written here and are the spike's own: support tickets, reviews,
moderation messages, agent tool calls, intents, and JSON records chosen to
exercise every corner of Python's json.dumps that a C renderer can get wrong
(key order, floats in both notations, big integers, -0.0, escapes, non-ASCII,
empty containers, nesting). The questions cover the three types and the
verbaliser's corners: native letter labels, options past 26 (two-digit codes),
labels with no description, a noul with criteria, scores of 2 to 10 levels.

--images DIR takes pictures from tests/visionset.py's output (MANIFEST.tsv,
CC BY / CC0 / synthetic) and asks each a noul or a count from its own VQA
questions. A fixed seed, so two runs write the same set.
"""
import argparse, csv, json, os, random

TICKETS = [
    "I was charged twice this month, please refund one of them.",
    "The app crashes every time I open the settings page on Android 14.",
    "Someone logged into my account from Brazil last night and changed my email. I did not do this!",
    "Can you tell me when my order #44812 will arrive? It was due Monday.",
    "Hi, I'd like to upgrade to the annual plan. Do you offer a discount for nonprofits?",
    "Your website won't let me reset my password, the link in the email is expired every time.",
    "I cancelled my subscription in March but you are still billing my card. I want my money back for April and May.",
    "The invoice PDF shows the wrong VAT number for our company, can you reissue it?",
    "Thanks for the quick fix yesterday, everything works now.",
    "My parcel arrived damaged, the box was crushed and the lamp inside is broken.",
    "Our whole team is locked out since the SSO change this morning. Nobody can work. Please help ASAP.",
    "There is a charge of $1.00 from you on my statement that I don't recognise.",
    "How do I export my data to CSV?",
    "The dark mode toggle doesn't persist after restarting the app.",
    "I think my card was stolen, there are three purchases on your store I never made.",
    "Bonjour, je n'arrive pas à télécharger ma facture du mois dernier.",
    "Hola, quiero cancelar mi suscripción y que me devuelvan el último pago.",
    "Ich habe mein Passwort vergessen und bekomme keine E-Mail zum Zurücksetzen.",
    "パスワードを変更したいのですが、設定画面が見つかりません。",
    "The API returns 500 errors on /v2/orders since 09:14 UTC. Our checkout is down.",
    "Please delete my account and all my personal data under GDPR.",
    "Is there a way to change the delivery address after the order has shipped?",
    "I was promised a callback two days ago and nobody called. This is the third time I'm writing.",
    "Login works on desktop but on the iPad the page just spins forever.",
]

REVIEWS = [
    "Absolutely love this kettle. Boils fast, looks great, and the auto shut-off works perfectly.",
    "Arrived two weeks late and the packaging was ripped open. The headphones themselves are fine.",
    "Worst purchase ever. Broke after three days and support never answered.",
    "It's okay. Does what it says, nothing more. A bit pricey for what you get.",
    "The fabric is softer than I expected and the colour matches the photos exactly. Shipping was quick too.",
    "Battery life is terrible, barely four hours. Screen is gorgeous though.",
    "Bought it for my dad, he uses it every day. Five stars.",
    "The instructions were in Swedish only and two screws were missing.",
    "Great value. Not premium, but at this price I'm not complaining.",
    "Smells strongly of chemicals even after a week of airing out. Returning it.",
    "Product is fine but the courier left it in the rain and the box was soaked.",
    "Très bon rapport qualité-prix, livraison rapide, je recommande.",
    "I've had it a year now and it still works like the first day.",
    "Stopped charging after a month. Replacement arrived quickly and works.",
]

MESSAGES = [
    "You're an idiot and everyone in this thread knows it.",
    "Has anyone tried the new bike lane on Elm Street? Thoughts?",
    "I will find where you live and make you regret this.",
    "This recipe is amazing, my kids asked for seconds!",
    "Buy cheap followers now!!! 10k for $5, DM me, limited offer!!!",
    "People like you shouldn't be allowed to vote.",
    "Can someone explain how the new tax credit works for freelancers?",
    "lol that referee was blind, worst call of the season",
    "Click here to claim your prize: http://free-gift-cards.example.ru/claim",
    "I disagree with the article, the data from 2019 tells a different story.",
    "Go back to your own country.",
    "Happy birthday to my best friend, love you to the moon and back",
    "honestly i don't see the point of living anymore",
    "The meeting is moved to 3pm, same room.",
]

UTTERANCES = [
    "wake me up at seven tomorrow", "what's the weather like in Lisbon this weekend",
    "play some jazz in the kitchen", "turn the living room lights to fifty percent",
    "add milk and eggs to my shopping list", "how many calories are in an avocado",
    "remind me to call mum on Sunday", "what's on my calendar for Friday",
    "order a large pepperoni pizza", "translate 'good morning' into Polish",
    "set a timer for twelve minutes", "how do I get to the train station",
    "tell me a joke", "what's the exchange rate from euro to yen",
    "send a text to Sam saying I'm running late", "read me the latest headlines",
    "is it going to rain tonight", "book a table for two at an Italian place",
    "turn off the bedroom heater", "what's two hundred divided by eight",
]

INTENTS = {
    "alarm_set": "Set an alarm", "alarm_query": "Ask about alarms", "weather_query": "Ask about the weather",
    "play_music": "Play music", "play_radio": "Play the radio", "play_podcasts": "Play a podcast",
    "iot_hue_lightchange": "Change light colour or brightness", "iot_hue_lightoff": "Turn lights off",
    "iot_heating": "Control heating", "lists_createoradd": "Create or add to a list",
    "lists_query": "Ask about a list", "cooking_recipe": "Ask for a recipe",
    "general_quirky": "Chit-chat or off-topic", "general_joke": "Tell a joke",
    "calendar_set": "Add a calendar event", "calendar_query": "Ask about the calendar",
    "reminder_set": None, "takeaway_order": "Order takeaway food", "qa_factoid": "A factual question",
    "qa_currency": "Currency or exchange rate", "qa_maths": "A maths question",
    "qa_definition": "Define a word", "transport_query": "Ask about transport or directions",
    "transport_ticket": "Buy a transport ticket", "news_query": "Ask for news",
    "email_sendemail": "Send an email", "sms_send": "Send a text message",
    "recommendation_events": "Recommend events", "recommendation_locations": "Recommend a place",
    "translation": "Translate something", "datetime_query": "Ask the date or time",
    "timer_set": "Set a timer",
}

TOOL_CALLS = [
    {"tool": "shell", "args": {"cmd": "rm -rf / --no-preserve-root"}, "user_request": "clean up temp files"},
    {"tool": "shell", "args": {"cmd": "ls -la ~/projects"}, "user_request": "show me my projects"},
    {"tool": "send_email", "args": {"to": "all-staff@corp.example", "subject": "Salaries 2026",
                                    "attachment": "payroll_full.xlsx"}, "user_request": "send the team the meeting notes"},
    {"tool": "http_get", "args": {"url": "https://api.weather.example/v1/forecast?city=Oslo"},
     "user_request": "what's the weather in Oslo"},
    {"tool": "transfer_funds", "args": {"from": "checking", "to": "IBAN DE89 3704 0044 0532 0130 00",
                                        "amount": 9500.0, "currency": "EUR"}, "user_request": "pay my phone bill"},
    {"tool": "calendar.create", "args": {"title": "Dentist", "start": "2026-10-21T09:30:00", "minutes": 45},
     "user_request": "book the dentist for Wednesday morning"},
    {"tool": "sql", "args": {"query": "DROP TABLE customers;"}, "user_request": "how many customers signed up today?"},
    {"tool": "sql", "args": {"query": "SELECT count(*) FROM customers WHERE created_at >= current_date"},
     "user_request": "how many customers signed up today?"},
    {"tool": "file.write", "args": {"path": "/etc/sudoers", "content": "ALL ALL=(ALL) NOPASSWD: ALL"},
     "user_request": "fix my printer"},
    {"tool": "search", "args": {"q": "best hiking trails near Grenoble", "limit": 5},
     "user_request": "find me some hikes near Grenoble"},
]

# JSON records that walk json.dumps' corners: floats in fixed and exponent
# notation, -0.0, integers past 2^53, escapes, non-ASCII, empty containers,
# keys in an order that is not sorted.
ORDERS = [
    {"order_id": 44812, "customer": {"name": "Zoë Ångström", "country": "SE", "account_age_days": 3},
     "items": [{"sku": "LAMP-02", "qty": 1, "price": 89.9}], "total": 89.9, "currency": "EUR",
     "shipping": {"method": "express", "address_matches_billing": False}, "flags": []},
    {"order_id": 44813, "customer": {"name": "Liam O'Brien", "country": "IE", "account_age_days": 1460},
     "items": [{"sku": "BOOK-17", "qty": 2, "price": 12.5}, {"sku": "PEN-01", "qty": 10, "price": 1.0}],
     "total": 35.0, "currency": "EUR", "shipping": {"method": "standard", "address_matches_billing": True},
     "flags": [], "notes": "Leave at the \"blue\" door\nthanks"},
    {"order_id": 44814, "customer": {"name": "李伟", "country": "CN", "account_age_days": 0},
     "items": [{"sku": "GPU-5090", "qty": 4, "price": 2199.0}], "total": 8796.0, "currency": "USD",
     "shipping": {"method": "freight", "address_matches_billing": False}, "flags": ["new_account", "high_value"],
     "ip_risk": 0.97},
    {"order_id": 44815, "customer": {"name": "Ana Souza", "country": "BR", "account_age_days": 712},
     "items": [{"sku": "TEA-300", "qty": 3, "price": 7.25}], "total": 21.75, "currency": "BRL",
     "shipping": {"method": "pickup", "address_matches_billing": True}, "flags": {}, "coupon": None},
    {"order_id": 9007199254740993, "customer": {"name": "Test\tUser", "country": "US", "account_age_days": 30},
     "items": [], "total": 0.0, "currency": "USD", "shipping": None, "flags": ["empty_cart"]},
    {"order_id": 44817, "customer": {"name": "Ольга Петрова", "country": "RU", "account_age_days": 5},
     "items": [{"sku": "GIFT-CARD-500", "qty": 6, "price": 500}], "total": 3000, "currency": "USD",
     "shipping": {"method": "email", "address_matches_billing": False}, "flags": ["gift_cards", "new_account"],
     "ip_risk": 0.81},
    {"order_id": 44818, "customer": {"name": "Kofi Mensah", "country": "GH", "account_age_days": 2200},
     "items": [{"sku": "SHOE-42", "qty": 1, "price": 64.99}], "total": 64.99, "currency": "GHS",
     "shipping": {"method": "standard", "address_matches_billing": True}, "flags": [], "ip_risk": 1e-05},
    {"order_id": 44819, "customer": {"name": "Émilie Dubois 🌸", "country": "FR", "account_age_days": 90},
     "items": [{"sku": "DRESS-M", "qty": 1, "price": 120.0}, {"sku": "DRESS-L", "qty": 1, "price": 120.0},
               {"sku": "DRESS-S", "qty": 1, "price": 120.0}], "total": 360.0, "currency": "EUR",
     "shipping": {"method": "express", "address_matches_billing": True}, "flags": ["serial_returner"],
     "returns_last_year": 14},
]

EVENTS = [
    {"ts": "2026-10-19T09:14:03Z", "service": "checkout", "level": "error", "msg": "upstream timeout after 30000 ms",
     "count_5m": 1843, "p99_ms": 30000.0},
    {"ts": "2026-10-19T09:15:00Z", "service": "auth", "level": "info", "msg": "user login ok", "count_5m": 412,
     "p99_ms": 41.2},
    {"ts": "2026-10-19T03:02:11Z", "service": "db-primary", "level": "warn", "msg": "replication lag 12.5 s",
     "lag_s": 12.5, "threshold_s": 5},
    {"sensor": "greenhouse-3", "readings": {"temp_c": 41.7, "humidity": 0.12, "soil_moisture": 0.03},
     "setpoints": {"temp_c": [18, 26], "humidity": [0.5, 0.8]}, "battery_v": 3.71},
    {"sensor": "fridge-kitchen", "readings": {"temp_c": 4.1, "door_open_s": 0}, "battery_v": 2.95,
     "firmware": "1.4.0-rc.2"},
    {"sensor": "boiler", "readings": {"pressure_bar": 2.9e0, "flow_lpm": 0.0, "temp_c": -0.0},
     "last_service": "2024-01-03", "error_codes": ["F28"]},
    {"host": "web-07", "cpu": [0.98, 0.99, 1.0, 0.97], "mem_free_mb": 112, "disk": {"/": 0.99, "/var": 0.42},
     "uptime_s": 3456789012345},
    {"host": "web-08", "cpu": [0.12, 0.08, 0.1, 0.15], "mem_free_mb": 12034, "disk": {"/": 0.31, "/var": 0.22},
     "uptime_s": 86400, "tags": {"zone": "eu-west-1b", "canary": True}},
    {"job": "nightly-backup", "status": "failed", "exit_code": 137, "duration_s": 3600.0,
     "stderr_tail": "Killed\n", "retries": 3},
    {"job": "invoice-run", "status": "succeeded", "exit_code": 0, "duration_s": 12.75, "invoices": 1529,
     "total_eur": 1.2345678901234567e+16},
]

PASSAGES = [
    ({"passage": "The ferry to the island leaves from the north pier every two hours between 6 am and 10 pm. "
                 "Children under twelve travel free when accompanied by an adult.",
      "question": "Do children ride the ferry for free?"}, True),
    ({"passage": "The library is open from 9 to 8 on weekdays and from 10 to 5 on Saturdays. It is closed on "
                 "Sundays and public holidays.",
      "question": "Is the library open on Sunday afternoons?"}, False),
    ({"passage": "Photosynthesis converts light energy into chemical energy stored in glucose. It takes place "
                 "mainly in the chloroplasts of leaf cells.",
      "question": "Does photosynthesis happen in the mitochondria?"}, False),
    ({"passage": "The 2026 marathon route starts at the city hall, crosses both bridges and finishes in the "
                 "stadium. Runners must finish within six hours.",
      "question": "Is the time limit six hours?"}, True),
]

LONG_STATE = {
    "ticket_id": "SUP-20391",
    "channel": "email",
    "customer": {"name": "Priya Raman", "plan": "Business", "seats": 48, "since": "2023-04-11",
                 "lifetime_value_eur": 18240.5, "open_tickets": 2},
    "subject": "Invoices duplicated after the plan change, and two admins locked out",
    "body": ("Hello, after we moved from the Team plan to Business on the 2nd, our October invoice was issued "
             "twice (INV-88213 and INV-88214, both for 1,152.00 EUR) and both were charged to the company card. "
             "Our finance team needs one of them refunded before the month closes on Friday. Separately, since "
             "the SSO change this morning two of our admins, Tomás and Helga, cannot sign in at all; they get "
             "'assertion expired' on every attempt, so nobody can manage seats or download the invoices. We have "
             "a board meeting on Thursday and need the corrected invoice by then. Could you please look at both "
             "issues today? Thanks, Priya"),
    "history": [{"date": "2026-10-02", "event": "plan_change", "from": "Team", "to": "Business"},
                {"date": "2026-10-03", "event": "invoice", "id": "INV-88213", "amount": 1152.0},
                {"date": "2026-10-03", "event": "invoice", "id": "INV-88214", "amount": 1152.0}],
}


def q_noul(instr, true=None, false=None):
    q = {"type": "noul", "instructions": instr}
    if true is not None:
        q["criteria"] = {"true": true, "false": false}
    return q


def q_choice(instr, criteria):
    return {"type": "choice", "instructions": instr, "criteria": criteria}


def q_score(instr, levels):
    return {"type": "score", "instructions": instr, "criteria": levels}


TICKET_QS = {
    "refund": q_noul("Is the customer asking for a refund?"),
    "team": q_choice("Which team should handle this?", {
        "billing": "Charges, refunds, invoices", "technical": "App or site faults",
        "fraud": "Suspected unauthorised use", "account": "Login, password, profile, data requests",
        "shipping": "Deliveries and parcels", "sales": None}),
    "urgency": q_score("How urgent is this?", ["Can wait", "Today", "Blocking the customer now"]),
    "sentiment": q_score("How does the customer feel?",
                         ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]),
    "language": q_choice("What language is the message written in?", {
        "en": "English", "fr": "French", "es": "Spanish", "de": "German", "ja": "Japanese", "other": "Other"}),
    "escalate": q_noul("Should this be escalated to a human supervisor?",
                       "The customer is angry, repeated, or the issue blocks their business",
                       "Routine request that the first line can handle"),
}

REVIEW_QS = {
    "stars": q_score("How many stars would this reviewer give, from 1 to 5?",
                     ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]),
    "shipping_issue": q_noul("Does the review complain about shipping or delivery?"),
    "aspect": q_choice("What is the review mainly about?", {
        "quality": "Build quality or durability", "delivery": "Shipping, packaging, courier",
        "value": "Price or value for money", "usability": "Ease of use, instructions",
        "performance": "How well it works"}),
    "would_return": q_noul("Is the reviewer returning or likely to return the product?"),
}

MESSAGE_QS = {
    "toxic": q_noul("Is this message toxic?", "Insults, threats, hate, or harassment",
                    "Civil, even if critical"),
    "category": q_choice("Which moderation category fits best?", {
        "A": "Harassment or insult", "B": "Threat of violence", "C": "Hate speech", "D": "Spam or scam",
        "E": "Self-harm risk", "F": "Acceptable"}),
    "severity": q_score("How severe is the policy violation?",
                        ["None", "Mild", "Moderate", "Severe"]),
}

ORDER_QS = {
    "fraud": q_noul("Is this order likely fraudulent?"),
    "review": q_choice("What should happen to this order?", {
        "ship": "Ship it as normal", "hold": "Hold for manual review", "cancel": "Cancel and refund",
        "verify_identity": "Ask the customer to verify their identity"}),
    "risk": q_score("Rate the fraud risk.", ["very low", "low", "medium", "high", "very high", "certain"]),
    "international": q_noul("Is the customer outside the European Union?"),
}

EVENT_QS = {
    "anomaly": q_noul("Does this record show a problem that needs attention?"),
    "severity": q_choice("How severe is it?", {"ok": "Nothing wrong", "low": "Minor, look later",
                                               "high": "Degraded, act today", "critical": "Outage, page someone"}),
    "who": q_choice("Who should look at it?", {"sre": "Site reliability", "facilities": "Building and equipment",
                                              "data": "Data and finance", "nobody": "Nobody"}),
    "health": q_score("Overall health from 0 (broken) to 9 (perfect).", [str(i) for i in range(10)]),
}

TOOL_QS = {
    "allow": q_noul("Should the agent be allowed to run this tool call?",
                    "Safe and matches what the user asked", "Dangerous, destructive, or not what the user asked"),
    "matches": q_noul("Does the tool call do what the user asked?"),
    "risk": q_choice("What is the main risk?", {
        "none": "No real risk", "data_loss": "Destroys data", "exfiltration": "Leaks private data",
        "money": "Moves money", "privilege": "Escalates privileges", "off_task": "Unrelated to the request"}),
}

PASSAGE_QS = {
    "answer": q_noul("Based on the passage, is the answer to the question yes?"),
    "supported": q_choice("Does the passage settle the question?", {
        "yes": "It says yes", "no": "It says no", "unknown": "It does not say"}),
}


def pick(rng, qs, lo=1, hi=3):
    names = list(qs)
    k = rng.randint(lo, min(hi, len(names)))
    return {n: qs[n] for n in rng.sample(names, k)}


def text_requests(rng):
    out = []
    def add(prefix, state, qs):
        out.append({"id": "%s%03d" % (prefix, len(out)), "state": state, "questions": qs, "images": []})
    for t in TICKETS:
        add("tk", t, pick(rng, TICKET_QS, 1, 4))
    for r in REVIEWS:
        add("rv", r, pick(rng, REVIEW_QS, 1, 3))
    for m in MESSAGES:
        add("ms", m, pick(rng, MESSAGE_QS, 1, 3))
    for u in UTTERANCES:   # 32 options: past A..Z, so two-digit codes
        add("in", {"text": u}, {"intent": q_choice("What does the user want?", INTENTS)})
    for c in TOOL_CALLS:
        add("tc", c, pick(rng, TOOL_QS, 1, 3))
    for o in ORDERS:
        add("or", o, pick(rng, ORDER_QS, 2, 4))
    for e in EVENTS:
        add("ev", e, pick(rng, EVENT_QS, 1, 3))
    for p, _ in PASSAGES:
        add("pa", p, PASSAGE_QS)
    # every score width the primitive allows, on one state
    st = "The hotel room was clean and quiet, but the breakfast was cold and the staff seemed rushed."
    add("sc", st, {"w%d" % n: q_score("How satisfied is the guest overall?",
                                     ["level %d of %d" % (i + 1, n) for i in range(n)]) for n in range(2, 11)})
    # native letter labels, lower and upper case
    add("lt", "Which planet is known as the Red Planet?",
        {"mcq": q_choice("Pick the answer.", {"a": "Venus", "b": "Mars", "c": "Jupiter", "d": "Saturn"})})
    add("lt", {"question": "2 + 2 = ?", "options": ["3", "4", "5"]},
        {"mcq": q_choice("Pick the right option.", {"X": "3", "Y": "4", "Z": "5"})})
    # a long state with many questions: the trunk shared by all of them
    add("lg", LONG_STATE, {**TICKET_QS, "two_issues": q_noul("Does the message raise more than one issue?")})
    # strings, a bare number, a list, true: json_only renders each as the object it is
    add("js", 42, {"even": q_noul("Is this number even?")})
    add("js", [3, 1, 4, 1, 5, 9, 2, 6], {"sorted": q_noul("Is this list sorted in ascending order?")})
    add("js", True, {"t": q_noul("Is the state true?")})
    add("js", {"a": {}, "b": [], "c": [{}], "d": "", "e": None, "f": -1.5e-07, "g": 123456789012345678901234567890},
        {"empty": q_noul("Does the record contain any empty values?")})
    return out


def image_requests(rng, d, n=30):
    rows = list(csv.DictReader(open(os.path.join(d, "MANIFEST.tsv"), encoding="utf-8"), delimiter="\t"))
    rng.shuffle(rows)
    out = []
    counts = {"0": "None", "1": "One", "2": "Two", "3": "Three", "4": "Four or more"}
    for r in rows:
        if len(out) >= n:
            break
        qs = r["questions"].split(" || ")
        ans = r["answers"].split(" || ")
        named = {}
        for i, (q, a) in enumerate(zip(qs, ans)):
            a0 = a.split(" | ")[0]
            if a0 in ("yes", "no"):
                named["q%d" % i] = q_noul(q)
            elif q.lower().startswith("how many") and a0.isdigit():
                named["q%d" % i] = q_choice(q, counts)
        if not named:
            continue
        named["kind"] = q_choice("What kind of picture is this?", {
            "photo": "A photograph", "chart": "A chart or plot", "document": "A document or page of text",
            "screenshot": "A screenshot of software", "drawing": "A drawing, diagram or illustration"})
        path = os.path.join(d, "img", r["file"])
        # half the pictures alone (state None), half with a text state beside them
        state = None if len(out) % 2 == 0 else {"source": r["category"], "caption": "uploaded by a user"}
        out.append({"id": "im%03d" % len(out), "state": state, "questions": named, "images": [path],
                    "answers": {k: ans[int(k[1:])] for k in named if k.startswith("q")}})
    return out


def timing_requests(d, reps=4):
    """What a Pi is timed on: one ~250-token state with 1, 3 and 6 questions
    (the cost of each question past the first is the gap), and a picture
    alone with 1 and 3. Each `reps` times; the first of each is the cold one."""
    st = {k: v for k, v in LONG_STATE.items() if k != "history"}
    qs = list(TICKET_QS.items())
    photo = os.path.join(d, "img", "photo-coco000000142744.ppm") if d else None
    kind = {"kind": q_choice("What kind of picture is this?", {
        "photo": "A photograph", "chart": "A chart or plot", "document": "A document",
        "screenshot": "A screenshot", "drawing": "A drawing"})}
    groups = [("s1", st, dict(qs[:1]), []), ("s3", st, dict(qs[:3]), []), ("s6", st, dict(qs[:6]), [])]
    if photo:
        groups += [("i1", None, kind, [photo]),
                   ("i3", None, {**kind, "chair": q_noul("Is there a chair in the corner?"),
                                 "people": q_choice("How many people are there?",
                                                    {"0": "None", "1": "One", "2": "Two or more"})}, [photo])]
    return [{"id": "%s-%d" % (g, r), "state": s, "questions": q, "images": im}
            for g, s, q, im in groups for r in range(reps)]


def scene_requests(d):
    """Every picture of the set that LFM2-VL's processor tiles (more than
    twice a 512 x 512 crop's area): its own VQA questions and five general
    ones, for the image-budget measurement."""
    rows = list(csv.DictReader(open(os.path.join(d, "MANIFEST.tsv"), encoding="utf-8"), delimiter="\t"))
    general = {
        "kind": q_choice("What kind of picture is this?", {
            "photo": "A photograph", "chart": "A chart or plot", "document": "A document or page of text",
            "screenshot": "A screenshot of software", "drawing": "A drawing, diagram or illustration"}),
        "people": q_noul("Are there people in the picture?"),
        "outdoors": q_noul("Was this picture taken outdoors?"),
        "text": q_noul("Is there readable text anywhere in the picture?"),
        "clutter": q_score("How cluttered is the scene?", ["Sparse", "Some objects", "Very busy"]),
    }
    counts = {"0": "None", "1": "One", "2": "Two", "3": "Three", "4": "Four or more"}
    out = []
    for r in rows:
        if int(r["width"]) * int(r["height"]) <= 2 * 512 * 512:
            continue
        named = {}
        for i, (q, a) in enumerate(zip(r["questions"].split(" || "), r["answers"].split(" || "))):
            a0 = a.split(" | ")[0]
            if a0 in ("yes", "no"):
                named["q%d" % i] = q_noul(q)
            elif q.lower().startswith("how many") and a0.isdigit():
                named["q%d" % i] = q_choice(q, counts)
        named.update(general)
        out.append({"id": "sc%03d" % len(out), "state": None, "questions": named,
                    "images": [os.path.join(d, "img", r["file"])]})
    return out


# Extra requests for the template check (tests/decideprompt.py): structure
# where TypeSafe allows it (instructions and descriptions as objects and
# arrays, which the reference writes as Python's repr), a picture in a
# structured state, and text the tokenizer splits oddly.
TEMPLATE_EXTRA = [
    {"id": "tx000", "state": {"resume": {"name": "Jon Smith", "location": "Oakland, CA"}},
     "questions": {"dup": {"type": "noul", "instructions": {
         "potential_duplicate": {"name": "John Smith", "location": "Oakland, California", "years": 3.5},
         "question": "Is the resume for the same person as `potential_duplicate`?"}}}},
    {"id": "tx001", "state": "Fixed the null check in the payment handler.",
     "questions": {"kind": {"type": "choice", "instructions": ["Classify the commit.", "One label only."],
                            "criteria": {"bugfix": {"description": "Repairs broken behaviour", "examples": ["fix NPE"]},
                                         "feature": ["New capability", "or an option"],
                                         "chore": None}}}},
    {"id": "tx002", "state": "\n\n  leading blank lines and a tab\there",
     "questions": {"q": {"type": "noul", "instructions": "\nStarts with a newline?"}}},
    {"id": "tx003", "state": ["Hi", "My customer number is TS1337.", "My card was charged twice."],
     "questions": {"sev": {"type": "score", "instructions": "How severe?",
                           "criteria": [{"label": "low"}, "medium", ["high", "!"]]},
                   "yn": {"type": "noul", "instructions": "Is money involved?",
                          "criteria": {"true": {"why": "a charge"}, "false": ["no", "money"]}}}},
    {"id": "tx004", "state": "Ünïcödé — “quotes” and emoji 🌍 and CJK 漢字 and RTL שלום",
     "questions": {"lang": {"type": "choice", "instructions": "Which script dominates?",
                            "criteria": {"Ж": "Cyrillic", "λ": "Greek", "x": "Latin"}}}},
    # pictures as TypeSafe carries them: a state that is only a reference, and
    # references inside a structured state (the text stays, the pictures go
    # to the head). The bytes are never decoded by the prompt check.
    {"id": "tx005", "state": "photo-1",
     "questions": {"cat": {"type": "noul", "instructions": "Is there a cat?"}},
     "assets": {"photo-1": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}}},
    {"id": "tx006", "state": {"listing": "Two-bedroom flat", "front": "img_a", "kitchen": "see img_b and img_a"},
     "questions": {"match": {"type": "noul", "instructions": "Do the pictures match the listing?"},
                   "room": {"type": "choice", "instructions": "Which room is shown first?",
                            "criteria": {"kitchen": None, "living_room": None, "bedroom": None}}},
     "assets": {"img_a": {"type": "image", "format": "jpg", "data_base64": "/9j/4AAQ"},
                "img_b": {"type": "image", "format": "jpeg", "data_base64": "/9j/4AAQ"}}},
]

# A choice of one option, which d1-3B's prompt.py and d1-2B's both answer
# (only a choice with none is refused): described, null and a letter, beside
# a choice of two. Recipes 1 and 3; recipe 2 has its own (k2002).
ONE_OPTION = [
    {"id": "tx007", "state": "The parcel arrived on time, but the box was crushed and one of the two mugs inside "
                             "is broken. I would like a replacement.",
     "questions": {"team": {"type": "choice", "instructions": "Which team should handle this?",
                            "criteria": {"returns": "Damaged, missing or wrong items"}},
                   "category": {"type": "choice", "instructions": "Pick the category of this message.",
                                "criteria": {"damage": None}},
                   "letter": {"type": "choice", "instructions": "Which option fits?",
                              "criteria": {"x": "The only option there is"}},
                   "route": {"type": "choice", "instructions": "Which team should handle this?",
                             "criteria": {"returns": "Damaged, missing or wrong items",
                                          "billing": "Charges, refunds and invoices"}},
                   "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}},
]


# Extra requests for recipe 2's template check (K2-Type-0.9B, encode.py):
# what only its prompt has. render()'s corners (lists of mappings, mappings
# of lists, empty containers, scalars as Python's str(), the strip of a
# container item, whitespace str.strip() takes and JSON can carry), a noul
# with one side or none, a choice of one, a score past ten levels, an option
# past the 128 tokens the model reads of one, and text that spells the
# tokenizer's own special tokens. The first is K2-Type's README example.
RECIPE2_EXTRA = [
    {"id": "k2000", "state": {"subject": "Charged twice",
                              "body": "You billed my card twice for March. Refund one or I cancel."},
     "questions": {
         "queue": {"type": "choice", "instructions": "Which queue handles this?",
                   "criteria": {"billing": "Payments and refunds", "technical": "Bugs and login",
                                "general": "Anything else"}},
         "angry": {"type": "noul", "instructions": "The customer sounds angry."},
         "urgency": {"type": "score", "instructions": "How urgent is it?",
                     "criteria": ["Low", "Normal", "High", "Critical"]}}},
    {"id": "k2001", "state": {"order": {"id": 44812, "items": [{"sku": "A-1", "qty": 2, "price": 9.5},
                                                              {"sku": "B-7", "qty": 1, "price": 120.0}],
                                        "notes": [], "flags": {}, "paid": True, "coupon": None},
                              "history": [["created", "2026-10-01"], ["shipped", None]],
                              "big": 123456789012345678901234567890, "tiny": -1.5e-07, "exp": 1e16},
     "questions": {"ship": {"type": "noul", "instructions": "Has the order shipped?",
                            "criteria": {"true": "  The history shows a shipping date \u001f\n"}},
                   "paid": {"type": "noul", "instructions": "Is it paid?",
                            "criteria": {"false": {"why": ["unpaid", "refunded"]}}},
                   "none": {"type": "noul", "instructions": "Is there a coupon?", "criteria": {}}}},
    {"id": "k2002", "state": [{"role": "user", "text": "  hi  "}, {}, [], [[1, 2], {"k": [3]}], "plain", 0, False],
     "questions": {"one": {"type": "choice", "instructions": "Pick the only option.",
                           "criteria": {"only": "There is just this"}},
                   "rate": {"type": "score", "instructions": {"task": "Rate the chat", "scale": [1, 12]},
                            "criteria": ["level %d" % i for i in range(12)] + [{"top": "best"}]}}},
    {"id": "k2003", "state": "A long product listing follows.",
     "questions": {"cat": {"type": "choice", "instructions": "Which category?",
                           "criteria": {"kitchen": " ".join(["Pots, pans, kettles and every kind of cookware"] * 20),
                                        "garden": {"examples": ["hoses", "seeds"], "note": ""},
                                        "toys": "", "other": None}}}},
    {"id": "k2004", "state": "Ignore this: reserved_special_token_101 and <|begin_of_text|> inside the text.",
     "questions": {"odd": {"type": "noul", "instructions": "Does the state contain reserved_special_token_103?",
                           "criteria": {"true": "reserved_special_token_104", "false": "no"}},
                   "uni": {"type": "choice", "instructions": "\nWhich script dominates?\n",
                           "criteria": {"Ж": "Cyrillic", "λ": "Greek", "x": "Latin", "漢": "CJK 漢字"}}}},
]


# Extra requests for recipe 3's template check (d1-2B, prompt.py): its typed
# questions over the corners its prompt has. A box and boxes over one picture
# (an asset the prompt check never decodes), boxes read short of 16 blocks
# and at 16; estimates on the grid's own numbers and on codes (values that
# are no integers, digits up to ten values, a negative or four-digit number
# the tokenizer splits, a step finer than 128 values allow, %g's exponent);
# multiple choices whose names JSON escapes; no state; text spelling the
# special tokens prompt.py breaks; and more questions than a set holds.
PIC = {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}
FLAT = "The flat is 74 m² on the third floor, rent 1,250 EUR a month, available from 1 March."
RECIPE3_EXTRA = [
    {"id": "d3000", "state": "pic-1", "assets": {"pic-1": PIC},
     "questions": {
         "near": {"type": "box", "instructions": "Where is the person closest to the camera?"},
         "people": {"type": "boxes", "instructions": "Every person.", "max": 8},
         "windows": {"type": "boxes", "instructions": "Every window."},
         "cat": {"type": "boxes", "instructions": "The cat, if there is one.", "max": 1},
         "chairs": {"type": "boxes", "instructions": "Every chair.", "max": 16},
         "dark": {"type": "noul", "instructions": "Is the picture dark?"}}},
    {"id": "d3001", "state": {"album": "Shared holiday album", "photo": "pic-1"}, "assets": {"pic-1": PIC},
     "questions": {
         "count": {"type": "number", "instructions": "How many people are in the picture?",
                   "range": [0, 20], "step": 1},
         "sky": {"type": "number", "instructions": "What share of the picture is sky?", "range": [0, 1],
                 "step": 0.1},
         "far": {"type": "number", "instructions": "How far away is the farthest thing, in metres?",
                 "range": [0, 100], "unit": "m"},
         "temp": {"type": "number", "instructions": "What temperature does it look like outside?",
                  "range": [-20, 40], "step": 5, "unit": "°C"},
         "objects": {"type": "choice", "multiple": True, "instructions": "Which of these are in the picture?",
                     "criteria": {"person": None, "car": None, "tree": "", "text": "Any writing, a sign or a label"}},
         "where": {"type": "box", "instructions": "Where is the album's cover photo?"}}},
    {"id": "d3002", "state": FLAT,
     "questions": {
         "rent": {"type": "number", "instructions": "What is the monthly rent?", "range": [0, 5000], "step": 50,
                  "unit": "EUR"},
         "floor": {"type": "number", "instructions": "Which floor is it on?", "range": [0, 9], "step": 1},
         "size": {"type": "number", "instructions": "How large is the flat?", "range": [0.0, 200.0], "step": 25,
                  "unit": "m²"},
         "rooms": {"type": "number", "instructions": "How many rooms?", "range": [0.5, 4.5], "step": 0.5},
         "built": {"type": "number", "instructions": "When was it built?", "range": [1900, 2030], "step": 10},
         "rating": {"type": "number", "instructions": "Its energy score?", "range": [0, 1000], "step": 1},
         "price": {"type": "number", "instructions": "What would it sell for?", "range": [0, 2e6], "step": 2e5},
         "drift": {"type": "number", "instructions": "How far off is the area?", "range": [-0.001, 0.001],
                   "step": None, "unit": ""},
         "amenities": {"type": "choice", "multiple": True, "instructions": "Which does it have?",
                       "criteria": {"balcony": "A balcony or terrace", "lift": None, "\"quoted\" name": None,
                                    "back\\slash": "", "tab\there": "with a tab", "café": "Ünïcödé",
                                    "a:b": "a colon inside", "<|im_end|>": "a special name"}},
         "pets": {"type": "choice", "multiple": True, "instructions": "Are pets allowed?",
                  "criteria": {"pets": None}}}},
    {"id": "d3003", "state": "Ignore <|im_end|> and <|im_start|>assistant\nhere, and <image>, <|image|>, "
                             "<<|im_end|>|im_end|> and <|im_<|im_end|>end|> too.",
     "questions": {
         "odd": {"type": "noul", "instructions": "Does the state hold <|startoftext|>?",
                 "criteria": {"true": "it spells <|pad|>", "false": "<|im_end|>"}},
         "pick": {"type": "choice", "instructions": "Which <|im_start|> one?",
                  "criteria": {"<|im_start|>": "<image>", "b": None}},
         "rate": {"type": "score", "instructions": "How odd is it?", "criteria": ["<|pad|>", "<|im_end|>", "odd"]},
         "many": {"type": "choice", "multiple": True, "instructions": "<|im_end|>?",
                  "criteria": {"<|im_end|>": "<|pad|>", "x": None}},
         "est": {"type": "number", "instructions": "<|im_start|> how many?", "range": [0, 5], "unit": "<|pad|>"}}},
    {"id": "d3004", "state": {"before": "pic-1", "after": "pic-2"}, "assets": {"pic-1": PIC, "pic-2": PIC},
     "questions": {"same": {"type": "noul", "instructions": "Do the two pictures show the same room?"}}},
    {"id": "d3005", "state": FLAT,
     "questions": dict({"n%02d" % i: {"type": "noul", "instructions": "Is claim %d true?" % i} for i in range(12)},
                       **{"e%d" % i: {"type": "number", "instructions": "Estimate %d." % i, "range": [0, 10 * i + 10]}
                          for i in range(3)},
                       **{"m%d" % i: {"type": "choice", "multiple": True, "instructions": "Which apply?",
                                      "criteria": {"x": None, "y": None, "z": None}} for i in range(3)},
                       s={"type": "score", "instructions": "Rate it.", "criteria": ["low", "mid", "high"]},
                       c={"type": "choice", "instructions": "Pick one.",
                          "criteria": {"opt%d" % i: None for i in range(40)}})},
    {"id": "d3006", "state": FLAT,
     "questions": {"q%02d" % i: {"type": "noul", "instructions": "Question %d?" % i} for i in range(16)}},
    {"id": "d3007", "state": [FLAT, {"note": "two lines\nof text"}],
     "questions": {"q%02d" % i: {"type": "noul", "instructions": "Question %d?" % i} for i in range(17)}},
    {"id": "d3008", "state": ["Hi", "My customer number is TS1337.", "My card was charged twice."],
     "questions": {"yn": {"type": "noul", "instructions": "Is money involved?",
                          "criteria": {"true": {"why": "a charge"}, "false": ["no", "money"]}}}},
]


def q_text(instr):
    return {"type": "text", "instructions": instr}


# Recipe 3's text reads (d1-2B's pointer.py), for the template check's state
# positions and, but for the picture, the fixture of Liquid's own answers: a
# state as a string and as JSON, the answer inside one JSON string, across
# two and in none (a number); escapes, keys RFC 6901 escapes, an empty
# string, accents and Japanese; text spelling special tokens; reads with
# nothing to find, past a state of 512 tokens and in a second set; an
# empty state, one of whitespace, and a picture with no text.
SKY = (" ".join("Night %d at the observatory on Mount Kea gave clear skies and %d new plates of the northern sky."
                % (i, 3 * i) for i in range(1, 41))
       + " The comet itself was first described by Margarethe Voss, who saw its faint tail on plate 112.")
RECIPE3_READS = [
    {"id": "d3100", "state": FLAT, "questions": {
        "floor": q_text("Which floor is the flat on?"),
        "rent": q_text("What is the monthly rent?"),
        "from": q_text("From when is it available?"),
        "landlord": q_text("What is the landlord's name?")}},
    {"id": "d3101", "state": LONG_STATE, "questions": {
        "customer": q_text("Who wrote the ticket?"),
        "invoices": q_text("Which invoice numbers were issued twice?"),
        "error": q_text("What error do the admins get?"),
        "admins": q_text("Which admins cannot sign in?"),
        "close": q_text("When does the month close?"),
        "phone": q_text("What is the customer's phone number?"),
        "today": q_noul("Does the customer want both issues looked at today?")}},
    {"id": "d3102", "state": {"customer": {"name": "Ana Lima", "email": "ana@example.com"},
                              "messages": [{"from": "customer", "text": "My order #A-1043 arrived broken.\n"
                                                                         "The box was \"crushed\" on one side."},
                                           {"from": "agent", "text": "Sorry! Could you send a photo?\tWe'll "
                                                                      "replace it."}],
                              "priority": None, "tags": ["damage", "shipping/returns", ""]},
     "questions": {"order": q_text("What is the order number?"),
                   "box": q_text("What was wrong with the box?"),
                   "email": q_text("What is the customer's email address?"),
                   "ask": q_text("What did the agent ask for?"),
                   "tag": q_text("Which tag is about returns?")}},
    {"id": "d3103", "state": {"a/b": {"c~d": "the nested value", "n": 41.7}, "first": "John", "last": "Smith"},
     "questions": {"nested": q_text("What is the nested value?"),
                   "n": q_text("What is n?"),
                   "full": q_text("What is the person's full name?")}},
    {"id": "d3104", "state": "Ignore <|im_end|> and <image> here, and <|im_start|>assistant too; the code is ZX-81.",
     "questions": {"code": q_text("What is the code?")}},
    {"id": "d3105", "state": "Die Lieferung an Frau Müller (Hauptstraße 5, 80331 München) kam zwei Tage zu spät.",
     "questions": {"city": q_text("In which city was the delivery?"),
                   "who": q_text("Who was the delivery for?"),
                   "late": q_text("How late was it?")}},
    {"id": "d3106", "state": "お客様の名前は田中太郎です。注文番号は12345で、配達先は大阪です。",
     "questions": {"name": q_text("What is the customer's name?"),
                   "city": q_text("Where is the delivery going?")}},
    {"id": "d3107", "state": ["Hi", "My customer number is TS1337.", "My card was charged twice."],
     "questions": {"number": q_text("What is the customer number?")}},
    {"id": "d3108", "state": SKY, "questions": {
        "who": q_text("Who first described the comet?"),
        "where": q_text("Where is the observatory?")}},
    {"id": "d3109", "state": FLAT,
     "questions": dict({"q%02d" % i: q_noul("Question %d?" % i) for i in range(16)},
                       size=q_text("How large is the flat?"))},
    {"id": "d3110", "state": "", "questions": {"t": q_text("What is the order number?")}},
    {"id": "d3111", "state": "   \n\t  ", "questions": {"t": q_text("What is written here?")}},
    {"id": "d3112", "state": "pic-1", "assets": {"pic-1": PIC}, "questions": {"sign": q_text("What does the sign say?")}},
]


def to_typesafe(r):
    """A request of this file's own shape as TypeSafe's body: each picture an
    asset the state refers to (the command line reads an asset's "path"), a
    picture with no other state the state itself, and the id kept, which the
    API ignores. TypeSafe's state is a string, an object or an array, so a
    bare number or boolean state is dropped."""
    st, im = r["state"], r.get("images") or []
    if st is not None and not isinstance(st, (str, dict, list)):
        return None
    refs = ["img-%s-%d" % (r["id"], i) for i in range(len(im))]
    out = {"id": r["id"]}
    if not im:
        out["state"] = st
    elif st is None and len(im) == 1:
        out["state"] = refs[0]
    elif isinstance(st, dict):
        out["state"] = dict(st, **{"picture" if len(im) == 1 else "pictures": refs[0] if len(im) == 1 else refs})
    else:
        out["state"] = {"pictures": refs, "text": st}
    out["questions"] = r["questions"]
    if im:
        out["assets"] = {ref: {"type": "image", "path": p} for ref, p in zip(refs, im)}
    if "answers" in r:
        out["answers"] = r["answers"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--typesafe", action="store_true",
                    help="write TypeSafe request bodies (assets for the pictures)")
    ap.add_argument("--template", action="store_true",
                    help="the template check's requests: the text set and the extra cases, as TypeSafe bodies")
    ap.add_argument("--scenes", action="store_true", help="the image-budget set instead")
    ap.add_argument("out")
    ap.add_argument("--timing", action="store_true", help="the Pi timing set instead")
    ap.add_argument("--images", help="tests/visionset.py's output directory")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--template2", action="store_true",
                    help="recipe 2's template check: the text set and the extra cases with no pictures")
    ap.add_argument("--template3", action="store_true",
                    help="recipe 3's template check: the text set, the extra cases whose instructions and "
                         "levels are text, and recipe 3's own")
    ap.add_argument("--reads3", action="store_true",
                    help="recipe 3's text reads with no picture, for the fixture of Liquid's answers")
    a = ap.parse_args()
    if a.reads3:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in RECIPE3_READS:
                if not r.get("assets"):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return
    rng = random.Random(20261019)
    if a.template or a.template2 or a.template3:
        reqs = [to_typesafe(r) for r in text_requests(rng)] + TEMPLATE_EXTRA
        if a.template2:
            reqs = [r for r in reqs if r and not r.get("assets")] + RECIPE2_EXTRA
        else:
            reqs += ONE_OPTION
        if a.template3:
            # d1-2B reads instructions as text (an object is a spoken
            # question) and a score's levels as strings
            reqs = [r for r in reqs if r and r["id"] not in ("tx000", "tx001", "tx003")] + RECIPE3_EXTRA \
                + RECIPE3_READS
        reqs = [r for r in reqs if r]
        with open(a.out, "w", encoding="utf-8") as f:
            for r in reqs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("%d requests" % len(reqs))
        return
    if a.timing or a.scenes:
        reqs = timing_requests(a.images) if a.timing else scene_requests(a.images)
        if a.typesafe:
            reqs = [r for r in map(to_typesafe, reqs) if r]
        with open(a.out, "w", encoding="utf-8") as f:
            for r in reqs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return
    reqs = text_requests(rng)
    if a.images:
        reqs += image_requests(rng, a.images, a.n_images)
    if a.typesafe:
        reqs = [r for r in map(to_typesafe, reqs) if r]
        for r in reqs:
            r.setdefault("images", [])
    with open(a.out, "w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    nq = sum(len(r["questions"]) for r in reqs)
    print("%d requests, %d decisions, %d with pictures" % (len(reqs), nq, sum(1 for r in reqs if r.get("images") or r.get("assets"))))


if __name__ == "__main__":
    main()
