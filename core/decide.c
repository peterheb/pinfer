/* Decisions: a state and named questions in, a distribution over each
 * question's options out, and not one token generated.
 *
 * There are two recipes, one per decision model. Recipe 1 is Liquid AI's
 * d1-3B, LFM2.5-VL-3B post-trained to answer in one forward pass, and the
 * prompt.py, runner.py and api.py that ship with it. A decision is:
 *
 *   1. a prompt: the BOS, a user turn holding the pictures' markers, the
 *      state, "QUESTION:", the question with each option behind a code that
 *      is one token, a "Reply with ... only." line, and the assistant header;
 *   2. one forward to the slot after the header;
 *   3. the logits there of each option's tokens. An option scores its best
 *      form (yes, Yes; "A" and " A"), and a softmax over the options is the
 *      answer. A log-softmax over the vocabulary first, as the reference
 *      does, would take the same constant off every option, so the lm_head
 *      runs for those few rows and no others (pn_forward_rows).
 *
 * Several questions over one state share it: the state is prefilled once,
 * the context snapshotted, and each question runs from the snapshot - the
 * reference's trunk and branches. Like the reference, the state and each
 * question are encoded apart when there are several, and the whole prompt
 * at once when there is one (a question whose instructions begin with a
 * newline encodes differently across that seam).
 *
 * The transport is TypeSafe's: the request is its System One body, pictures
 * as its assets, faults as its statuses (docs.typesafe.ai/api), since
 * Liquid ships no HTTP layer. What comes back is Liquid's: system_one's
 * {"answers", "usage"} with api.py's answer() for each (README "d1-3B, the
 * product" lists where either is departed from). The state is
 * written as the reference writes it: a string as it is, any other value
 * through json.dumps(indent=2, ensure_ascii=False), key order and all
 * (pn_dumps_indent). Instructions and descriptions given as structure are
 * Python's str() of them, which for an object is its repr: that is what
 * the reference's f-strings make of one.
 *
 * Where Liquid's Python would quietly write a prompt nobody meant - a type
 * it does not know read as a choice, "No: None" for a noul given only what
 * yes means, the last of two duplicate keys, a string cut at a NUL - this
 * refuses instead, with the sentence and the status TypeSafe gives.
 *
 * Recipe 2 is IFM's K2-Type-0.9B, a K2-Horizon-0.9B fine-tuned the same
 * way, and the jev/ code that ships with it (encode.py, model.py,
 * serve.py). Its prompt is cut by five marker tokens inserted by id, never
 * spelled in the text:
 *
 *   BOS <state> state | <q> instructions <opt> option </opt> ... <decide>
 *
 * with the state written by encode.py's render(), a YAML-like listing, and
 * each option its "key: description", its level, or a noul's "false" and
 * "true" with their definitions, of which the model reads 128 tokens. Each
 * question sees the state and itself, its positions starting where the
 * state ends: the trunk and branches above, now for one question as well.
 * Its answer is no token: the final-normed hidden state at each </opt> is
 * scored against the one at <decide> by the file's pointer head
 * (pn_decide_scores), and a softmax over the options is the distribution.
 * The request is TypeSafe's again, refused as recipe 1 refuses it where
 * the rules are the same; what comes back is serve.py's {"answers",
 * "model", "input_tokens", "latency_ms"} with its answer() for each, to
 * four places (README "K2-Type-0.9B" lists the departures).
 *
 * Recipe 3 is d1-2B's, recipe 1's decision with a set of questions after
 * one state and typed answers read at named slots: core/decide_set.c. It
 * shares this file's request, its pictures and recipe 1's noul, choice and
 * score prompts (decide_int.h). */
#include "decide_int.h"
#include "libm.h"
#include "unicode.h"
#include "vision.h"   /* pn_image_resize */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DQ_MAX_REF      1024     /* TypeSafe: bytes per asset reference */
#define DQ_MAX_REFS     65536    /* TypeSafe: bytes of all references */

int32_t pn_decide_one_token(void *tok, const char *s) {
    int32_t id[4];
    return pn_tok_encode((pn_tokenizer *)tok, s, -1, id, 4) == 1 ? id[0] : -1;
}

/* ------------------------------------------------------------- refuse -- */

int dq_refuse(dq_ctx *x, int status, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(x->why, x->why_n, fmt, ap);
    va_end(ap);
    *x->status = status;
    return -1;
}

/* Every object of the request, at any depth, with no key twice: Python's
 * json.loads keeps the last value at the first one's place, so the model
 * would read something the sender wrote two ways. Sorted copies of the
 * keys, so a large state costs n log n. */
static int key_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}
static int no_duplicates(dq_ctx *x, pn_json_doc *d, pn_json_node *n) {
    if (n->kind != PNJ_OBJ && n->kind != PNJ_ARR) return 0;
    if (n->kind == PNJ_OBJ && n->count > 1) {
        const char **k = pn_alloc(pn_size_mul((size_t)n->count, sizeof *k, "decide keys"));
        int c = 0;
        for (int i = n->first; i >= 0 && c < n->count; i = d->nodes[i].next) k[c++] = d->nodes[i].key;
        qsort(k, (size_t)c, sizeof *k, key_cmp);
        for (int i = 1; i < c; i++)
            if (!strcmp(k[i - 1], k[i])) {
                int r = dq_refuse(x, 422, "the key \"%.80s\" appears twice in one object", k[i]);
                free(k);
                return r;
            }
        free(k);
    }
    for (int i = n->first; i >= 0; i = d->nodes[i].next)
        if (no_duplicates(x, d, &d->nodes[i])) return -1;
    return 0;
}

static int depth_of(pn_json_doc *d, const pn_json_node *n) {
    if (n->kind != PNJ_OBJ && n->kind != PNJ_ARR) return 0;
    int most = 0;
    for (int i = n->first; i >= 0; i = d->nodes[i].next) {
        int k = depth_of(d, &d->nodes[i]);
        if (k > most) most = k;
    }
    return most + 1;
}

int dq_entry_ok(dq_ctx *x, pn_json_doc *d, const pn_json_node *v, const char *name, const char *what) {
    char at[200];
    if (name) snprintf(at, sizeof at, "question \"%.80s\": %s", name, what);
    else snprintf(at, sizeof at, "%s", what);
    if (!v || (v->kind != PNJ_STR && v->kind != PNJ_OBJ && v->kind != PNJ_ARR))
        return dq_refuse(x, 422, "%s must be a string, an object or an array", at);
    if (depth_of(d, v) > DQ_MAX_DEPTH)
        return dq_refuse(x, 400, "%s nests deeper than %d levels", at, DQ_MAX_DEPTH);
    return 0;
}

/* ------------------------------------------------------------ codes -- */

/* The aliases' fallback pool, in the reference's order: A..Z, 00..99, a..z,
 * #0..#199, then AA..ZZ. Where a tokenizer splits digits the later entries
 * are two tokens and are skipped. */
static int pool_entry(int i, char *buf) {
    if (i < 26)  { snprintf(buf, 16, "%c", 'A' + i); return 1; }
    i -= 26;
    if (i < 100) { snprintf(buf, 16, "%02d", i); return 1; }
    i -= 100;
    if (i < 26)  { snprintf(buf, 16, "%c", 'a' + i); return 1; }
    i -= 26;
    if (i < 200) { snprintf(buf, 16, "#%d", i); return 1; }
    i -= 200;
    if (i < 676) { snprintf(buf, 16, "%c%c", 'A' + i / 26, 'A' + i % 26); return 1; }
    return 0;
}

/* The request passed pn_json_check, so the bytes are valid UTF-8. */
uint32_t dq_next_cp(const unsigned char **p) {
    const unsigned char *s = *p;
    if (!*s) return 0;
    uint32_t c = *s++;
    int extra = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
    if (extra) c &= 0x3fu >> extra;
    for (; extra && (*s & 0xc0) == 0x80; extra--) c = (c << 6) | (*s++ & 0x3f);
    *p = s;
    return c;
}

int dq_codes(dq_ctx *x, const char *name, pn_json_doc *d, pn_json_node *crit, int n, int scheme,
             char (*codes)[16], int32_t *tid) {
    const pn_decide_opts *o = x->o;
    int native = crit != NULL, i = 0;
    for (int k = crit ? crit->first : -1; k >= 0 && native; k = d->nodes[k].next, i++) {
        /* str(label).strip(), then one code point that is a letter
         * (str.isalpha, so any script's) */
        const unsigned char *s = (const unsigned char *)d->nodes[k].key, *b = s, *e = s;
        for (const unsigned char *p = s, *at = s;; at = p) {
            uint32_t cp = dq_next_cp(&p);
            if (!cp) break;
            if (dq_py_space(cp)) { if (b == at) b = p; }
            else e = p;
        }
        const unsigned char *p = b;
        uint32_t cp = b < e ? dq_next_cp(&p) : 0;
        if (!cp || p != e || pnu_class(cp) != PNU_L || e - b > 15) { native = 0; break; }
        memcpy(codes[i], b, (size_t)(e - b));
        codes[i][e - b] = 0;
    }
    for (i = 0; i < n; i++) {
        if (native) ;
        else if (n <= 26 || (scheme == 2 && i < 26)) snprintf(codes[i], 16, "%c", 'A' + i);
        else if (scheme == 2) snprintf(codes[i], 16, "%c%c", 'A' + (i - 26) / 26, 'A' + (i - 26) % 26);
        else snprintf(codes[i], 16, "%02d", i);
        int32_t id = o->one_token(o->ud, codes[i]);
        for (int j = 0; id >= 0 && j < i; j++) if (tid[j] == id) id = -1;
        for (int p = 0; id < 0; p++) {
            char buf[16];
            if (!pool_entry(p, buf))
                return dq_refuse(x, 422, "question \"%s\": no single-token code left for %d options",
                                 name, n);
            id = o->one_token(o->ud, buf);
            for (int j = 0; id >= 0 && j < i; j++) if (tid[j] == id) id = -1;
            if (id >= 0) memcpy(codes[i], buf, sizeof buf);
        }
        tid[i] = id;
    }
    return 0;
}

/* --------------------------------------------------------- questions -- */

/* str() of a value the schema allows: a string as it is, an object or an
 * array as Python's repr, which is what the reference's f-strings write */
void dq_put_text(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_STR) pn_str_puts(s, v->v.str);
    else pn_pyrepr(s, d, v);
}

/* _ids: the forms that are one token, each once, appended to ids. */
static int add_forms(const pn_decide_opts *o, int32_t *ids, const char *const *forms, int nf, int *have) {
    int got = 0, from = *have;
    for (int f = 0; f < nf; f++) {
        int32_t id = o->one_token(o->ud, forms[f]);
        if (id < 0) continue;
        int seen = 0;
        for (int j = from; j < *have; j++) seen |= ids[j] == id;
        if (seen) continue;
        ids[(*have)++] = id;
        got++;
    }
    return got;
}

int dq_forms(dq_ctx *x, const char *name, int kind, pn_json_doc *d, pn_json_node *crit, int n,
             int scheme, int32_t *ids, int *start, char (*codes)[16]) {
    const pn_decide_opts *o = x->o;
    int have = 0;
    if (kind == DQ_NOUL) {
        static const char *const yes[] = { "yes", "Yes", "YES" }, *const no[] = { "no", "No", "NO" };
        start[0] = 0;
        int a = add_forms(o, ids, yes, 3, &have);
        start[1] = have;
        int b = add_forms(o, ids, no, 3, &have);
        start[2] = have;
        if (!a || !b) return dq_refuse(x, 422, "this tokenizer has no single-token yes or no");
        return 0;
    }
    if (kind == DQ_SCORE) {
        for (int i = 0; i < n; i++) {
            char digit[16];
            snprintf(digit, sizeof digit, "%d", i);
            start[i] = have;
            int32_t id = o->one_token(o->ud, digit);
            if (id < 0) return dq_refuse(x, 422, "this tokenizer splits the digit %d", i);
            ids[have++] = id;
            if (codes) memcpy(codes[i], digit, sizeof digit);
        }
        start[n] = have;
        return 0;
    }
    char (*own)[16] = codes ? codes : pn_alloc(pn_size_mul((size_t)n, sizeof *own, "decide codes"));
    int32_t *tid = pn_alloc(pn_size_mul((size_t)n, sizeof(int32_t), "decide codes"));
    int rc = dq_codes(x, name, d, crit, n, scheme, own, tid);
    for (int i = 0; !rc && i < n; i++) {
        start[i] = have;
        ids[have++] = tid[i];
        char sp[20];
        snprintf(sp, sizeof sp, " %s", own[i]);
        int32_t id = o->one_token(o->ud, sp);
        if (id >= 0 && id != tid[i]) ids[have++] = id;
    }
    start[n] = have;
    if (!codes) free(own);
    free(tid);
    return rc;
}

void dq_block(pn_str *s, pn_json_doc *d, int kind, pn_json_node *in, pn_json_node *crit, int n,
              char (*codes)[16]) {
    dq_put_text(s, d, in);
    if (kind == DQ_NOUL) {
        if (crit) {
            pn_str_puts(s, "\nYes: ");
            dq_put_text(s, d, pn_json_get(d, crit, "true"));
            pn_str_puts(s, "\nNo: ");
            dq_put_text(s, d, pn_json_get(d, crit, "false"));
        }
        pn_str_puts(s, "\n\nReply with yes or no only.");
        return;
    }
    pn_str_puts(s, kind == DQ_SCORE ? "\n\n" : "\n\nOptions:\n");
    int i = 0;
    for (int k = crit->first; k >= 0; k = d->nodes[k].next, i++) {
        if (i) pn_str_puts(s, "\n");
        if (kind == DQ_SCORE) {
            char digit[16];
            snprintf(digit, sizeof digit, "%d ", i);
            pn_str_puts(s, digit);
            dq_put_text(s, d, &d->nodes[k]);
            continue;
        }
        pn_str_puts(s, codes[i]);
        pn_str_puts(s, " ");
        /* `desc or label.replace("_", " ")`: an empty description, or
         * null, gives the option's name */
        pn_json_node *v = &d->nodes[k];
        int blank = v->kind == PNJ_NULL || (v->kind == PNJ_STR && !*v->v.str)
                 || ((v->kind == PNJ_OBJ || v->kind == PNJ_ARR) && v->first < 0);
        if (!blank) dq_put_text(s, d, v);
        else for (const char *c = v->key; *c; c++) pn_str_put(s, *c == '_' ? " " : c, 1);
    }
    if (kind == DQ_SCORE) {
        char tail[64];
        snprintf(tail, sizeof tail, "\n\nReply with a single digit 0-%d only.", n - 1);
        pn_str_puts(s, tail);
    } else pn_str_puts(s, "\n\nReply with the option code only.");
}

/* Recipe 2's text: encode.py's render(), a YAML-like listing in place of
 * recipe 1's JSON. A mapping is a "key: value" line per member, a member
 * that is itself a container "key:" and its listing two spaces deeper; a
 * list is a "- item" line per item, a container item listed one level deeper
 * and stripped, so it starts on the dash's line. A scalar is Python's str()
 * of it, and the lines are joined by newlines with none at the end. */

/* str.isspace: Unicode White_Space and the four separators 0x1c..0x1f */
int dq_py_space(uint32_t cp) { return pnu_is_space(cp) || (cp >= 0x1c && cp <= 0x1f); }

/* str.strip() of s from byte `at` on, in place */
static void strip_from(pn_str *s, size_t at) {
    const unsigned char *p = (const unsigned char *)s->p + at, *b = NULL, *e = p;
    for (const unsigned char *c = p, *was = p;; was = c) {
        uint32_t cp = dq_next_cp(&c);
        if (!cp) break;
        if (!dq_py_space(cp)) { if (!b) b = was; e = c; }
    }
    size_t n = b ? (size_t)(e - b) : 0;
    if (n) memmove(s->p + at, b, n);
    s->n = at + n;
    s->p[s->n] = 0;
}

static int container(const pn_json_node *v) { return v->kind == PNJ_OBJ || v->kind == PNJ_ARR; }

static void render(pn_str *s, pn_json_doc *d, pn_json_node *v, int indent) {
    if (!container(v)) {
        for (int i = 0; i < indent; i++) pn_str_puts(s, "  ");
        pn_pystr(s, d, v);
        return;
    }
    for (int k = v->first; k >= 0; k = d->nodes[k].next) {
        pn_json_node *x = &d->nodes[k];
        if (k != v->first) pn_str_puts(s, "\n");
        for (int i = 0; i < indent; i++) pn_str_puts(s, "  ");
        if (v->kind == PNJ_OBJ) {
            pn_str_puts(s, x->key);
            pn_str_puts(s, container(x) ? ":\n" : ": ");
            if (container(x)) render(s, d, x, indent + 1);
            else pn_pystr(s, d, x);
        } else {
            pn_str_puts(s, "- ");
            size_t at = s->n;
            if (container(x)) { render(s, d, x, indent + 1); strip_from(s, at); }
            else pn_pystr(s, d, x);
        }
    }
}

/* What serve.py's to_record makes of an instruction, a description or a
 * level: a string as it is, structure rendered */
static void put_rendered(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_STR) pn_str_puts(s, v->v.str);
    else render(s, d, v, 0);
}

/* encode.py's options_and_target, the text of each option: a choice's
 * "key: description" (the key alone when there is none), a score's level,
 * a noul's "false" and "true", each with its definition when given. */
static void marked_question(pn_json_doc *d, dq *q, pn_json_node *in) {
    pn_json_node *cr = q->crit;
    put_rendered(&q->text, d, in);
    q->opt = pn_alloc(pn_size_mul((size_t)q->n, sizeof *q->opt, "decide options"));
    if (q->kind == DQ_NOUL) {
        static const char *const side[2] = { "false", "true" };
        for (int i = 0; i < 2; i++) {
            pn_json_node *v = cr ? pn_json_get(d, cr, side[i]) : NULL;
            pn_str t = {0};
            if (v) put_rendered(&t, d, v);
            pn_str_puts(&q->opt[i], side[i]);
            if (t.n) {
                /* render(crit[k]).strip(), when crit[k] is not empty */
                pn_str_puts(&q->opt[i], ": ");
                size_t at = q->opt[i].n;
                pn_str_put(&q->opt[i], t.p, t.n);
                strip_from(&q->opt[i], at);
            }
            pn_str_free(&t);
        }
        return;
    }
    int i = 0;
    for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
        pn_json_node *v = &d->nodes[k];
        pn_str *o = &q->opt[i];
        if (q->kind == DQ_SCORE) { put_rendered(o, d, v); continue; }
        pn_str t = {0};
        if (v->kind != PNJ_NULL) put_rendered(&t, d, v);
        pn_str_puts(o, v->key);
        if (t.n) { pn_str_puts(o, ": "); pn_str_put(o, t.p, t.n); }
        pn_str_free(&t);
    }
}

static int question(dq_ctx *x, pn_json_doc *d, dq *q) {
    pn_json_node *ty = pn_json_get(d, q->q, "type");
    pn_json_node *in = pn_json_get(d, q->q, "instructions");
    pn_json_node *cr = q->crit = pn_json_get(d, q->q, "criteria");
    if (!ty || ty->kind != PNJ_STR)
        return dq_refuse(x, 422, "question \"%s\": type must be \"noul\", \"choice\" or \"score\"", q->name);
    if (!strcmp(ty->v.str, "noul")) q->kind = DQ_NOUL;
    else if (!strcmp(ty->v.str, "choice")) q->kind = DQ_CHOICE;
    else if (!strcmp(ty->v.str, "score")) q->kind = DQ_SCORE;
    else if (!strcmp(ty->v.str, "box"))
        return dq_refuse(x, 422, "question \"%s\": a box asks where something is, and this model "
                         "answers noul, choice and score only", q->name);
    else
        return dq_refuse(x, 422, "question \"%s\": unknown type \"%.40s\" (noul, choice or score)",
                         q->name, ty->v.str);
    if (!in) return dq_refuse(x, 422, "question \"%s\" has no instructions", q->name);
    if (dq_entry_ok(x, d, in, q->name, "instructions")) return -1;
    if (q->kind == DQ_CHOICE) {
        if (!cr || cr->kind != PNJ_OBJ)
            return dq_refuse(x, 422, "choice \"%s\" needs criteria: {option: description}", q->name);
        /* recipe 2 points at its options, so one is a question it can be
         * asked (K2-Type's README); recipe 1 writes a menu of two or more */
        int least = x->r->recipe == 2 ? 1 : 2;
        if (cr->count < least || cr->count > DQ_MAX_OPTIONS)
            return dq_refuse(x, 422, "choice \"%s\" has %d options; a choice takes %d to %d",
                             q->name, cr->count, least, DQ_MAX_OPTIONS);
        for (int k = cr->first; k >= 0; k = d->nodes[k].next) {
            pn_json_node *v = &d->nodes[k];
            if (!*v->key) return dq_refuse(x, 422, "choice \"%s\": an option's name is empty", q->name);
            char what[120];
            snprintf(what, sizeof what, "option \"%.60s\" (or null)", v->key);
            if (v->kind != PNJ_NULL && dq_entry_ok(x, d, v, q->name, what)) return -1;
        }
    } else if (q->kind == DQ_SCORE) {
        if (!cr || cr->kind != PNJ_ARR)
            return dq_refuse(x, 422, "score \"%s\" needs criteria: a list of levels, lowest first", q->name);
        /* recipe 1's answer slot reads one digit per level; recipe 2 points
         * at each level as it points at a choice's options */
        int most = x->r->recipe == 2 ? DQ_MAX_OPTIONS : 10;
        if (cr->count < 2 || cr->count > most)
            return dq_refuse(x, 422, "score \"%s\" has %d levels; a score takes 2 to %d",
                             q->name, cr->count, most);
        int lv = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, lv++) {
            char what[32];
            snprintf(what, sizeof what, "level %d", lv);
            if (dq_entry_ok(x, d, &d->nodes[k], q->name, what)) return -1;
        }
    } else if (cr && x->r->recipe == 2) {
        /* each side is its option's definition, and either may be left out:
         * that option is then its bare name (encode.py) */
        if (cr->kind != PNJ_OBJ)
            return dq_refuse(x, 422, "noul \"%s\": criteria, when given, are {\"true\": ..., \"false\": ...}",
                             q->name);
        for (int k = cr->first; k >= 0; k = d->nodes[k].next) {
            pn_json_node *v = &d->nodes[k];
            if (strcmp(v->key, "true") && strcmp(v->key, "false"))
                return dq_refuse(x, 422, "noul \"%s\": criteria has \"%.40s\", and takes \"true\" and "
                                 "\"false\" only", q->name, v->key);
            char what[32];
            snprintf(what, sizeof what, "criteria.%s", v->key);
            if (dq_entry_ok(x, d, v, q->name, what)) return -1;
        }
    } else if (cr) {
        /* the reference writes "Yes: <true>\nNo: <false>", and None for a side
         * not given */
        pn_json_node *y = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "true") : NULL;
        pn_json_node *f = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "false") : NULL;
        if (!y || !f || cr->count != 2)
            return dq_refuse(x, 422, "noul \"%s\": criteria, when given, are {\"true\": ..., \"false\": ...}, "
                             "both sides", q->name);
        if (dq_entry_ok(x, d, y, q->name, "criteria.true") || dq_entry_ok(x, d, f, q->name, "criteria.false"))
            return -1;
    }

    q->n = q->kind == DQ_NOUL ? 2 : cr->count;
    q->p = pn_alloc(pn_size_mul((size_t)q->n, sizeof(double), "decide answer"));
    if (x->r->recipe == 2) { marked_question(d, q, in); return 0; }
    q->ids = pn_alloc(pn_size_mul((size_t)q->n + 3, 2 * sizeof(int32_t), "decide forms"));
    q->start = pn_alloc(pn_size_mul((size_t)q->n + 1, sizeof(int), "decide forms"));
    char (*codes)[16] = pn_alloc(pn_size_mul((size_t)q->n, sizeof *codes, "decide codes"));
    int rc = dq_forms(x, q->name, q->kind, d, cr, q->n, 1, q->ids, q->start, codes);
    if (!rc) {
        dq_block(&q->text, d, q->kind, in, cr, q->n, codes);
        pn_str_puts(&q->text, "<|im_end|>\n<|im_start|>assistant\n");
    }
    free(codes);
    return rc;
}

/* ------------------------------------------------------------- assets -- */

typedef struct { const char *ref; size_t len; pn_json_node *asset; int used; } aref;

/* Where a reference stands in a string: the whole value first, then left
 * to right with no overlaps, the longest reference at the earliest place. */
static int scan_refs(dq_ctx *x, const char *s, aref *a, int na, int in_state, const char *where) {
    pn_decide *r = x->r;
    for (int k = 0; k < na; k++)
        if (!strcmp(s, a[k].ref)) {
            if (!in_state)
                return dq_refuse(x, 422, "%s holds the picture \"%.60s\": this model reads pictures "
                                 "in the state only", where, a[k].ref);
            if (r->ni == DQ_MAX_IMAGES) return dq_refuse(x, 413, "more than %d pictures", DQ_MAX_IMAGES);
            r->img[r->ni++].asset = a[k].asset;
            a[k].used = 1;
            return 0;
        }
    for (const char *p = s; *p;) {
        int best = -1;
        for (int k = 0; k < na; k++)
            if (!strncmp(p, a[k].ref, a[k].len) && (best < 0 || a[k].len > a[best].len)) best = k;
        if (best < 0) { p++; continue; }
        if (!in_state)
            return dq_refuse(x, 422, "%s holds the picture \"%.60s\": this model reads pictures "
                             "in the state only", where, a[best].ref);
        if (r->ni == DQ_MAX_IMAGES) return dq_refuse(x, 413, "more than %d pictures", DQ_MAX_IMAGES);
        r->img[r->ni++].asset = a[best].asset;
        a[best].used = 1;
        p += a[best].len;
    }
    return 0;
}

static int walk_refs(dq_ctx *x, pn_json_doc *d, pn_json_node *v, aref *a, int na, int in_state,
                     const char *where) {
    if (v->kind == PNJ_STR) return scan_refs(x, v->v.str, a, na, in_state, where);
    if (v->kind != PNJ_OBJ && v->kind != PNJ_ARR) return 0;
    for (int i = v->first; i >= 0; i = d->nodes[i].next)
        if (walk_refs(x, d, &d->nodes[i], a, na, in_state, where)) return -1;
    return 0;
}

static int assets(dq_ctx *x, pn_json_doc *d, pn_json_node *as, pn_json_node *qs) {
    pn_decide *r = x->r;
    if (as->kind != PNJ_OBJ) return dq_refuse(x, 422, "assets must be an object of {reference: asset}");
    if (!as->count) return 0;
    aref *a = pn_alloc(pn_size_mul((size_t)as->count, sizeof *a, "decide assets"));
    int na = 0, rc = -1;
    size_t total = 0;
    for (int i = as->first; i >= 0; i = d->nodes[i].next) {
        pn_json_node *v = &d->nodes[i];
        const char *ref = v->key;
        size_t len = strlen(ref);
        int blank = 1;
        for (const char *c = ref; *c; c++) blank &= *c == ' ' || *c == '\t' || *c == '\n' || *c == '\r';
        if (blank) { dq_refuse(x, 400, "an asset's reference is empty or only whitespace"); goto out; }
        if (len > DQ_MAX_REF) { dq_refuse(x, 413, "an asset's reference is over %d bytes", DQ_MAX_REF); goto out; }
        if (len > DQ_MAX_REFS - total) { dq_refuse(x, 413, "the references are over %d bytes", DQ_MAX_REFS); goto out; }
        total += len;
        if (v->kind != PNJ_OBJ) { dq_refuse(x, 422, "asset \"%.60s\" must be an object", ref); goto out; }
        pn_json_node *t = pn_json_get(d, v, "type"), *part = pn_json_get(d, v, "part");
        pn_json_node *b64 = pn_json_get(d, v, "data_base64"), *fmt = pn_json_get(d, v, "format");
        pn_json_node *path = pn_json_get(d, v, "path");
        if (t && (t->kind != PNJ_STR || strcmp(t->v.str, "image"))) {
            dq_refuse(x, 422, "asset \"%.60s\": type must be \"image\"", ref); goto out;
        }
        if (part) {
            dq_refuse(x, 422, "asset \"%.60s\": multipart parts are not read here; send the file as "
                      "data_base64 with its format", ref);
            goto out;
        }
        if (path && !x->o->allow_paths) {
            dq_refuse(x, 422, "asset \"%.60s\": a server reads no local files; send data_base64", ref);
            goto out;
        }
        if (!path) {
            if (!b64 || b64->kind != PNJ_STR || !*b64->v.str) {
                dq_refuse(x, 400, "asset \"%.60s\" needs data_base64", ref); goto out;
            }
            if (!fmt || fmt->kind != PNJ_STR
                || (strcmp(fmt->v.str, "png") && strcmp(fmt->v.str, "jpg") && strcmp(fmt->v.str, "jpeg"))) {
                dq_refuse(x, 400, "asset \"%.60s\": format must be \"png\", \"jpg\" or \"jpeg\"", ref); goto out;
            }
            if (!strncmp(b64->v.str, "data:", 5)) {
                dq_refuse(x, 400, "asset \"%.60s\": data_base64 is the bare base64, with no data: prefix", ref);
                goto out;
            }
        } else if (path->kind != PNJ_STR || !*path->v.str) {
            dq_refuse(x, 422, "asset \"%.60s\": path must be a file name", ref); goto out;
        }
        a[na].ref = ref; a[na].len = len; a[na].asset = v; a[na].used = 0;
        na++;
    }
    if (r->state && walk_refs(x, d, r->state, a, na, 1, "the state")) goto out;
    for (int i = qs->first; i >= 0; i = d->nodes[i].next) {
        char where[128];
        snprintf(where, sizeof where, "question \"%.60s\"", d->nodes[i].key);
        pn_json_node *in = pn_json_get(d, &d->nodes[i], "instructions");
        pn_json_node *cr = pn_json_get(d, &d->nodes[i], "criteria");
        if ((in && walk_refs(x, d, in, a, na, 0, where)) || (cr && walk_refs(x, d, cr, a, na, 0, where)))
            goto out;
    }
    for (int k = 0; k < na; k++)
        if (!a[k].used) { dq_refuse(x, 400, "asset \"%.60s\" is referenced nowhere", a[k].ref); goto out; }
    /* a state that is one picture and nothing else is no state at all: the
     * reference's state None with its images */
    if (r->state && r->state->kind == PNJ_STR)
        for (int k = 0; k < na; k++)
            if (!strcmp(r->state->v.str, a[k].ref)) r->state = NULL;
    rc = 0;
out:
    free(a);
    return rc;
}

/* ------------------------------------------------------------- request -- */

pn_decide *pn_decide_new(const char *body, size_t len, const pn_decide_opts *o,
                         int *status, char *why, size_t why_n) {
    pn_decide *r = calloc(1, sizeof *r);
    if (!r) pn_die("out of memory");
    dq_ctx x = { o, r, status, why, why_n };
    *status = 0;
    r->recipe = o->recipe == 2 || o->recipe == 3 ? o->recipe : 1;
    r->t0 = pn_time_ms();
    /* the request rules: strict JSON, and room for TypeSafe's 64 levels
     * inside the four the body itself takes (root, questions, a question,
     * its criteria) */
    if (pn_json_check(body, len, DQ_MAX_DEPTH + 4, why, why_n)) { *status = 400; goto bad; }
    char *src = malloc(pn_size_add(len, 1, "decide request"));
    if (!src) pn_die("out of memory");
    memcpy(src, body, len);
    src[len] = 0;
    pn_json_doc *d = &r->d;
    if (pn_json_parse(d, src, 1) < 0 || !pn_json_root(d)) {
        dq_refuse(&x, 400, "invalid JSON: %s", d->err ? d->err : "empty");
        goto bad;
    }
    pn_json_node *root = pn_json_root(d);
    if (root->kind != PNJ_OBJ) { dq_refuse(&x, 422, "the body must be an object"); goto bad; }
    if (no_duplicates(&x, d, root)) goto bad;

    pn_json_node *model = pn_json_get(d, root, "model");
    if (model && model->kind != PNJ_STR) { dq_refuse(&x, 422, "model must be a string"); goto bad; }
    r->state = pn_json_get(d, root, "state");
    if (!r->state && !o->n_images) { dq_refuse(&x, 422, "state is required: a string, an object or an array"); goto bad; }
    if (r->state && dq_entry_ok(&x, d, r->state, NULL, "state")) goto bad;

    pn_json_node *qs = pn_json_get(d, root, "questions");
    if (!qs || qs->kind != PNJ_OBJ || !qs->count) {
        dq_refuse(&x, 422, "questions must be an object of named questions, at least one");
        goto bad;
    }
    if (o->n_images > DQ_MAX_IMAGES) { dq_refuse(&x, 413, "more than %d pictures", DQ_MAX_IMAGES); goto bad; }
    for (int i = 0; i < o->n_images; i++) r->img[r->ni++].path = o->images[i];
    pn_json_node *as = pn_json_get(d, root, "assets");
    /* recipe 2's model reads text alone */
    if (r->recipe == 2 && (o->n_images || (as && (as->kind != PNJ_OBJ || as->count)))) {
        dq_refuse(&x, 422, "this model reads text only: send the state without assets");
        goto bad;
    }
    if (as && assets(&x, d, as, qs)) goto bad;
    /* the command line's asset files */
    for (int i = 0; i < r->ni; i++)
        if (r->img[i].asset && pn_json_get(d, r->img[i].asset, "path"))
            r->img[i].path = pn_json_get(d, r->img[i].asset, "path")->v.str;

    if (r->state) {
        if (r->state->kind == PNJ_STR) pn_str_puts(&r->state_text, r->state->v.str);
        else if (r->recipe == 2) render(&r->state_text, d, r->state, 0);
        else pn_dumps_indent(&r->state_text, d, r->state, 2, 0);
    }
    if (r->recipe == 3) {
        if (dset_request(&x, d, qs)) goto bad;
        return r;
    }
    r->q = calloc((size_t)qs->count, sizeof *r->q);
    if (!r->q) pn_die("out of memory");
    for (int k = qs->first; k >= 0; k = d->nodes[k].next) {
        dq *q = &r->q[r->nq++];
        q->name = d->nodes[k].key;
        q->q = &d->nodes[k];
        if (q->q->kind != PNJ_OBJ) { dq_refuse(&x, 422, "question \"%s\" must be an object", q->name); goto bad; }
        if (question(&x, d, q)) goto bad;
    }
    return r;
bad:
    pn_decide_free(r);
    return NULL;
}

void pn_decide_free(pn_decide *r) {
    if (!r) return;
    dset_free(r->set);
    for (int i = 0; r->q && i < r->nq; i++) {
        free(r->q[i].ids); free(r->q[i].start); free(r->q[i].p); pn_str_free(&r->q[i].text);
        for (int k = 0; r->q[i].opt && k < r->q[i].n; k++) pn_str_free(&r->q[i].opt[k]);
        free(r->q[i].opt);
    }
    free(r->q);
    pn_str_free(&r->state_text);
    pn_json_free(&r->d);
    free(r);
}

int pn_decide_images(const pn_decide *r) { return r->ni; }
int pn_decide_questions(const pn_decide *r) { return r->nq; }

void pn_decide_image(const pn_decide *r, int i, const char **path, char **url) {
    *path = r->img[i].path;
    *url = NULL;
    if (*path) return;
    const pn_json_node *a = r->img[i].asset;
    const char *fmt = pn_json_get((pn_json_doc *)&r->d, (pn_json_node *)a, "format")->v.str;
    const char *b64 = pn_json_get((pn_json_doc *)&r->d, (pn_json_node *)a, "data_base64")->v.str;
    const char *mime = !strcmp(fmt, "png") ? "image/png" : "image/jpeg";
    size_t n = pn_size_add(strlen(b64), 32, "decide picture");
    *url = pn_alloc(n);
    snprintf(*url, n, "data:%s;base64,%s", mime, b64);
}

/* prefix_text: no system turn, the pictures at the head of the user turn,
 * then the state and QUESTION:, or with no state the question at once */
static void prefix(const pn_decide *r, const char *mark, pn_str *s) {
    pn_str_puts(s, "<|im_start|>user\n");
    for (int i = 0; i < r->ni; i++) pn_str_puts(s, mark);
    if (r->state) {
        pn_str_put(s, r->state_text.p ? r->state_text.p : "", r->state_text.n);
        pn_str_puts(s, "\n\n\nQUESTION:\n");
    }
}

/* Recipe 2 written out, each mark by the name encode.py gives it: <state>
 * and the state, then <q>, the instructions, an <opt> ... </opt> per option
 * and <decide>. The marks are tokens inserted by id; here they are only
 * names, for the template check to read. */
static void marked_prompt(const pn_decide *r, int i, pn_str *s) {
    pn_str_puts(s, "<state>");
    pn_str_put(s, r->state_text.p ? r->state_text.p : "", r->state_text.n);
    if (i < 0) return;
    const dq *q = &r->q[i];
    pn_str_puts(s, "<q>");
    pn_str_put(s, q->text.p ? q->text.p : "", q->text.n);
    for (int k = 0; k < q->n; k++) {
        pn_str_puts(s, "<opt>");
        pn_str_put(s, q->opt[k].p ? q->opt[k].p : "", q->opt[k].n);
        pn_str_puts(s, "</opt>");
    }
    pn_str_puts(s, "<decide>");
}

void pn_decide_prompt(const pn_decide *r, int i, const char *mark, pn_str *out) {
    if (r->recipe == 3) { dset_prompt(r, i, mark, out); return; }
    if (r->recipe == 2) { marked_prompt(r, i, out); return; }
    prefix(r, mark, out);
    if (i >= 0) pn_str_puts(out, r->q[i].text.p);
}

/* One token, or a run of an encoding, into t[0..cap): *n always counts what
 * would be there, so a caller sees an overflow as *n > cap. */
static void put_id(int32_t *t, int *n, int cap, int32_t id) {
    if (*n < cap) t[*n] = id;
    (*n)++;
}
static void put_text_ids(pn_model *m, int32_t *t, int *n, int cap, const char *s, int most) {
    int room = *n < cap ? cap - *n : 0;
    int k = pn_tok_encode(m->tok, s ? s : "", -1, t + (*n < cap ? *n : 0), room < most ? room : most);
    *n += k < most ? k : most;
}

int pn_decide_branch(const pn_decide *r, pn_model *m, int i, int32_t *t, int cap, int *ends) {
    const dq *q = &r->q[i];
    int n = 0;
    put_id(t, &n, cap, m->dec.mark[DECIDE_MARK_Q]);
    put_text_ids(m, t, &n, cap, q->text.p, cap);
    for (int k = 0; k < q->n; k++) {
        put_id(t, &n, cap, m->dec.mark[DECIDE_MARK_OPT]);
        /* the first opt_tokens of the option's own encoding: encode.py's
         * self.text(o)[:128] */
        put_text_ids(m, t, &n, cap, q->opt[k].p, (int)m->dec.opt_tokens);
        if (ends) ends[k] = n;
        put_id(t, &n, cap, m->dec.mark[DECIDE_MARK_END_OPT]);
    }
    if (ends) ends[q->n] = n;
    put_id(t, &n, cap, m->dec.mark[DECIDE_MARK_DECIDE]);
    return n;
}

int pn_decide_trunk(pn_decide *r, pn_model *m, const pn_image_embeds *e, int32_t *toks,
                    int cap, uint32_t *at, int *held, char *why, size_t why_n) {
    r->model = m->hdr.name;
    if (r->recipe == 3) {
        *held = 0;
        return dset_trunk(r, m, e, cap, at, why, why_n);
    }
    if (r->recipe == 2) {
        /* the BOS, <state> and the state, which every question branches
         * from, one question or many */
        int n = 0;
        put_id(toks, &n, cap, m->bos_id);
        put_id(toks, &n, cap, m->dec.mark[DECIDE_MARK_STATE]);
        put_text_ids(m, toks, &n, cap, r->state_text.p, cap);
        /* encode.py keeps the first max_state tokens of a state and drops
         * the rest; an answer from part of the state is not one anybody
         * asked for, so this refuses instead */
        if (n - 2 > (int)m->dec.max_state) {
            snprintf(why, why_n, "max_tokens_exceeded: the state is %d tokens, and this model "
                     "reads %u", n - 2, m->dec.max_state);
            return -1;
        }
        if (n >= cap) {
            snprintf(why, why_n, "max_tokens_exceeded: the state is %d tokens, the context %d", n, cap - 1);
            return -1;
        }
        *held = n;
        r->tokens = n;
        return n;
    }
    /* the prompt above is recipe 1, recipe 2 having returned; pn_model_load
     * refuses a file of any other */
    char *mark = r->ni ? pn_image_marker(m) : NULL;
    if (r->ni && !mark) { snprintf(why, why_n, "%s takes text only", m->hdr.name); return -1; }
    pn_str s = {0};
    prefix(r, mark ? mark : "", &s);
    free(mark);
    if (r->nq == 1) pn_str_puts(&s, r->q[0].text.p);
    /* pn_tok_encode counts past cap without writing there */
    int n = pn_tok_encode(m->tok, s.p, m->bos_id, toks, cap);
    pn_str_free(&s);
    if (n >= cap) {
        snprintf(why, why_n, "max_tokens_exceeded: the state is %d tokens, the context %d", n, cap - 1);
        return -1;
    }
    if (r->ni) {
        const char *bad = "";
        n = pn_image_expand(m, toks, n, cap - 1, e, r->ni, at, &bad);
        if (n < 0) { snprintf(why, why_n, "max_tokens_exceeded: %s", bad); return -1; }
    }
    *held = r->nq == 1 ? n - 1 : n;
    r->tokens = n;
    return n;
}

/* Each option's best form at the slot, then a softmax over the options, in
 * double: the gap between a sure answer's options runs to tens of nats. */
static void readout(dq *q, const float *lg) {
    double best = -INFINITY;
    for (int i = 0; i < q->n; i++) {
        double s = -INFINITY;
        for (int j = q->start[i]; j < q->start[i + 1]; j++) if (lg[j] > s) s = lg[j];
        q->p[i] = s;
        if (s > best) best = s;
    }
    double z = 0;
    for (int i = 0; i < q->n; i++) z += (q->p[i] = pn_exp(q->p[i] - best));
    for (int i = 0; i < q->n; i++) q->p[i] /= z;
}

/* The scores of a question's options, softmaxed in double. */
static void softmax(dq *q, const double *s) {
    double best = -INFINITY, z = 0;
    for (int i = 0; i < q->n; i++) if (s[i] > best) best = s[i];
    for (int i = 0; i < q->n; i++) z += (q->p[i] = pn_exp(s[i] - best));
    for (int i = 0; i < q->n; i++) q->p[i] /= z;
}

/* Recipe 2: each question from the state's end, a chunk at a time, every
 * row of every chunk kept, and the final-normed rows at each </opt> and at
 * <decide> put through the pointer head. Keeping a chunk's rows costs its
 * last layer for each of them, where cutting the question at the marks
 * would read every weight once per option (README, "K2-Type-0.9B"). */
static int finish_marked(pn_decide *r, pn_ctx *c, int n, const pn_snap *snap, char *why, size_t why_n) {
    pn_model *m = c->m;
    size_t H = m->hidden;
    int cap = (int)c->max_ctx + 1, rc = 0;
    int32_t *tail = pn_alloc(pn_size_mul((size_t)cap, sizeof(int32_t), "decide"));
    int *ends = pn_alloc(pn_size_mul(DQ_MAX_OPTIONS + 1, sizeof(int), "decide"));
    float *rows = pn_alloc(pn_size_mul(pn_size_mul(DQ_MAX_OPTIONS + 1, H, "decide"), sizeof(float), "decide"));
    double *sc = pn_alloc(pn_size_mul(DQ_MAX_OPTIONS, sizeof(double), "decide"));
    for (int i = 0; i < r->nq; i++) {
        dq *q = &r->q[i];
        int nt = pn_decide_branch(r, m, i, tail, cap, ends);
        if (nt > (int)c->max_ctx - n) {
            snprintf(why, why_n, "max_tokens_exceeded: question \"%.60s\" is %d tokens past a "
                     "%d-token state, the context is %u", q->name, nt, n, c->max_ctx);
            rc = -1;
            break;
        }
        if ((int)c->pos != n) pn_snap_restore(c, snap);
        int j = 0;
        for (int done = 0; done < nt;) {
            int T = nt - done < (int)c->chunk ? nt - done : (int)c->chunk;
            const float *xn = pn_forward_hidden(c, tail + done, (uint32_t)T, (uint32_t)T);
            for (; j <= q->n && ends[j] < done + T; j++)
                memcpy(rows + (size_t)j * H, xn + (size_t)(ends[j] - done) * H, H * sizeof(float));
            done += T;
        }
        pn_decide_scores(c, rows, (uint32_t)q->n, sc);
        softmax(q, sc);
        r->tokens += nt;
    }
    free(tail); free(ends); free(rows); free(sc);
    r->ms = pn_time_ms() - r->t0;
    return rc;
}

int pn_decide_finish(pn_decide *r, pn_ctx *c, const int32_t *toks, int n, const pn_snap *snap,
                     char *why, size_t why_n) {
    if (r->recipe == 3) return dset_finish(r, c, why, why_n);
    if (r->recipe == 2) return finish_marked(r, c, n, snap, why, why_n);
    pn_model *m = c->m;
    int cap = (int)c->max_ctx + 1;
    int32_t *tail = r->nq > 1 ? pn_alloc(pn_size_mul((size_t)cap, sizeof(int32_t), "decide")) : NULL;
    float *lg = pn_alloc(pn_size_mul((size_t)2 * DQ_MAX_OPTIONS + 8, sizeof(float), "decide"));
    int rc = 0;
    for (int i = 0; i < r->nq; i++) {
        dq *q = &r->q[i];
        uint32_t rows = (uint32_t)q->start[q->n];
        if (r->nq == 1) {
            pn_forward_rows(c, toks + n - 1, 1, q->ids, rows, lg);
        } else {
            int nt = pn_tok_encode(m->tok, q->text.p, -1, tail, cap);
            if (nt < 1 || nt > (int)c->max_ctx - n) {
                snprintf(why, why_n, "max_tokens_exceeded: question \"%.60s\" is %d tokens past a "
                         "%d-token state, the context is %u", q->name, nt, n, c->max_ctx);
                rc = -1;
                break;
            }
            if ((int)c->pos != n) pn_snap_restore(c, snap);
            pn_forward_rows(c, tail, (uint32_t)nt, q->ids, rows, lg);
            r->tokens += nt;
        }
        readout(q, lg);
    }
    free(tail); free(lg);
    return rc;
}

/* ------------------------------------------------------------ answers -- */

void dq_put_num(pn_str *s, double v) {
    pn_str t = {0};
    pn_dumps_num(&t, v);
    pn_str_puts(s, t.p);
    pn_str_free(&t);
}

/* The first highest option, as Python's max(range(n), key=p.__getitem__)
 * picks it. */
static int best_of(const dq *q) {
    int b = 0;
    for (int i = 1; i < q->n; i++) if (q->p[i] > q->p[b]) b = i;
    return b;
}

/* A value as json.dumps writes it, without the space after each ',' and
 * ':' (outside strings), so the whole answer is one compact spelling. */
static void put_compact(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    pn_str t = {0};
    pn_dumps(&t, d, v);
    int in = 0;
    for (size_t i = 0; i < t.n; i++) {
        char c = t.p[i];
        if (in) {
            if (c == '\\' && i + 1 < t.n) { pn_str_put(s, t.p + i, 2); i++; continue; }
            if (c == '"') in = 0;
        } else if (c == '"') in = 1;
        else if (c == ' ' && i && (t.p[i - 1] == ',' || t.p[i - 1] == ':')) continue;
        pn_str_put(s, &c, 1);
    }
    pn_str_free(&t);
}

/* A score's expected level, summed in api.py's order. Each step is an fma,
 * written out: as e += k * p, gcc kept the products and the sums apart and
 * clang fused them, and the Linux build and the .exe differed in the last
 * bit on 3 of the 1734 numbers d1-3b gave for 115 requests, every one of
 * them a score (README, the Windows build). */
static double expected(const dq *q) {
    double e = 0;
    for (int k = 0; k < q->n; k++) e = fma((double)k, q->p[k], e);
    return e;
}

/* api.py's answer(), key for key and in its order: a noul's P(yes); a
 * choice's pick, its probability as the confidence, and every option's; a
 * score's expected level, the top level's probability as the confidence,
 * every level's, and the levels themselves as the legend. */
static void answer(pn_str *s, pn_json_doc *d, const dq *q) {
    pn_json_node *cr = q->crit;
    if (q->kind == DQ_NOUL) {
        pn_str_puts(s, "{\"type\":\"noul\",\"noul\":");
        dq_put_num(s, q->p[0]);
        pn_str_puts(s, "}");
        return;
    }
    int b = best_of(q), i = 0;
    if (q->kind == DQ_CHOICE) {
        pn_str_puts(s, "{\"type\":\"choice\",\"choice\":");
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++)
            if (i == b) pn_dumps_str(s, d->nodes[k].key);
        pn_str_puts(s, ",\"confidence\":");
        dq_put_num(s, q->p[b]);
        pn_str_puts(s, ",\"probabilities\":{");
        i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            if (i) pn_str_puts(s, ",");
            pn_dumps_str(s, d->nodes[k].key);
            pn_str_puts(s, ":");
            dq_put_num(s, q->p[i]);
        }
        pn_str_puts(s, "}}");
        return;
    }
    pn_str_puts(s, "{\"type\":\"score\",\"score\":");
    dq_put_num(s, expected(q));
    pn_str_puts(s, ",\"confidence\":");
    dq_put_num(s, q->p[b]);
    pn_str_puts(s, ",\"probabilities\":{");
    for (int k = 0; k < q->n; k++) {
        char key[16];
        snprintf(key, sizeof key, "%s\"%d\":", k ? "," : "", k);
        pn_str_puts(s, key);
        dq_put_num(s, q->p[k]);
    }
    pn_str_puts(s, "},\"legend\":{");
    for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
        char key[16];
        snprintf(key, sizeof key, "%s\"%d\":", i ? "," : "", i);
        pn_str_puts(s, key);
        put_compact(s, d, &d->nodes[k]);
    }
    pn_str_puts(s, "}}");
}

/* Python's round(v, 4), then the float as json.dumps writes it: the C
 * library's %.4f rounds the exact binary value, as round() does. */
static void put_r4(pn_str *s, double v) {
    char b[64];
    snprintf(b, sizeof b, "%.4f", v);
    dq_put_num(s, strtod(b, NULL));
}

/* serve.py's answer(), key for key and in its order: a noul's P(true); a
 * choice's pick, how far its top probability sits from an even spread
 * ((max - 1/K) / (1 - 1/K)), and every option's; a score's expected level,
 * the levels as its legend, every level's probability, and one less the mean
 * distance from the likeliest level over the widest it could be. Every
 * number to four places. */
static double sum_i_p(const dq *q, int mode) {
    double e = 0;               /* in fmas, as expected() is and for its reason */
    for (int i = 0; i < q->n; i++) e = fma(q->p[i], (double)(mode < 0 ? i : abs(i - mode)), e);
    return e;
}

static void answer_marked(pn_str *s, pn_json_doc *d, const dq *q) {
    int b = best_of(q);
    if (q->kind == DQ_NOUL) {
        pn_str_puts(s, "{\"type\":\"noul\",\"noul\":");
        put_r4(s, q->p[1]);
        pn_str_puts(s, "}");
    } else if (q->kind == DQ_CHOICE) {
        int i = 0;
        pn_str_puts(s, "{\"type\":\"choice\",\"choice\":");
        for (int k = q->crit->first; k >= 0; k = d->nodes[k].next, i++)
            if (i == b) pn_dumps_str(s, d->nodes[k].key);
        pn_str_puts(s, ",\"confidence\":");
        put_r4(s, q->n == 1 ? 1.0 : (q->p[b] - 1.0 / q->n) / (1 - 1.0 / q->n));
        pn_str_puts(s, ",\"probabilities\":{");
        i = 0;
        for (int k = q->crit->first; k >= 0; k = d->nodes[k].next, i++) {
            if (i) pn_str_puts(s, ",");
            pn_dumps_str(s, d->nodes[k].key);
            pn_str_puts(s, ":");
            put_r4(s, q->p[i]);
        }
        pn_str_puts(s, "}}");
    } else {
        char key[16];
        pn_str_puts(s, "{\"type\":\"score\",\"score\":");
        put_r4(s, sum_i_p(q, -1));
        pn_str_puts(s, ",\"legend\":{");
        for (int k = 0; k < q->n; k++) {
            snprintf(key, sizeof key, "%s\"%d\":", k ? "," : "", k);
            pn_str_puts(s, key);
            pn_dumps_str(s, q->opt[k].p ? q->opt[k].p : "");
        }
        pn_str_puts(s, "},\"probabilities\":{");
        for (int k = 0; k < q->n; k++) {
            snprintf(key, sizeof key, "%s\"%d\":", k ? "," : "", k);
            pn_str_puts(s, key);
            put_r4(s, q->p[k]);
        }
        pn_str_puts(s, "},\"confidence\":");
        put_r4(s, 1.0 - sum_i_p(q, b) / (q->n - 1));
        pn_str_puts(s, "}");
    }
}

/* serve.py's response: {"answers", "model", "input_tokens", "latency_ms"} */
static void answer_all_marked(const pn_decide *r, pn_str *out) {
    pn_json_doc *d = (pn_json_doc *)&r->d;
    pn_str_puts(out, "{\"answers\":{");
    for (int i = 0; i < r->nq; i++) {
        if (i) pn_str_puts(out, ",");
        pn_dumps_str(out, r->q[i].name);
        pn_str_puts(out, ":");
        answer_marked(out, d, &r->q[i]);
    }
    pn_str_puts(out, "},\"model\":");
    pn_dumps_str(out, r->model ? r->model : "");
    char u[64];
    snprintf(u, sizeof u, ",\"input_tokens\":%d,\"latency_ms\":", r->tokens);
    pn_str_puts(out, u);
    snprintf(u, sizeof u, "%.1f", r->ms);
    dq_put_num(out, strtod(u, NULL));
    pn_str_puts(out, "}");
}

/* ------------------------------------------------------------ pictures -- */

#define DQ_MAX_PIXELS (1024u * 1024u)   /* d1-3B's runner.py VISION_MAX_PIXELS */

int pn_decide_cap_size(uint32_t w, uint32_t h, uint32_t most, uint32_t *ow, uint32_t *oh) {
    uint64_t area = (uint64_t)w * h;
    if (area <= most) return 0;
    /* Python: math.sqrt(max_pixels / (w * h)), an int over an int divided
     * to the nearest double, which C's division of the two exact doubles
     * also gives; then int(w * scale), truncated */
    double scale = sqrt((double)most / (double)area);
    double nw = (double)w * scale, nh = (double)h * scale;
    *ow = nw < 1 ? 1 : (uint32_t)nw;
    *oh = nh < 1 ? 1 : (uint32_t)nh;
    return 1;
}

void pn_decide_cap_picture(const pn_model *m, uint8_t **rgb, uint32_t *w, uint32_t *h) {
    uint32_t ow, oh, most = m->dec.recipe == 3 ? m->dec.max_pixels : DQ_MAX_PIXELS;
    if (pn_model_kind(m) != PN_KIND_DECIDE || !pn_decide_cap_size(*w, *h, most, &ow, &oh)) return;
    uint8_t *out = pn_alloc(pn_size_mul(pn_size_mul(ow, oh, "a picture"), 3, "a picture"));
    pn_image_resize(*rgb, *w, *h, out, ow, oh);   /* Pillow's BICUBIC (core/resize.c) */
    free(*rgb);
    *rgb = out;
    *w = ow;
    *h = oh;
}

/* system_one's return value: {"answers", "usage"}, nothing else. */
void pn_decide_answer(const pn_decide *r, pn_str *out) {
    if (r->recipe == 3) { dset_answer(r, out); return; }
    if (r->recipe == 2) { answer_all_marked(r, out); return; }
    pn_json_doc *d = (pn_json_doc *)&r->d;
    pn_str_puts(out, "{\"answers\":{");
    for (int i = 0; i < r->nq; i++) {
        if (i) pn_str_puts(out, ",");
        pn_dumps_str(out, r->q[i].name);
        pn_str_puts(out, ":");
        answer(out, d, &r->q[i]);
    }
    char u[96];
    snprintf(u, sizeof u, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}", r->tokens);
    pn_str_puts(out, u);
}

int pn_decide_get(const pn_decide *r, const char *name, pn_str *out) {
    if (r->recipe == 3) return dset_get(r, name, out);
    for (int i = 0; i < r->nq; i++) {
        const dq *q = &r->q[i];
        if (strcmp(q->name, name)) continue;
        if (r->recipe == 2 && q->kind == DQ_NOUL) { put_r4(out, q->p[1]); return 0; }
        if (r->recipe == 2 && q->kind == DQ_SCORE) { put_r4(out, sum_i_p(q, -1)); return 0; }
        if (q->kind == DQ_NOUL) { dq_put_num(out, q->p[0]); return 0; }
        if (q->kind == DQ_SCORE) { dq_put_num(out, expected(q)); return 0; }
        int b = best_of(q), j = 0;
        for (int k = q->crit->first; k >= 0; k = r->d.nodes[k].next, j++)
            if (j == b) pn_str_puts(out, r->d.nodes[k].key);
        return 0;
    }
    return -1;
}
