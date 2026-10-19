/* Decisions: a state and named questions in, a distribution over each
 * question's options out, and not one token generated.
 *
 * This is Liquid AI's d1 recipe (the prompt.py, runner.py and api.py that
 * ship with LiquidAI/d1-3B), which is LFM2.5-VL-3B post-trained to answer
 * in one forward pass. A decision is:
 *
 *   1. a prompt: the BOS, a user turn holding the pictures' markers, the
 *      state, "QUESTION:", the question with each option behind a code that
 *      is one token, a "Reply with ... only." line, and the assistant header;
 *   2. one forward to the slot after the header;
 *   3. the logits there of each option's tokens. An option scores its best
 *      form (yes, Yes, YES; "A" and " A"), and a softmax over the options is
 *      the answer. log-softmax over the vocabulary first, as the reference
 *      does, would subtract the same constant from every option, so the
 *      lm_head runs for those few rows and no others (pn_forward_rows).
 *
 * Several questions over one state share the state: it is prefilled once,
 * the context snapshotted, and each question runs from the snapshot. That
 * is the reference's trunk and branches, and like the reference it encodes
 * the state and each question apart when there are several, and the whole
 * prompt at once when there is one.
 *
 * The state is written as the reference writes it: a string as it is, any
 * other JSON value through json.dumps(indent=2, ensure_ascii=False). The
 * model was tuned on those bytes, so the bar is Python's spelling, key order
 * and all (pn_dumps_indent, core/chat_tools.c). */
#include "decide.h"
#include "unicode.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DQ_NOUL, DQ_CHOICE, DQ_SCORE };

typedef struct {
    const char *name;
    pn_json_node *q;
    int kind, n;              /* n options: 2 for a noul */
    int32_t *ids;             /* every option's token forms, back to back */
    int *start;               /* option i's are ids[start[i] .. start[i + 1]) */
    pn_str suffix;            /* the question, up to the answer slot */
    double *p;
} dq;

/* The id `s` encodes to when it is exactly one token, else -1. */
static int32_t one_token(pn_tokenizer *t, const char *s) {
    int32_t id[4];
    return pn_tok_encode(t, s, -1, id, 4) == 1 ? id[0] : -1;
}

/* Python's truthiness of a JSON value, which `desc or label` and
 * `if q.criteria` turn on. */
static int truthy(const pn_json_node *v) {
    if (!v) return 0;
    switch (v->kind) {
    case PNJ_NULL: return 0;
    case PNJ_BOOL: return v->v.bool_;
    case PNJ_NUM:  return v->v.num != 0;
    case PNJ_STR:  return v->v.str[0] != 0;
    default:       return v->first >= 0;
    }
}

/* ------------------------------------------------------------ codes -- */

/* The aliases' fallback pool, in the reference's order: A..Z, 00..99, a..z,
 * #0..#199, then AA..ZZ. Where a tokenizer splits digits the later entries
 * are two tokens and are skipped. */
static int pool_entry(int i, char *buf) {
    if (i < 26)  { snprintf(buf, 8, "%c", 'A' + i); return 1; }
    i -= 26;
    if (i < 100) { snprintf(buf, 8, "%02d", i); return 1; }
    i -= 100;
    if (i < 26)  { snprintf(buf, 8, "%c", 'a' + i); return 1; }
    i -= 26;
    if (i < 200) { snprintf(buf, 8, "#%d", i); return 1; }
    i -= 200;
    if (i < 676) { snprintf(buf, 8, "%c%c", 'A' + i / 26, 'A' + i % 26); return 1; }
    return 0;
}

/* One UTF-8 code point at *p, advancing it; 0 at the end. */
static uint32_t next_cp(const unsigned char **p) {
    const unsigned char *s = *p;
    if (!*s) return 0;
    uint32_t c = *s++;
    int extra = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
    if (extra) c &= 0x3f >> extra;
    for (; extra && (*s & 0xc0) == 0x80; extra--) c = (c << 6) | (*s++ & 0x3f);
    *p = s;
    return c;
}

/* option_codes: the labels themselves when every one, stripped, is a single
 * letter (str.isalpha, so any script's); else A..Z up to 26 options; else
 * 00, 01, ... Each code is then made one token and distinct (aliases): a
 * code the tokenizer splits, or one already taken, gives way to the first
 * free entry of the pool. codes[i] holds up to 15 bytes. */
static int choice_codes(pn_tokenizer *t, pn_json_doc *d, pn_json_node *crit, int n,
                        char (*codes)[16], int32_t *tid, char *why, size_t why_n) {
    int native = 1, i = 0;
    for (int k = crit->first; k >= 0 && native; k = d->nodes[k].next, i++) {
        /* str(label).strip(), then one code point that is a letter */
        const unsigned char *s = (const unsigned char *)d->nodes[k].key, *b = s, *e = s;
        for (const unsigned char *p = s, *at = s; ; at = p) {
            uint32_t cp = next_cp(&p);
            if (!cp) break;
            if (pnu_is_space(cp)) { if (b == at) b = p; }
            else e = p;
        }
        const unsigned char *p = b;
        uint32_t cp = b < e ? next_cp(&p) : 0;
        if (!cp || p != e || pnu_class(cp) != PNU_L || e - b > 15) { native = 0; break; }
        memcpy(codes[i], b, (size_t)(e - b));
        codes[i][e - b] = 0;
    }
    for (i = 0; i < n; i++) {
        if (!native) {
            if (n <= 26) snprintf(codes[i], 16, "%c", 'A' + i);
            else snprintf(codes[i], 16, "%02d", i);
        }
        int32_t id = one_token(t, codes[i]);
        for (int j = 0; id >= 0 && j < i; j++) if (tid[j] == id) id = -1;
        for (int p = 0; id < 0; p++) {
            char buf[16];
            if (!pool_entry(p, buf)) {
                snprintf(why, why_n, "no single-token code left for %d options", n);
                return -1;
            }
            id = one_token(t, buf);
            for (int j = 0; id >= 0 && j < i; j++) if (tid[j] == id) id = -1;
            if (id >= 0) memcpy(codes[i], buf, sizeof buf);
        }
        tid[i] = id;
    }
    return 0;
}

/* --------------------------------------------------------- questions -- */

/* _ids: the forms that are one token, each once, appended to q's list. */
static int add_forms(dq *q, pn_tokenizer *t, const char *const *forms, int nf, int *have) {
    int got = 0, from = *have;
    for (int f = 0; f < nf; f++) {
        int32_t id = one_token(t, forms[f]);
        if (id < 0) continue;
        int seen = 0;
        for (int j = from; j < *have; j++) seen |= q->ids[j] == id;
        if (seen) continue;
        q->ids[(*have)++] = id;
        got++;
    }
    return got;
}

static int question(pn_model *m, pn_json_doc *d, dq *q, char *why, size_t why_n) {
    pn_tokenizer *t = m->tok;
    pn_json_node *ty = pn_json_get(d, q->q, "type");
    pn_json_node *in = pn_json_get(d, q->q, "instructions");
    pn_json_node *cr = pn_json_get(d, q->q, "criteria");
    const char *type = ty && ty->kind == PNJ_STR ? ty->v.str : "choice";
    q->kind = !strcmp(type, "noul") ? DQ_NOUL : !strcmp(type, "score") ? DQ_SCORE : DQ_CHOICE;
    if (!in) { snprintf(why, why_n, "question \"%s\" has no instructions", q->name); return -1; }
    if (q->kind == DQ_CHOICE && (!cr || cr->kind != PNJ_OBJ || cr->first < 0)) {
        snprintf(why, why_n, "choice \"%s\" needs criteria: {name: description}", q->name);
        return -1;
    }
    if (q->kind == DQ_SCORE && (!cr || cr->kind != PNJ_ARR || cr->first < 0)) {
        snprintf(why, why_n, "score \"%s\" needs criteria: a list of levels", q->name);
        return -1;
    }
    q->n = q->kind == DQ_NOUL ? 2 : cr->count;
    q->ids = pn_alloc((size_t)q->n * 2 * sizeof(int32_t) + 8 * sizeof(int32_t));
    q->start = pn_alloc((size_t)(q->n + 1) * sizeof(int));
    q->p = pn_alloc((size_t)q->n * sizeof(double));
    pn_str *s = &q->suffix;
    pn_pystr(s, d, in);
    int have = 0;
    if (q->kind == DQ_NOUL) {
        static const char *const yes[] = { "yes", "Yes", "YES" }, *const no[] = { "no", "No", "NO" };
        q->start[0] = 0;
        int a = add_forms(q, t, yes, 3, &have);
        q->start[1] = have;
        int b = add_forms(q, t, no, 3, &have);
        q->start[2] = have;
        if (!a || !b) { snprintf(why, why_n, "the tokenizer has no single-token yes or no"); return -1; }
        if (truthy(cr)) {
            pn_json_node *y = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "true") : NULL;
            pn_json_node *f = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "false") : NULL;
            pn_str_puts(s, "\nYes: ");
            if (y) pn_pystr(s, d, y); else pn_str_puts(s, "None");
            pn_str_puts(s, "\nNo: ");
            if (f) pn_pystr(s, d, f); else pn_str_puts(s, "None");
        }
        pn_str_puts(s, "\n\nReply with yes or no only.");
    } else if (q->kind == DQ_SCORE) {
        pn_str_puts(s, "\n\n");
        int i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            char digit[16];
            snprintf(digit, sizeof digit, "%d", i);
            q->start[i] = have;
            int32_t id = one_token(t, digit);
            if (id < 0) {
                snprintf(why, why_n, "score \"%s\" has %d levels; the digits are one token "
                         "only for 2 to 10", q->name, q->n);
                return -1;
            }
            q->ids[have++] = id;
            if (i) pn_str_puts(s, "\n");
            pn_str_puts(s, digit);
            pn_str_puts(s, " ");
            pn_pystr(s, d, &d->nodes[k]);
        }
        q->start[q->n] = have;
        char tail[64];
        snprintf(tail, sizeof tail, "\n\nReply with a single digit 0-%d only.", q->n - 1);
        pn_str_puts(s, tail);
    } else {
        char (*codes)[16] = pn_alloc((size_t)q->n * sizeof *codes);
        int32_t *tid = pn_alloc((size_t)q->n * sizeof(int32_t));
        if (choice_codes(t, d, cr, q->n, codes, tid, why, why_n)) { free(codes); free(tid); return -1; }
        pn_str_puts(s, "\n\nOptions:\n");
        int i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            q->start[i] = have;
            q->ids[have++] = tid[i];
            char sp[20];
            snprintf(sp, sizeof sp, " %s", codes[i]);
            int32_t id = one_token(t, sp);
            if (id >= 0 && id != tid[i]) q->ids[have++] = id;
            if (i) pn_str_puts(s, "\n");
            pn_str_puts(s, codes[i]);
            pn_str_puts(s, " ");
            pn_json_node *desc = &d->nodes[k];
            if (truthy(desc)) pn_pystr(s, d, desc);
            else for (const char *c = desc->key; *c; c++) pn_str_put(s, *c == '_' ? " " : c, 1);
        }
        q->start[q->n] = have;
        pn_str_puts(s, "\n\nReply with the option code only.");
        free(codes); free(tid);
    }
    pn_str_puts(s, "<|im_end|>\n<|im_start|>assistant\n");
    return 0;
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
    for (int i = 0; i < q->n; i++) z += (q->p[i] = exp(q->p[i] - best));
    for (int i = 0; i < q->n; i++) q->p[i] /= z;
}

/* ------------------------------------------------------------ answers -- */

static void put_num(pn_str *s, double v) {
    char b[32];
    snprintf(b, sizeof b, "%.17g", v);
    pn_str_puts(s, b);
}

/* api.answer: a noul's P(yes); a choice's pick, its probability and all of
 * them by name; a score's expected level, the likeliest level's probability,
 * each level's, and the legend. */
static void answer(pn_str *s, pn_json_doc *d, const dq *q) {
    int best = 0;
    for (int i = 1; i < q->n; i++) if (q->p[i] > q->p[best]) best = i;
    pn_json_node *cr = pn_json_get(d, q->q, "criteria");
    if (q->kind == DQ_NOUL) {
        pn_str_puts(s, "{\"type\": \"noul\", \"noul\": ");
        put_num(s, q->p[0]);
        pn_str_puts(s, "}");
        return;
    }
    if (q->kind == DQ_CHOICE) {
        pn_str_puts(s, "{\"type\": \"choice\", \"choice\": ");
        int i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++)
            if (i == best) pn_dumps_str(s, d->nodes[k].key);
        pn_str_puts(s, ", \"confidence\": ");
        put_num(s, q->p[best]);
        pn_str_puts(s, ", \"probabilities\": {");
        i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            if (i) pn_str_puts(s, ", ");
            pn_dumps_str(s, d->nodes[k].key);
            pn_str_puts(s, ": ");
            put_num(s, q->p[i]);
        }
        pn_str_puts(s, "}}");
        return;
    }
    double e = 0;
    for (int i = 0; i < q->n; i++) e += i * q->p[i];
    pn_str_puts(s, "{\"type\": \"score\", \"score\": ");
    put_num(s, e);
    pn_str_puts(s, ", \"confidence\": ");
    put_num(s, q->p[best]);
    pn_str_puts(s, ", \"probabilities\": {");
    for (int i = 0; i < q->n; i++) {
        char k[16];
        snprintf(k, sizeof k, "%s\"%d\": ", i ? ", " : "", i);
        pn_str_puts(s, k);
        put_num(s, q->p[i]);
    }
    pn_str_puts(s, "}, \"legend\": {");
    int i = 0;
    for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
        char key[16];
        snprintf(key, sizeof key, "%s\"%d\": ", i ? ", " : "", i);
        pn_str_puts(s, key);
        pn_str t = {0};
        pn_pystr(&t, d, &d->nodes[k]);
        pn_dumps_str(s, t.p ? t.p : "");
        pn_str_free(&t);
    }
    pn_str_puts(s, "}}");
}

/* ------------------------------------------------------------ request -- */

#define DQ_MAX_IMAGES 16

static void put_ids(pn_str *s, const int32_t *a, int n, const int32_t *b, int nb) {
    char x[16];
    pn_str_puts(s, "[");
    for (int i = 0; i < n + nb; i++) {
        snprintf(x, sizeof x, "%s%d", i ? ", " : "", i < n ? a[i] : b[i - n]);
        pn_str_puts(s, x);
    }
    pn_str_puts(s, "]");
}

int pn_decide(pn_model *m, pn_ctx *c, pn_json_doc *d, pn_json_node *req, int want_ids,
              pn_str *out, char *why, size_t why_n) {
    pn_json_node *state = pn_json_get(d, req, "state");
    pn_json_node *qs = pn_json_get(d, req, "questions");
    pn_json_node *im = pn_json_get(d, req, "images");
    if (!qs || qs->kind != PNJ_OBJ || qs->first < 0) {
        snprintf(why, why_n, "questions: expected an object of named questions");
        return -1;
    }
    int nq = qs->count, ni = im && im->kind == PNJ_ARR ? im->count : 0, rc = -1;
    if (ni > DQ_MAX_IMAGES) { snprintf(why, why_n, "more than %d images", DQ_MAX_IMAGES); return -1; }
    if (ni && !pn_model_has_vision(m)) { snprintf(why, why_n, "%s takes text only", m->hdr.name); return -1; }
    dq *q = calloc((size_t)nq, sizeof *q);
    pn_image_embeds e[DQ_MAX_IMAGES];
    uint32_t at[DQ_MAX_IMAGES];
    int embedded = 0;
    pn_str prefix = {0};
    int cap = (int)c->max_ctx + 1;
    int32_t *pre = pn_alloc((size_t)cap * sizeof(int32_t));
    int32_t *tail = pn_alloc((size_t)cap * sizeof(int32_t));
    pn_snap *snap = NULL;
    int i = 0;
    for (int k = qs->first; k >= 0; k = d->nodes[k].next, i++) {
        q[i].name = d->nodes[k].key;
        q[i].q = &d->nodes[k];
        if (q[i].q->kind != PNJ_OBJ) { snprintf(why, why_n, "question \"%s\": expected an object", q[i].name); goto done; }
        if (question(m, d, &q[i], why, why_n)) goto done;
    }

    /* prefix_text: no system turn, the pictures at the head of the user turn,
     * then the state and QUESTION:, or with no state the question at once */
    pn_str_puts(&prefix, "<|im_start|>user\n");
    if (ni) {
        char *mark = pn_image_marker(m);
        for (int k = 0; k < ni; k++) pn_str_puts(&prefix, mark);
        free(mark);
    }
    if (state && state->kind != PNJ_NULL) {
        if (state->kind == PNJ_STR) pn_str_puts(&prefix, state->v.str);
        else pn_dumps_indent(&prefix, d, state, 2, 0);
        pn_str_puts(&prefix, "\n\n\nQUESTION:\n");
    }
    for (int k = 0; k < ni; k++, embedded++) {
        pn_json_node *src = pn_json_at(d, im, k);
        uint8_t *rgb; uint32_t w, h;
        if (!src || src->kind != PNJ_STR) { snprintf(why, why_n, "images[%d]: expected a path", k); goto done; }
        int bad = !strncmp(src->v.str, "data:", 5)
            ? pn_image_from_url(src->v.str, pn_image_max_pixels(m), &rgb, &w, &h, why, why_n)
            : pn_image_read(src->v.str, pn_image_max_pixels(m), &rgb, &w, &h, why, why_n);
        if (bad) goto done;
        pn_image img = { w, h, rgb };
        bad = pn_image_embed(m, &img, &e[k], why, why_n);
        free(rgb);
        if (bad) goto done;
    }

    /* One question: the whole prompt, encoded at once. Several: the prefix
     * once, then each question from its snapshot, encoded apart. */
    pn_str whole = {0};
    pn_str_puts(&whole, prefix.p);
    if (nq == 1) pn_str_puts(&whole, q[0].suffix.p);
    int n = pn_tok_encode(m->tok, whole.p, m->bos_id, pre, cap);
    pn_str_free(&whole);
    if (n > cap) { snprintf(why, why_n, "the prompt is %d tokens, the context is %u", n, c->max_ctx); goto done; }
    if (ni) {
        const char *bad = "";
        n = pn_image_expand(m, pre, n, cap, e, ni, at, &bad);
        if (n < 0) { snprintf(why, why_n, "%s", bad); goto done; }
    }
    pn_ctx_reset(c);
    for (int k = 0; k < ni; k++) pn_ctx_add_image(c, at[k], &e[k]);
    int total = n;
    if (nq > 1) {
        pn_prefill(c, pre, (uint32_t)n);
        snap = pn_snap_new(c, 1);
        pn_snap_take(snap, c);
    }
    pn_str_puts(out, "{\"answers\": {");
    pn_str ids = {0};
    for (i = 0; i < nq; i++) {
        float lg[64];
        float *l = q[i].start[q[i].n] <= 64 ? lg : pn_alloc((size_t)q[i].start[q[i].n] * sizeof(float));
        if (nq == 1) {
            pn_forward_rows(c, pre, (uint32_t)n, q[i].ids, (uint32_t)q[i].start[q[i].n], l);
            if (want_ids) put_ids(&ids, pre, n, NULL, 0);
        } else {
            int nt = pn_tok_encode(m->tok, q[i].suffix.p, -1, tail, cap);
            if (nt < 1 || n + nt > (int)c->max_ctx) {
                snprintf(why, why_n, "question \"%s\" is %d tokens past a %d-token state, the context is %u",
                         q[i].name, nt, n, c->max_ctx);
                if (l != lg) free(l);
                pn_str_free(&ids);
                goto done;
            }
            if (i) pn_snap_restore(c, snap);
            pn_forward_rows(c, tail, (uint32_t)nt, q[i].ids, (uint32_t)q[i].start[q[i].n], l);
            total += nt;
            if (want_ids) { if (i) pn_str_puts(&ids, ", "); put_ids(&ids, pre, n, tail, nt); }
        }
        readout(&q[i], l);
        if (l != lg) free(l);
        if (i) pn_str_puts(out, ", ");
        pn_dumps_str(out, q[i].name);
        pn_str_puts(out, ": ");
        answer(out, d, &q[i]);
    }
    char u[96];
    snprintf(u, sizeof u, "}, \"usage\": {\"input_tokens\": %d, \"output_tokens\": 0}", total);
    pn_str_puts(out, u);
    if (want_ids) {
        pn_str_puts(out, ", \"ids\": [");
        pn_str_puts(out, ids.p ? ids.p : "");
        pn_str_puts(out, "], \"probs\": [");
        for (i = 0; i < nq; i++) {
            pn_str_puts(out, i ? ", [" : "[");
            for (int k = 0; k < q[i].n; k++) { if (k) pn_str_puts(out, ", "); put_num(out, q[i].p[k]); }
            pn_str_puts(out, "]");
        }
        pn_str_puts(out, "], \"prefix\": ");
        pn_str bp = {0};
        pn_str_puts(&bp, m->bos_id >= 0 ? pn_tok_piece(m->tok, m->bos_id) : "");
        pn_str_puts(&bp, prefix.p);
        pn_dumps_str(out, bp.p);
        pn_str_free(&bp);
        pn_str_puts(out, ", \"suffixes\": [");
        for (i = 0; i < nq; i++) { if (i) pn_str_puts(out, ", "); pn_dumps_str(out, q[i].suffix.p); }
        pn_str_puts(out, "]");
    }
    pn_str_puts(out, "}");
    pn_str_free(&ids);
    rc = 0;
done:
    for (int k = 0; k < embedded; k++) pn_image_embeds_free(&e[k]);
    for (i = 0; i < nq; i++) {
        free(q[i].ids); free(q[i].start); free(q[i].p); pn_str_free(&q[i].suffix);
    }
    free(q);
    if (snap) pn_snap_free(snap);
    pn_str_free(&prefix);
    free(pre); free(tail);
    return rc;
}
