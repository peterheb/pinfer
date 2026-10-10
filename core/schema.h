/* The JSON automaton and the schema walker's types, which core/jsonmode.c
 * defines and explains, for the one other file that drives the walker:
 * core/toolcall.c, where a tool's arguments - or one of them - are a JSON
 * value written under the tool's schema. */
#ifndef PN_SCHEMA_H
#define PN_SCHEMA_H

#include "json.h"
#include <stdint.h>

enum {
    JP_VALUE,   /* a value must start here (document start, after ':' or ',') */
    JP_FIRST,   /* just after '[' or '{': a value or ']', a key or '}' */
    JP_KEY,     /* after ',' in an object: a key string must start */
    JP_COLON,   /* after a key */
    JP_AFTER,   /* a value just ended */
    JP_STR, JP_ESC, JP_U1, JP_U2, JP_U3, JP_U4,          /* a value string */
    JP_KSTR, JP_KESC, JP_KU1, JP_KU2, JP_KU3, JP_KU4,    /* a key string */
    JP_MINUS, JP_ZERO, JP_INT, JP_DOT, JP_FRAC, JP_E, JP_ESIGN, JP_EXP,
    JP_T1, JP_T2, JP_T3, JP_F1, JP_F2, JP_F3, JP_F4, JP_N1, JP_N2, JP_N3,
    JP_NPHASE
};
enum { JM_OK = 0, JM_BAD = 1, JM_UNK = 2 };

typedef struct {
    uint8_t  phase;
    uint8_t  depth;      /* containers open */
    uint8_t  bottom;     /* the depth the run started at: below it the stack
                          * belongs to the caller and a table run cannot see it */
    uint8_t  max_depth;
    uint64_t kinds;      /* level i: 1 object, 0 array */
} jm_state;

enum { JT_NULL = 1, JT_BOOL = 2, JT_INT = 4, JT_NUM = 8, JT_STR = 16,
       JT_ARR = 32, JT_OBJ = 64, JT_ANY = 127 };

#define SC_MAX_DEPTH 20      /* schema nesting walked; deeper is plain JSON */
#define SC_STACK     (SC_MAX_DEPTH + 2)
#define SC_MAX_PROPS 64      /* one bit each in `seen` and `alive` */

typedef struct {
    uint8_t  types;          /* JT_*: what a value here may be */
    uint8_t  obj;            /* walk the members: the schema names some */
    int32_t  n_enum, enum0;  /* -1, or the values' spellings in lits, sorted */
    int32_t  n_props, prop0; /* the keys' spellings in lits, values in lit_node */
    uint64_t required;
    int32_t  extra;          /* additionalProperties' node; -1: none allowed */
    int32_t  items;          /* the item node; -1: any array, not walked */
    uint32_t min_items, max_items;
    int32_t  n_alt, alt0;    /* anyOf/oneOf: the branches, in alts */
} sc_node;

typedef struct {
    sc_node  *nodes;
    int       n_nodes, cap_nodes;
    char     *bytes;         /* every spelling, back to back */
    size_t    n_bytes, cap_bytes;
    uint32_t *lit_off, *lit_len;
    int32_t  *lit_node;
    int       n_lits, cap_lits;
    int32_t  *alts;          /* every anyOf's branch nodes, back to back */
    int       n_alts, cap_alts;
    int32_t   any;           /* a node that allows every value */
    const char *ignored;     /* the first keyword not enforced */
} sc_schema;

typedef struct {
    uint8_t  kind, phase, int_only;
    int32_t  node;
    uint32_t pos, lo, hi;    /* SF_ENUM and a key: bytes matched, candidates */
    uint32_t count;          /* items written */
    int32_t  prop;           /* the property whose value comes next; -1 extra */
    uint64_t seen, alive;    /* properties written; keys still matching */
    jm_state g;              /* SF_LEAF's value, or a key no property spells */
} sc_frame;

typedef struct { int sp; sc_frame f[SC_STACK]; } sc_state;

int        jm_feed(jm_state *s, unsigned char b);
sc_schema *sc_new(void);
int32_t    sc_compile(sc_schema *s, pn_json_doc *d, pn_json_node *n, int depth);
void       sc_free(sc_schema *s);
void       sc_reset(const sc_schema *sc, sc_state *st, int32_t root);
int        sc_feed(const sc_schema *sc, sc_state *st, unsigned char b);
int        sc_eos_ok(const sc_schema *sc, const sc_state *st);
/* The next byte is a string's - a free string, a key, an enum value being
 * spelled - so whitespace there is data, not layout. */
int        sc_in_string(const sc_schema *sc, const sc_state *st);
/* Inside a string the schema leaves free, where a token with no quote,
 * backslash or control byte cannot change anything the walker tracks. */
int        sc_free_string(const sc_state *st);
/* The next byte opens a key, which a bare-key dialect does not quote. */
int        sc_key_next(const sc_state *st);
/* ...of an object no schema walks, or inside such a key. */
int        sc_free_key(const sc_state *st);

#endif
