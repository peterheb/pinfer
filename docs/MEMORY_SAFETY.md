# Memory-safety rules

Model files, adapters, tokenizers, images, JSON, HTTP input and generated text
are untrusted. A read-only mapping prevents writes to the model file; it does
not prove that an offset, count, tensor shape or token id is safe to use. The
rules below are the review contract for code which turns input bytes into
pointers or sizes.

## Validate bytes before making views

Copy a fixed-size header into an aligned local object with `memcpy`, validate
it, and only then form typed pointers into the input. Validate a range without
forming its end pointer and without adding first:

```c
off <= size && count <= (size - off) / sizeof(element)
```

Do not use `off + count * sizeof(element) <= size`: either operation may wrap.
Apply the same rule again to every nested blob. Require the alignment that an
in-place typed view needs, termination of fixed and variable strings, known
enum values, valid ids, monotone offsets, and non-overlapping sections.

The `.pnf` boundary is `pn_pnf_validate`. It validates the complete header,
parameter and descriptor tables, tokenizer sub-format, metadata and tensor
payload before `pn_model_load` retains any interior pointer. A format change
must extend that validator and `tests/pnfcheck.c` in the same change.

## Validate meaning before running kernels

Byte-valid is not model-valid. Every architecture must bind file tensors with
`pn_bind_vector`, `pn_bind_matrix`, `pn_bind_f32_matrix`, or their layer
forms. The expected rows and columns come from already-validated geometry.
Check head divisibility, widths, layer references, rope dimensions, token ids
and connected tensor shapes during load, never on first inference. Reject an
invalid value; do not clamp it into something runnable.

Quantized descriptors must have a whole number of blocks and an exact byte
count for their type, rows and columns. Runtime tensor dimensions are
`uint32_t`, so the file validator rejects anything which does not fit before
the cast.

## Check arithmetic where dimensions combine

Use `pn_u32_mul` for model geometry which must remain `uint32_t`. Use
`pn_size_mul` and `pn_size_add` for allocation sizes, byte counts, strides and
rounded sizes. Check each operation in a multi-factor expression:

```c
size_t n = pn_size_mul(rows, cols, "attention state");
void *p = pn_alloc(pn_size_mul(n, sizeof(float), "attention state"));
```

Do not pass `rows * cols * sizeof(float)` to `pn_alloc`: the allocator sees
only the already-wrapped result. Unsigned arithmetic is defined to wrap, but a
wrapped allocation followed by writes is still memory corruption. For
non-fatal parsers, use the division-first extent pattern instead of helpers
which call `pn_die`.

Before narrowing, prove that a value is in the destination type's range.
Before adding lengths or positions, prefer `length <= limit - position` after
checking `position <= limit`. Treat signed/unsigned conversions as an input
boundary, not as validation.

## Verification

`make check-c BACKEND=ref LTO=0` runs the malformed `.pnf` corpus, including
every truncation of a minimal valid file and targeted corruptions of each
table. `make check-pnf-sanitize` runs that parser and mutation smoke test under
AddressSanitizer and UndefinedBehaviorSanitizer. Add a regression case for
every parser bug. Tests should reach the failing boundary, not merely assert
that a command exited.

A mapping can still fault if another process truncates or replaces the file
while it is in use. The zero-copy loader therefore requires the opened model
file to remain unchanged for the lifetime of the model. Supporting an
actively mutating, attacker-controlled backing file would require copying or
otherwise pinning the bytes; validation alone cannot provide that guarantee.
