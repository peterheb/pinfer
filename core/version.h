/* The release this tree is. One number, here, for the engine; the converter's
 * tools/pinfer_tools/__init__.py carries the same one, and `make check`
 * fails when the two differ (check-version). A file names the oldest
 * engine that can be given it in its `pinfer_min`; pn_model_load compares.
 * When the number moves, and what a release needs first: docs/RELEASING.md. */
#ifndef PN_VERSION_H
#define PN_VERSION_H
#define PINFER_VERSION "0.3.0"
#endif
