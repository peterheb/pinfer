# Releasing pinfer

A release is a tag on `main` that a reader can build, and a set of model
files that build is known to read. This is the order it happens in; each
step names what it checks, so a step skipped is a thing not known.

## The number

`MAJOR.MINOR.PATCH`, in two places that `make check-version` holds equal:
`PINFER_VERSION` in `core/version.h` (the engine) and `__version__` in
`tools/pinfer_tools/__init__.py` (the converter). `pinfer --version` prints
it, and so does `pinfer bench` on its `build` line.

- **MINOR** moves when the file format, an architecture, a chat template or
  a parameter the engine reads is added or changed: anything that makes a
  file the converter writes one an older engine cannot read as intended.
- **PATCH** moves for everything else that ships: fixes, speed, tools.
- **MAJOR** stays 0 until 1.0, the release that comes with the site.

The number moves in its own commit, when a release starts (below), not
when a feature lands; between releases `main` carries the number of the
release it is heading for.

## `pinfer_min`

Every file carries `pinfer_min`, the oldest engine its converter vouches
for (`PINFER_MIN` in `tools/pinfer_tools/cardmeta.py`), and `models.json`
repeats it. `pn_model_load` compares it with `PINFER_VERSION`: an older
engine says so on stderr, and refuses the file when the architecture is
missing too. When MINOR moves, `PINFER_MIN` moves with it, since the
converter now writes what only the new engine reads. A file shipped
earlier keeps the number it was stamped with; a retag that changes
nothing else does not raise it.

## Steps

1. **The number.** One commit: `core/version.h`, `__init__.py`, and
   `PINFER_MIN` when MINOR moves. `make check-version`.
2. **The tree.** `make check-full` on the desktop (every file to the end
   of a turn, the Windows `.exe` through WSL, vision, the converter), and
   `make check` on a Pi 5 and on the Mac. A failure stops the release; it
   does not get a note. Then `grep -i skipping` the desktop's log: a tier
   skipped there for a missing fixture or file is a check that did not run,
   and its fixture comes back before the tag (each tier's Makefile comment
   says how it is made). A Pi or a Mac skips what it has no room for.
3. **The models.** Each file new since the last release has its quant
   chosen by the paired task eval (CLAUDE.md, Measuring), a README section
   with the measurement, and a `models.json` entry whose `reason` says
   why. Its file carries the current `pinfer_min`. Board rows come from
   the board, not from a bandwidth estimate.
4. **The notes.** A section in `CHANGELOG.md` for the release: models
   added, features, fixes that change an answer, and anything that makes an
   older file or flag behave differently. Written for a reader of the
   tree, not as a commit list.
5. **The tag.** An annotated tag `vX.Y.Z` on the merge commit, its message
   the changelog section.
6. **Signing.** The Windows `.exe` files signed (`make sign`, Azure Trusted
   Signing) from the tagged tree.
7. **Upload.** New and retagged files to models.pinfer.dev with
   `tools/models-upload.sh`, checked by `file_sha256`, then superseded
   objects deleted from the zone (it is paid per GB stored).
8. **Push.** A secret scan of what is about to leave, then `main` and the
   tag, nothing else: no `refs/original`, no branch.

Steps 7 and 8 publish. Nothing before them does, so a release can stop
anywhere before step 7 and leave only local state behind.
