---
id: SERIALIZE
built: yes
code: src/caspr/core/serialize.py
thesis: 3.1.1 Keys, Values, and Features
needed for: all
---
# Writing tokens out

## Purpose
Writes a token out in full, with its features nested, to look at it, compare it or keep it. A maximum depth keeps it small (Valentin, 25 December 2026).

## Promises
- **SERIALIZE-1** Features are written inside the token, up to the given number of levels. What lies deeper is left out, and with 0 levels only the name is left.
- **SERIALIZE-2** What is written fits in JSON as it is, and nothing in it refers to something elsewhere.
- **SERIALIZE-3** Reading it back gives the same token, if there were enough levels.
- **SERIALIZE-4** A polarity or a weight of 1 is left out, as in the files with features.

## Not included
- Looking up what is known. `serialize` writes what a token holds. `Declare.token` fills it in first, see `specs/data/features.md`, FEATURES-20.
- Files with features. There every token has one entry and the others point to it, see `specs/data/features.md`.
- Features of a role, because no role has any.

## Open questions
- A key with a colon in it is not read back correctly, as with `Token("...")` in `specs/core/tokens.md`.
