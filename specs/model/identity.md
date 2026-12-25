---
id: IDENTITY
status: proposed
built: yes
code: src/caspr/model/identity.py
thesis: 3.2.1 The Identity of a Token
needed for: all
---
# Identity of a token

## Purpose
The merge for tokens without features. It makes the same kind of vector for characters, spans, tasks and candidates.

## Promises
- **IDENTITY-1** The first half of a vector comes from the key and the second half from the value.
- **IDENTITY-2** Every vector has length 1.
- **IDENTITY-3** A symbol has the same embedding as a key and as a value.
- **IDENTITY-4** A token with features is refused, so that they are never ignored silently.

## Not included
- Features, groups and gates (3.2.2 and 3.2.3). They are in `specs/model/merge.md`, behind the same `Merge` protocol.

## Open questions
- None.
