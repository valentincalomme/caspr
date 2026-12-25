---
id: EMBEDDER
built: yes
code: src/caspr/model/embedder.py
thesis: 3.2 From Features to One Vector
needed for: C
---
# Token embedder

## Purpose
Takes a token with its features and returns its vector (asked by Valentin, 25 December 2026). The embeddings of keys, values and roles are looked up in one table, and the merge combines them.

## Promises
- **EMBEDDER-1** A token gives one vector, with or without features.
- **EMBEDDER-2** The vector is the one that the model uses for that token, in the input, as a task and as a candidate.
- **EMBEDDER-3** Many tokens at once give the same vectors as one by one.

## Not included
- How features are combined: `specs/model/merge.md`.
- Looking up what is known about a token. That is `Declare`, in `specs/data/features.md`.

## Open questions
- **A key, value or role that is not in the vocabulary has no embedding, and is an error** (VOCABULARY-5). Valentin expects an infinite vocabulary (25 December 2026), and the code does not do that. The options are in `docs/implementation.md`, section 8.9.
