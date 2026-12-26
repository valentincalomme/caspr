---
id: IDENTITY
built: yes
code: src/caspr/model/identity.py
thesis: 3.2.1 The Identity of a Token
needed for: all
---
# Identity of a token

## Purpose
What a token is without its features, and the table of embeddings behind it. The same for characters, spans, tasks and candidates.

## Promises
- **IDENTITY-1** The first half of a vector comes from the key and the second half from the value.
- **IDENTITY-2** Every number of a vector lies between -1 and 1. Before training they are spread evenly over that range, so the whole space is used.
- **IDENTITY-3** A symbol has the same embedding as a key and as a value.
- **IDENTITY-4** Dropped. There is no merge without features anymore: the one with features gives the plain identity when nothing is declared (MERGE-3).
- **IDENTITY-5** The table can grow. The old rows stay as they are. A new row starts with the vector that its symbol had as an unknown one, and learns on its own from then on.
- **IDENTITY-6** An unknown symbol gets the row of what is unknown under its key, plus a direction of its own that never changes. The row gets a gradient from every unknown symbol that uses it.
- **IDENTITY-7** A row can be set to the average of others. The rest of the table stays as it is.

## Not included
- Features, groups and gates (3.2.2 and 3.2.3). They are in `specs/model/merge.md`, behind the same `Merge` protocol.

## Open questions
- **How large is the part of its own?** Now as large as a random row (`APART`), so two unknown languages have a cosine of about 0.5. Chosen on ten made-up pairs: `docs/implementation.md`, 8.9.
