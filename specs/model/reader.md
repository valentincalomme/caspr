---
id: READER
status: proposed
built: yes
code: src/caspr/model/reader.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Reader

## Purpose
Lets a task read the encoded input, which gives one vector: the projection.

## Promises
- **READER-1** Every projection has length 1.
- **READER-2** What was filled up in a batch has no influence.
- **READER-3** The same task on another place gives another projection.
- **READER-4** Tasks that are asked together don't influence each other.
- **READER-5** Task vectors are first multiplied by the square root of their size, for the same reason as in the encoder (ENCODER-5).

## Not included
- Attention between tasks (3.4.5). That is a showcase, in its own class.

## Open questions
- None.
