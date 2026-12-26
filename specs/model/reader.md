---
id: READER
built: yes
code: src/caspr/model/reader.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Reader

## Purpose
Lets a task read the encoded input, which gives one vector per task, at the size of the model. The projector then turns it into the projection.

## Promises
- **READER-1** Dropped. The projection is made by the projector, in `specs/model/connector.md`.
- **READER-6** Dropped. Same reason.
- **READER-2** What was filled up in a batch has no influence.
- **READER-3** The same task on another place gives another vector.
- **READER-4** Tasks that are asked together don't influence each other.

## Not included
- Attention between tasks (3.4.5). That is a showcase, in its own class.

## Open questions
- None.
