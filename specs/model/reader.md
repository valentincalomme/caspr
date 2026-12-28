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
- **READER-8** Each task only reads what it may see, and another task on the same input can see something else.
- **READER-7** There is a second version to compare with, `MixedReader`: the task is mixed with what the encoder made of its place, and then reads without positions. It keeps READER-2, READER-3, READER-4 and READER-8. It can't tell two places after the text apart, so it can't write one.

## Not included
- Attention between tasks (3.4.5). That is a showcase, in its own class.

## Open questions
- None.
