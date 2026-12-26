---
id: READER
built: yes
code: src/caspr/model/reader.py
thesis: 3.4.1 A Task Is a Token on the Text
needed for: all
---
# Reader

## Purpose
Lets a task read the encoded input, which gives one vector: the projection.

## Promises
- **READER-1** A projection is not limited, in length or per number, unless that is asked for.
- **READER-6** If it is asked for, every number of a projection lies between -1 and 1, by a tanh at the end.
- **READER-2** What was filled up in a batch has no influence.
- **READER-3** The same task on another place gives another projection.
- **READER-4** Tasks that are asked together don't influence each other.

## Not included
- Attention between tasks (3.4.5). That is a showcase, in its own class.

## Open questions
- **Should a projection be limited to the space of the candidates?** With a tanh, 2 of 8 runs got stuck on ten made-up pairs. Without a limit none did, but nothing stops a projection from growing. Both can be chosen in an experiment (`model.projection`). See `docs/implementation.md`, 8.11.
