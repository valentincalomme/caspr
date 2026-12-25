---
id: VOCABULARY
built: yes
code: src/caspr/core/vocabulary.py
thesis: 3.2.1 The Identity of a Token
needed for: all
---
# Vocabulary

## Purpose
Gives every symbol a number. There is one table for all of them, so that a symbol is learned once, wherever it is used.

## Promises
- **VOCABULARY-1** A value is looked up under its key, so the "dutch" of `language:dutch` and of `nationality:dutch` are two symbols.
- **VOCABULARY-2** A key is a concept, so the key of `language:dutch` and the value of `concept:language` are one symbol.
- **VOCABULARY-3** The numbers don't depend on the order in which tokens are given.
- **VOCABULARY-4** The symbols of features and roles are included, at every level.
- **VOCABULARY-5** Dropped: an unknown value was an error unless `<unknown>` was declared under its key. Replaced by 6 and 7.
- **VOCABULARY-6** One symbol for everything unknown is always there, with its own place in the table. A value or role without a number gets it, so nothing new is ever an error (Valentin, 25 December 2026).
- **VOCABULARY-7** A new value keeps its key. A key is looked up in the same way as any other symbol, so a new key gets the unknown symbol too.

## Not included
- How the unknown symbol is learned: `specs/training/fit.md`, FIT-15.
- The vectors that belong to the numbers: `specs/model/identity.md`.

## Open questions
- **Does something new ever get a place of its own?** Now it stays unknown until a new model is made. Giving it one when training goes on, starting as a copy of the unknown one, belongs to adding something new (issue 30).
- Two new values with the same key and the same features get the same vector, so a task can't choose between them. Features are what tells them apart.
