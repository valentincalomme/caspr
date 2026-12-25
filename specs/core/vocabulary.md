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
- **VOCABULARY-6** Every key has a row for what is unknown under it, such as an unknown language. A value without a row of its own uses that one, so nothing new is ever an error (Valentin, 25 December 2026).
- **VOCABULARY-7** A new value keeps its key. A new key is an unknown concept, because keys are concepts (VOCABULARY-2), and so are the values under it.
- **VOCABULARY-8** New symbols can be added later. They get the next rows, the others keep theirs, and the number that each new one had until then is returned.
- **VOCABULARY-9** Different unknown symbols have different numbers, and the same one always has the same (Valentin, 25 December 2026). The number says which row is used and which unknown symbol it is. The second part is made from the name with a hash of 32 bits, so that nothing has to be remembered.
- **VOCABULARY-10** It says for every known symbol which row stands for the unknown ones under the same key.

## Not included
- How the unknown symbols are learned, and when something new is added: `specs/training/fit.md`, FIT-16 and FIT-17.
- The vectors that belong to the numbers: `specs/model/identity.md`.

## Open questions
- None.
