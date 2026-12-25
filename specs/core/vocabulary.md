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
- **VOCABULARY-5** An unknown value gets the number of `<unknown>` under the same key if that was declared, and is an error otherwise.

## Not included
- The vectors that belong to the numbers: `specs/model/identity.md`.

## Open questions
- Valentin expects an infinite vocabulary (25 December 2026), and this one is fixed once it is made. See `docs/implementation.md`, section 8.9.
- What should an unseen character be? Now all of them share one vector that is never trained. Training it, by now and then hiding a character, is an alternative.
