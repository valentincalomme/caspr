---
id: SPLITS
status: proposed
built: yes
code: src/caspr/data/splits.py
thesis: none
needed for: all
---
# Splits by text

## Purpose
Divides examples over training, development and test, so that a text is never in more than one of them. This is the usual rule. Features play no part in it (Valentin, 25 December 2026).

## Promises
- **SPLITS-1** No text is in more than one split.
- **SPLITS-2** Every example gets a split. None is dropped.
- **SPLITS-3** Test and development never get more examples than asked for, and training gets the rest.
- **SPLITS-4** The same examples and seed always give the same split.
- **SPLITS-5** The largest group of examples that hang together through their texts is always in training.
- **SPLITS-6** A name, such as that of a concept, gets the same split every time, and about a tenth goes to test and a tenth to development.

## Not included
- Words that return in another split. They always do, and with the same meaning.
- Splits by concept, for word pairs: `specs/data/word_pairs.md`.

## Open questions
- None.
