---
id: SPLITS
built: yes
code: src/caspr/data/splits.py
thesis: none
needed for: all
---
# Splits by text

## Purpose
Divides all examples over training, development and test by percentages, so that a text is never in more than one of them. This is the usual rule. Features play no part in it (Valentin, 25 December 2026).

## Promises
- **SPLITS-1** No text is in more than one split.
- **SPLITS-2** Every example belongs to a split.
- **SPLITS-3** Test and development never get more than their percentage, and training gets the rest. They can get a little less, because texts that belong together stay together.
- **SPLITS-4** The same examples and seed always give the same split.
- **SPLITS-5** The largest group of examples that hang together through their texts is always in training.
- **SPLITS-6** A name, such as that of a concept, gets the same split every time, and about a tenth goes to test and a tenth to development.
- **SPLITS-7** A random split leaves the labels to chance. One that is stratified by a field gives every label of it the same percentages, as far as texts that belong together allow it.
- **SPLITS-8** Records can be drawn from a split. A smaller number gives a part of what a larger one gives, and in a stratified plan the labels keep their shares. A numbered part gives others, see RECORDS-7.
- **SPLITS-9** Percentages that are not 100 together, or more records than a split has, are an error.

Percentages, a number of records per split, and the choice between random and stratified are Valentin's (26 December 2026).

## Not included
- Words that return in another split. They always do, and with the same meaning.
- Splits by concept, for word pairs: `specs/data/word_pairs.md`.

## Open questions
- See `specs/data/records.md`.
