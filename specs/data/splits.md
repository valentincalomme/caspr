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
- **SPLITS-7** A random split leaves the labels to chance. In a stratified one, every label gets the same percentages, as far as texts that belong together allow it.
- **SPLITS-8** Each split can be limited to a number of items. That happens after all examples have a split, so fewer training items leave development and test as they are. A smaller number gives a part of what a larger one gives. In a stratified plan the labels keep their shares.
- **SPLITS-9** Percentages that are not 100 together, or more items than a split has, are an error.

Percentages, a number of items per split, and the choice between random and stratified are Valentin's (26 December 2026).

## Not included
- Words that return in another split. They always do, and with the same meaning.
- Splits by concept, for word pairs: `specs/data/word_pairs.md`.

## Open questions
- Which training items are used depends on the seed of the split, not on that of the run. So all seeds of a run learn from the same 100 pairs, and their spread doesn't show how much depends on which 100. Drawing others for every run seed would show that. Experiment A needs a choice.
