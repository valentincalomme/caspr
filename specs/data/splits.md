---
id: SPLITS
built: yes
code: src/caspr/data/splits.py
thesis: none
needed for: all
---
# Splits by text

## Purpose
Takes a number of examples and divides them over training, development and test by percentages, so that a text is never in more than one of them. This is the usual rule. Features play no part in it (Valentin, 25 December 2026).

## Promises
- **SPLITS-1** No text is in more than one split.
- **SPLITS-2** Every example that is taken gets a split. None is dropped.
- **SPLITS-3** Test and development never get more than their percentage, and training gets the rest. They can get a little less, because texts that belong together stay together.
- **SPLITS-4** The same examples and seed always give the same split.
- **SPLITS-5** The largest group of examples that hang together through their texts is always in training.
- **SPLITS-6** A name, such as that of a concept, gets the same split every time, and about a tenth goes to test and a tenth to development.
- **SPLITS-7** A random split leaves the labels to chance. In a stratified one, every label gets the same percentages, as far as texts that belong together allow it.
- **SPLITS-8** All items can be taken, or a number of them. They are drawn before the split, and a smaller number gives a part of what a larger one gives. A stratified draw keeps the shares of the labels.
- **SPLITS-9** Percentages that are not 100 together, or more items than there are, are an error.

Percentages, a number of items, and the choice between random and stratified are Valentin's (26 December 2026).

## Not included
- Keeping the same test while the amount of training data changes. See the open question.
- Words that return in another split. They always do, and with the same meaning.
- Splits by concept, for word pairs: `specs/data/word_pairs.md`.

## Open questions
- A smaller number of items also makes the test smaller, and gives it other examples. Experiment A compares amounts of training data, and there the test should stay the same. A setting for how much of the training part is used would solve that (proposal of Claude).
