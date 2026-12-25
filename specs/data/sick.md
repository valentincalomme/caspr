---
id: SICK
status: proposed
built: yes
code: src/caspr/data/sick.py
thesis: none
needed for: all
---
# SICK

## Purpose
Reads SICK in English and Dutch, the main test bed for entailment. The choice is explained in `docs/experiments.md`, section 4.

## Promises
- **SICK-1** The official splits are used as they are. There are 4,439 pairs for training, 495 for development and 4,906 for testing, in both languages.
- **SICK-2** The two translations of a pair have the same item, split and answer.
- **SICK-3** Texts are in lower case, without spaces around them.
- **SICK-4** A line with an unknown label or an empty text is dropped with that reason.

## Not included
- The relatedness score. Experiment B may need it later.
- The Japanese version, JSICK. It is another source.

## Open questions
- Lower case is taken over from the pilot. It throws away information that a character feature such as `case:upper` could use. Keep it?
- **Sentences return across the official splits.** Of the 4,906 test pairs in English, 4,787 have at least one sentence that is also in the training pairs, and 2,492 have both. The pairs themselves are new. This clashes with the plan to test that no sentence is in two splits (`docs/implementation.md`, 8.5). Options: keep the official splits and say so, or also report the score on the pairs with new sentences.
- In Dutch, 8 pairs are in more than one split, because different English sentences got the same translation. Drop them from training, or leave them?
