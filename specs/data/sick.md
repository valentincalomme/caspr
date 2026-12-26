---
id: SICK
built: yes
code: src/caspr/data/sick.py
thesis: none
needed for: all
---
# SICK

## Purpose
Reads SICK in English and Dutch, the main test bed for entailment. The choice is explained in `docs/experiments.md`, section 4.

## Promises
- **SICK-1** Dropped: the official splits are not used, because sentences return in them. See SICK-5.
- **SICK-2** The two translations of a pair have the same item, split and answer.
- **SICK-3** Texts are in lower case, without spaces around them.
- **SICK-4** A line with an unknown label or an empty text is dropped with that reason.
- **SICK-5** No sentence is in more than one split, in any language. With all pairs and 60, 20 and 20 percent, there are 5,907 for training, 1,965 for development and 1,968 for testing.
- **SICK-6** The split comes from a plan (`specs/data/splits.md`). A pair that the plan doesn't use is left out in every language.

## Not included
- **The official splits.** Of the 4,906 official test pairs in English, 4,787 have a sentence that is also in training. Only 119 are new. Valentin decided on 25 December 2026 that a sentence may only be in one split. The pairs hang together in 610 groups, and the largest, with 1,842 pairs, is always in training. **Scores from other papers are on the official test pairs, so they can't be compared directly with ours.**
- The relatedness score. Experiment B may need it later.
- The Japanese version, JSICK. It is another source.

## Open questions
- Everything is in lower case. That throws away information that a character feature such as `case:upper` could use. Keep it?
- If the Japanese version is added, its sentences may connect more pairs, and the split changes.
