---
id: SCORES
built: yes
code: src/caspr/evaluation/scores.py
thesis: none
needed for: all
---
# Scores and references

## Purpose
Says how good answers are, and how far one gets without a neural network. Why that matters is in `docs/experiments.md`, section 4: the bar on SICK is 74.8%, not 54.8%.

## Promises
- **SCORES-1** Accuracy is the percentage of answers that are right.
- **SCORES-2** The most common answer is that of the training pairs, never that of the test pairs.
- **SCORES-3** Word overlap only counts words: how many are shared, how many are not, and whether there is a negation. The order of the words has no effect.
- **SCORES-4** On SICK, with the split of `experiments/tasks/sick.toml`, word overlap gets 74.8% in English and 73.1% in Dutch, and the most common answer 54.8%.
- **SCORES-5** The same training pairs always give the same word overlap model. There is no seed.
- **SCORES-6** An answer is the nearest candidate, and accuracy counts every target.
- **SCORES-7** For ranks, the score is the percentage of comparisons that hold. Guessing gives about 50.

## Not included
- A model that only sees the second text. That is an ordinary model with another input: `specs/data/segments.md`.
- Significance, and scores for tasks without a fixed list of answers.

## Open questions
- None.
