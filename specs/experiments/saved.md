---
id: SAVED
built: yes
code: src/caspr/experiments/saved.py
thesis: none
needed for: C
---
# Saved models

## Purpose
Keeps a trained model in one file, to predict with it or train it further later (asked by Valentin, 25 December 2026).

## Promises
- **SAVED-1** A loaded model gives the same distances as the one that was saved, with and without features.
- **SAVED-2** The file is enough: it holds the weights, the vocabulary and the settings of the model.
- **SAVED-3** Loading never runs code from the file.
- **SAVED-4** A loaded model can be trained further.

## Not included
- Continuing a run that was broken off. That needs the state of the optimizer and the sampler too, and is the checkpoint in `specs/training/fit.md`.
- A model with parts that no settings describe, such as gates of your own. The settings are what it is built from again.
- Which features were declared in training. The record of the run says so.

## Open questions
- None.
