---
id: PREDICTOR
built: yes
code: src/caspr/model/predictor.py
thesis: 3.5.1 The Nearest Candidate
needed for: all
---
# Predictor

## Purpose
Answers requests with a trained model.

## Promises
- **PREDICTOR-1** The answer is the candidate with the smallest distance.
- **PREDICTOR-2** The same request gets the same answer every time, also when the model is in training mode.
- **PREDICTOR-3** Predicting leaves the model in the mode it was in.
- **PREDICTOR-4** A trained model can be asked with other candidates than it was trained with, also with ones that are not in the vocabulary.
- **PREDICTOR-6** Inputs can be read once and then be asked about as often as needed. The answers are the same as without that.
- **PREDICTOR-5** Many requests at once give the same answers in the same order as one by one, also if their lengths and candidates differ.

## Not included
- Saving and loading: `specs/experiments/saved.md`.
- Averaging over several ways of asking (3.6).

## Open questions
- None.
