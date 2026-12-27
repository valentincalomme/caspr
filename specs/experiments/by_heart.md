---
id: BY_HEART
built: yes
code: src/caspr/experiments/by_heart.py
thesis: none
needed for: all
---
# Learning 32 samples by heart

## Purpose
Shows that every combination of a task, a dataset and a language works: the data is read, examples are made, features are added, and training brings the loss to zero on 32 samples (Valentin, 27 December 2026). The results are in `docs/by-heart.md`.

## Promises
- **BY_HEART-1** Every task of an experiment is checked by itself, in every language that its dataset has, or in all of them at once if the settings read them together.
- **BY_HEART-2** A model is trained on 32 samples from the training part, until none of them gives any loss. For a task that writes text, a sample is a whole text.
- **BY_HEART-3** Short texts are used if there are enough of them, so that the check is quick. The shortest ones are for tasks that write a text, because every character of it is an example.
- **BY_HEART-4** An example that contradicts an earlier one, with the same input and another answer, is left out, because nobody can learn both.
- **BY_HEART-5** The model is told the language, if the data has it as a label and the task is not to find it.
- **BY_HEART-6** Every check gives a row with how many samples, answers and features there were, the score, and the number of steps. Samples that all have the same answer don't count as learned, because there was nothing to learn.
- **BY_HEART-7** A task that can't be asked in a language, such as translating English into English, is reported as that, and not as a mistake. Anything else that goes wrong is, and the other checks go on.

## Not included
- How well a task is learned. The score is on the samples that the model was trained on.
- The order of segments. That needs texts of several parts in a fixed order, and no dataset has them yet.

## Open questions
- None.
