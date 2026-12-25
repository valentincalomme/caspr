---
id: FIT
status: proposed
built: yes
code: src/caspr/training/fit.py
thesis: none
needed for: all
---
# Training

## Purpose
Trains a model on examples until a rule ends it. Lightning does the work, and nothing outside this package knows that.

## Promises
- **FIT-1** A tiny model learns ten pairs by heart, and stops because nothing is left to learn.
- **FIT-2** The result says why training stopped, and how many steps, examples, characters and hours it took.
- **FIT-3** Whether loss is left is checked after every round, on all training examples and without dropout.
- **FIT-4** Once a rule applies, no weight changes anymore.
- **FIT-5** The model ends with the weights of the last step, never with earlier ones that scored better.
- **FIT-6** The same seed gives the same weights on the same machine.
- **FIT-7** There is always a last round, so training ends even if some loss never goes away.
- **FIT-8** Every example counts equally within a batch.
- **FIT-9** The learning rate rises evenly in the first tenth of all steps, and then falls to zero along a cosine.

## Not included
- Going on after a stop (issue 17), several tasks (issue 19), and recording runs (issue 16).

## Open questions
- The learning rate (FIT-9) depends on the last round. A run that stops earlier for another reason stops at a higher learning rate. Is that fine for experiment B, where runs stop for different reasons?
- Never tested on a graphics card.
