---
id: FIT
built: yes
code: src/caspr/training/fit.py
thesis: none
needed for: all
---
# Training

## Purpose
Trains a model on examples until a rule ends it, with a loop in plain PyTorch.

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
- **FIT-10** With a checkpoint, a run that was broken off goes on from its last finished round, and ends with exactly the same weights and progress as one that was not, on the same machine. Only the hours differ.
- **FIT-11** A run that had already ended doesn't train any further when it is started again.
- **FIT-12** What a round trains on is decided right before it, by a part that training knows only by its Protocol. So one task and any mix of tasks are trained by the same code.
- **FIT-13** After every round that part gets the answers on the examples it watches, given without dropout.
- **FIT-14** Breaking off while a checkpoint is being written leaves the one of the round before.
- **FIT-15** In every step, the value of a share of the tokens in the inputs and of their features is made unknown, so that the unknown value of each key is learned. Keys, tasks, candidates and right answers stay as they are, and nothing is hidden when loss or answers are checked.
- **FIT-16** A value in a training example that is not in the vocabulary uses the unknown value of its key in that step, which learns from it. Right after the step it gets a place of its own in the table, which starts as a copy of the unknown one. From then on it works as any other (Valentin, 25 December 2026). Checking and predicting add nothing.

## Not included
- Mixing tasks: `specs/data/mix.md`.
- Recording runs: `src/caspr/tracking/`.

## Open questions
- The share of FIT-15 is 0.02 unless set, a guess that was never tested. Is it needed next to FIT-16, does 0.02 fit, and should tasks and candidates be hidden too?
- The learning rate (FIT-9) depends on the last round. A run that stops earlier for another reason stops at a higher learning rate. Is that fine for experiment B, where runs stop for different reasons?
- Never tested on a graphics card. Some operations there can give slightly different sums each time, so FIT-6 and FIT-10 may not hold yet. `torch.use_deterministic_algorithms(True)` forces the same sums or stops with an error, and can be slower. Turn it on? To be tried on the laptop.
