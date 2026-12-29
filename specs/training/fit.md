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
- **FIT-8** The loss of a batch is the sum over all comparisons, divided by the number of examples. So every pair in the wrong order counts equally, whatever the task.
- **FIT-9** The learning rate rises evenly in the first tenth of all steps, and then falls to zero along a cosine.
- **FIT-10** With a checkpoint, a run that was broken off goes on from its last finished round, and ends with exactly the same weights and progress as one that was not, on the same machine. Only the hours differ.
- **FIT-11** A run that had already ended doesn't train any further when it is started again.
- **FIT-12** What a round trains on is decided right before it, by a part that training knows only by its Protocol. So one task and any mix of tasks are trained by the same code.
- **FIT-13** After every round that part gets the answers on the examples it watches, given without dropout.
- **FIT-14** Breaking off while a checkpoint is being written leaves the one of the round before.
- **FIT-15** Dropped: a share of the known values was hidden in every step. Valentin: "there is no replacing known values with unknown".
- **FIT-16** A value in a training example that has no row yet uses the row for what is unknown under its key in that step, which changes with it. Right after the step it gets a row of its own, which starts with the vector it had. From then on it works as any other (Valentin, 25 December 2026). So a model can start with an empty vocabulary. Checking and predicting add nothing.
- **FIT-18** Training can be limited to the embeddings of symbols that are new, which is what was not in the vocabulary when the run began, or what the one who starts it says, or leave all embeddings as they are. In the last case the vocabulary doesn't grow, and what is new stays unknown.
- **FIT-19** A checkpoint can be written every so many rounds. A run that was broken off then goes on from the last one that was written.
- **FIT-20** Training can get other examples in every round, at the same positions. They follow from the number of the round, so a run that was broken off gets the same ones. Watched examples stay the same. With them there is always something left to learn, so only another rule ends training (Valentin, 26 December 2026).
- **FIT-17** After every step, the row for what is unknown under a key is the average of all known values under it (chosen by Valentin, 25 December 2026). A key without known values keeps the row it has.

## Not included
- Mixing tasks: `specs/data/mix.md`.
- Recording runs: `src/caspr/tracking/`.

## Open questions
- The learning rate (FIT-9) depends on the last round. A run that stops earlier for another reason stops at a higher learning rate. Is that fine for experiment B, where runs stop for different reasons?
- Never tested on a graphics card. Some operations there can give slightly different sums each time, so FIT-6 and FIT-10 may not hold yet. `torch.use_deterministic_algorithms(True)` forces the same sums or stops with an error, and can be slower. Turn it on? To be tried on the laptop.
