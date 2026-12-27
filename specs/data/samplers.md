---
id: SAMPLER
built: yes
code: src/caspr/data/samplers.py
thesis: 3.7 Training on Many Tasks
needed for: B, C
---
# Samplers

## Purpose
Decides which tasks fill the batches of the next round. Adaptive, uniform, by size and given weights can be exchanged without touching other code. The design is in `docs/implementation.md`, 8.3.

## Promises

**Every sampler**
- **SAMPLER-1** The same seed, settings and answers give the same plan.
- **SAMPLER-2** Saving the state after a round and restoring it in a new sampler gives the same next plan as not stopping.
- **SAMPLER-3** The nth example drawn from a task is the same one for every sampler with that seed.
- **SAMPLER-4** The shares never change within a round.

- **SAMPLER-12** Over a round, every task gets the number of places that its share says, rounded up or down.
- **SAMPLER-13** Every example of a task is drawn once before any is drawn again, and each time around in another order.

**Adaptive**
- **SAMPLER-5** Of two tasks with the same history, the one of which more answers changed since the last look gets at least as large a share.
- **SAMPLER-6** No task gets less than the minimum share, which is a part of an equal share.
- **SAMPLER-7** A task without watched examples gets the minimum share, whatever its answers do. If no task is watched, all get the same share.
- **SAMPLER-8** Watched examples are never drawn for training.
- **SAMPLER-14** As long as there was no second look, every watched task gets the same share.

**Uniform, by size and given**
- **SAMPLER-9** Uniform gives every task the same share, whatever the answers are.
- **SAMPLER-10** By size gives every task a share in proportion to its number of training examples, raised to a power. With 1, size counts fully, and with 0 not at all.
- **SAMPLER-15** Given weights are followed, whatever the size of the tasks. Every task needs one.

**Replay**
- **SAMPLER-11** Dropped: moved to REPLAY-1, because it is built later.

## Not included
- Which tasks are large enough to watch. `src/caspr/experiments/build.py` decides that once, for every sampler, from the setting `watch_from`.
- Computing the answers on the watched examples. The training code does that and passes them in.
- Turning a plan into batches, and connecting a sampler to training: `specs/data/mix.md`.
- The loss of a batch with gaps. That belongs to the training step.
- Repeating a recorded plan: `specs/data/replay.md`.

## Open questions
- **Does the last look count alone, or also the ones before?** Built as in the design check (`docs/design-checks.md`, 8.19): half the last look, half the history. So a task that has just come to rest keeps a larger share for a few rounds. The first version of SAMPLER-5 didn't allow that.
- **Which shares does the adaptive sampler start with?** Built as proposed: equal ones, SAMPLER-14.
- **Do the uniform sampler and the one by size also leave out the watched examples?** Built as yes. Otherwise SAMPLER-3 can't hold, and the adaptive run would be the only one with fewer training examples.
