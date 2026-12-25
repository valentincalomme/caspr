---
id: SAMPLER
status: proposed
built: no
code: src/caspr/data/samplers.py
thesis: 3.7 Training on Many Tasks
needed for: B, C
---
# Samplers

## Purpose
Decides which tasks fill the batches of the next round. Adaptive, uniform and by size can be exchanged without touching other code. The design is in `docs/implementation.md`, 8.3.

## Promises

**Every sampler**
- **SAMPLER-1** The same seed, settings and answers give the same plan.
- **SAMPLER-2** Saving the state after a round and restoring it in a new sampler gives the same next plan as not stopping.
- **SAMPLER-3** The nth example drawn from a task is the same one for every sampler with that seed.
- **SAMPLER-4** The shares never change within a round.

**Adaptive**
- **SAMPLER-5** A task of which more answers changed since the last look gets at least as large a share as one of which fewer changed.
- **SAMPLER-6** No task gets less than the minimum share.
- **SAMPLER-7** A task with fewer training examples than the threshold gets the minimum share, whatever its answers do.
- **SAMPLER-8** Watched examples are never drawn for training.

**Uniform and by size**
- **SAMPLER-9** Uniform gives every task the same share, whatever the answers are.
- **SAMPLER-10** By size gives every task a share in proportion to its number of training examples.

**Replay**
- **SAMPLER-11** Repeating a recorded plan with some tasks skipped gives the other tasks the same examples at the same steps.

## Not included
- Computing the answers on the watched examples. The training code does that and passes them in.
- The loss of a batch with gaps. That belongs to the training step.

## Open questions
- What are the shares after a recorded plan runs out? Proposal in `docs/experiments.md`, B: the remaining tasks keep their last shares.
- Which shares does the adaptive sampler start with, before the second look? Proposal: equal ones.
