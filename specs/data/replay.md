---
id: REPLAY
status: proposed
built: no
code: src/caspr/data/replay.py
thesis: 3.7 Training on Many Tasks
needed for: B
---
# Repeating a recorded mix

## Purpose
Runs a recorded plan again with some tasks skipped, so that the runs of experiment B can be compared. A sampler like the others in `specs/data/samplers.md`.

## Promises
- **REPLAY-1** Repeating a recorded plan with some tasks skipped gives the other tasks the same examples at the same steps.

## Not included
- The loss of a batch with gaps. That belongs to the training step.

## Open questions
- What are the shares after a recorded plan runs out? Proposal in `docs/experiments.md`, B: the remaining tasks keep their last shares.
