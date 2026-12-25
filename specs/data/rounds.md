---
id: ROUNDS
status: proposed
built: yes
code: src/caspr/data/rounds.py
thesis: none
needed for: all
---
# Rounds

## Purpose
Says which examples are in which batch, for one task. The samplers take this over once there are several tasks: `specs/data/samplers.md`.

## Promises
- **ROUNDS-1** Every example is in exactly one batch of every round.
- **ROUNDS-2** The same seed and round give the same batches, whatever was asked before.
- **ROUNDS-3** Two rounds have different batches.
- **ROUNDS-4** Examples in a batch have similar lengths, so that little is wasted on filling up.

## Not included
- Turning examples into tensors: `specs/training/fit.md`.

## Open questions
- None.
