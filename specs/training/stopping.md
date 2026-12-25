---
id: STOPPING
status: proposed
built: yes
code: src/caspr/training/stopping.py
thesis: none
needed for: all
---
# Stop rules

## Purpose
Decides when training ends, and says why. The only real end is that no training example gives any loss. All other rules are early stopping. See `docs/implementation.md`, 8.4.

## Promises
- **STOPPING-1** `NothingLeftToLearn` stops when no training example gives any loss, and only then.
- **STOPPING-2** `MaxExamples`, `MaxCompute` and `MaxHours` stop as soon as their number is reached. Compute is counted in characters read, so it is the same on every machine.
- **STOPPING-3** Every rule gives its own reason. If several apply, the first in the list counts.

## Not included
- A rule about one task. It is written when an experiment needs it.

## Open questions
- None.
