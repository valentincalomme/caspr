---
id: HINGE
status: proposed
built: yes
code: src/caspr/objective/hinge.py
thesis: 3.5.2 Learning Objective
needed for: all
---
# Ranking hinge

## Purpose
Says how wrong the distances are. The right answer has to be nearer than all others, by a margin.

## Promises
- **HINGE-1** The loss is that of the equation in 3.5.2: summed over the wrong candidates, and divided by their number.
- **HINGE-2** The loss and its gradient are zero once the right answer is nearest by the margin.
- **HINGE-3** A candidate that was not asked for doesn't count, in the sum or in the number.
- **HINGE-4** There is one loss per example, so that averaging is left to whoever trains.
- **HINGE-5** The margin is more than 0, and has to be chosen: there is no default.

## Not included
- Orderings in tiers (3.5.3).

## Open questions
- How large is the margin? The first prediction uses 0.2, the value of the pilot. It was never tuned.
