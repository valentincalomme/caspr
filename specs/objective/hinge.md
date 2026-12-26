---
id: HINGE
built: yes
code: src/caspr/objective/hinge.py
thesis: 3.5.2 Learning Objective
needed for: all
---
# Ranking hinge

## Purpose
Says how wrong the distances are. The right answer has to be nearer than all others.

## Promises
- **HINGE-1** The loss is that of the equation in 3.5.2: how much nearer each wrong candidate is than the right one, summed. Every pair in the wrong order is a signal, so a task with many candidates gives more of them.
- **HINGE-2** The loss and its gradient are zero once the right answer is nearest, however small the difference.
- **HINGE-3** A candidate that was not asked for doesn't count.
- **HINGE-4** There is one loss per example, so that averaging is left to whoever trains.
- **HINGE-5** There is no margin unless one is passed. With a margin, the right answer has to be nearer by that distance.

## Not included
- Orderings in tiers (3.5.3).

## Open questions
- Should the margin leave the code? There shouldn't be any in general (Valentin, 26 December 2026), and no experiment uses one.
