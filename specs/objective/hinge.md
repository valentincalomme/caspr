---
id: HINGE
built: yes
code: src/caspr/objective/hinge.py
thesis: 3.5.2 Learning Objective
needed for: all
---
# Ranking hinge

## Purpose
Says how wrong the distances are. What has to be nearer, has to be nearer. Which distances are compared is up to the example (`specs/core/requests.md`).

## Promises
- **HINGE-1** The loss is that of the equation in 3.5.2: how much nearer the wrong one is than the right one, for every comparison. Every pair in the wrong order counts fully, so a task with many candidates gives more of them. Nothing is divided by their number (Valentin, 27 December 2026).
- **HINGE-2** The loss and its gradient are zero once a comparison holds, however small the difference.
- **HINGE-3** Dropped: comparisons only name candidates that were asked for.
- **HINGE-4** There is one loss per comparison. Adding them up is left to whoever trains.
- **HINGE-5** There is no margin unless one is passed. With a margin, the right answer has to be nearer by that distance.

## Not included
- How all comparisons of a batch are added: FIT-8.

## Open questions
- **Do ranks need a margin?** Without one, a model that gives every segment the same place has no loss: `docs/design-checks.md`, 8.24.
- Should the margin leave the code? There shouldn't be any in general (Valentin, 26 December 2026), and no experiment uses one.
