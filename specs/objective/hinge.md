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
- **HINGE-2** The loss and its gradient are zero once two distances are separated in the right order (HINGE-5).
- **HINGE-3** Dropped: comparisons only name candidates that were asked for.
- **HINGE-4** There is one loss per comparison. Adding them up is left to whoever trains.
- **HINGE-5** Two distances are separated if they differ by at least epsilon, which is 0.001 unless another one is passed. There is no margin beyond that (Valentin, 27 December 2026). With no epsilon, equal distances would give no loss, and a model that gives every input the same place would have nothing to learn: `docs/design-checks.md`, 8.24.

## Not included
- How all comparisons of a batch are added: FIT-8.

## Open questions
- **How large is epsilon?** 0.0001, 0.001 and 0.01 all worked on one made-up task. Built with 0.001.
