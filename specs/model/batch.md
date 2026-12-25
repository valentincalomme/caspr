---
id: BATCH
status: proposed
built: yes
code: src/caspr/model/batch.py
thesis: none
needed for: all
---
# Batches

## Purpose
Turns requests into tensors. The last step that knows tokens, and the first that knows PyTorch.

## Promises
- **BATCH-1** Shorter inputs are filled up, and what was filled up is marked as absent.
- **BATCH-2** Requests with different candidates fit in one batch. Every candidate appears once, and is only allowed where it was asked for.
- **BATCH-3** Dropped: features are now passed on. A merge that can't use them refuses them, see IDENTITY-4.
- **BATCH-4** Every feature is passed on with its role, polarity and weight, grouped by role and key, at every level.
- **BATCH-5** A token that occurs more than once is listed once, so that it is merged once.
- **BATCH-6** A group in which every weight is 0 is an error, because it has no average.
- **BATCH-7** Moving a batch to another device moves all of its tensors, those of the features included.

## Not included
- Which examples are in a batch. That is for the sampler.
- Several tasks on one input. Every row has one task, although the reader can already handle more.

## Open questions
- None.
