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
- **BATCH-3** A token with features is refused, as long as no merge can use them. They are never ignored silently.

## Not included
- Which examples are in a batch. That is for the sampler.
- Several tasks on one input. Every row has one task, although the reader can already handle more.

## Open questions
- None.
