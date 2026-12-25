---
id: ENCODER
status: proposed
built: yes
code: src/caspr/model/encoder.py
thesis: 3.3.4 The Encoder
needed for: all
---
# Encoder

## Purpose
Reads the input once, without knowing the task.

## Promises
- **ENCODER-1** What was filled up in a batch has no influence on the tokens that are there.
- **ENCODER-2** Every token can be influenced by every other token of its input.
- **ENCODER-3** The order of the tokens in the array makes no difference. Only their start and end do.
- **ENCODER-4** Every layer has its own weights.

## Not included
- The size of the model. It is given from outside.

## Open questions
- None.
