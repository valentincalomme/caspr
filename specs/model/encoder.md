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
- **ENCODER-5** Token vectors are first multiplied by the square root of their size, so that a vector of length 1 gets numbers of about 1. Otherwise what the layers add drowns out the token itself. Only the encoder sees this: the comparison with candidates uses length 1.

## Not included
- The size of the model. It is given from outside.

## Open questions
- None.
