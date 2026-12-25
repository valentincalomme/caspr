---
id: SEGMENTS
status: proposed
built: yes
code: src/caspr/data/segments.py
thesis: 3.3.1 Characters and Spans
needed for: all
---
# Input from segments

## Purpose
Turns one or more texts into a single input. How that is done can be replaced, because experiment A compares ways to do it.

## Promises
- **SEGMENTS-1** Every character is a token of length one, in the order of the text.
- **SEGMENTS-2** Every segment is a token that covers exactly its own characters.
- **SEGMENTS-3** Positions run on from one segment to the next, without a gap.
- **SEGMENTS-4** A segment without text is an error.
- **SEGMENTS-5** `LastSegmentInput` gives the same input as if only the last segment existed. It is the control that hides the first sentence.

## Not included
- A separator character, or both together. Experiment A needs them, as other classes with the same protocol.
- Changes to the text, such as lower case. That belongs to the dataset.

## Open questions
- None.
