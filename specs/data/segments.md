---
id: SEGMENTS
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
- **SEGMENTS-3** Every segment has positions of its own, which start at 0. How attention relates two segments is up to the model: `specs/model/positions.md`.
- **SEGMENTS-4** A segment without text is an error. One that consists of a placeholder has text, because a placeholder has a length.
- **SEGMENTS-5** `LastSegmentInput` gives the same input as if only the last segment existed. It is the control that hides the first sentence.

## Not included
- A separator character, or both together. Experiment A needs them, as other classes with the same protocol.
- Hiding characters behind a placeholder: TASKS-8. A placeholder for a word: `specs/data/placeholders.md`.
- Changes to the text, such as lower case. That belongs to the dataset.

## Open questions
- None.
