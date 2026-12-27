---
id: POSITIONS
built: yes
code: src/caspr/model/positions.py
thesis: 3.3.2 Positions
needed for: all
---
# Positions

## Purpose
Lets attention see where tokens start and end, and in which segment, by rotating queries and keys. The tokens themselves stay unchanged. Segments have to know that they don't continue each other, but still belong together (Valentin, 27 December 2026), and Valentin chose a number per segment for that. The other two ways are there to compare with.

## Promises
- **POSITIONS-1** Attention only depends on differences: moving all tokens by the same distance changes nothing.
- **POSITIONS-2** One part of the rotation follows the start and an equal part the end.
- **POSITIONS-3** Rotating does not change the length of a vector.
- **POSITIONS-4** "Running on": a segment goes on counting where the one before it stopped.
- **POSITIONS-5** "Numbered": every segment starts at 0, and a quarter of the rotation follows the number of the segment. The whole input has number 0.
- **POSITIONS-6** "Related": every segment starts at 0, and every head learns how much it prefers the same segment, an earlier one, a later one, or the whole input.

## Not included
- A random identity per segment. It did as well on made-up data, but says nothing about their order.
- A mix of start and end that every head learns itself, which `docs/research.md`, 3.2 lists under Revisit.

## Open questions
- **More segments than in training.** A model that saw two or three segments handled five (`docs/design-checks.md`, 8.23). More than that was not tested.
