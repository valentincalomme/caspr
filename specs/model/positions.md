---
id: POSITIONS
built: yes
code: src/caspr/model/positions.py
thesis: 3.3.2 Positions
needed for: all
---
# Positions

## Purpose
Lets attention see where tokens start and end, and in which segment, by rotating queries and keys. The tokens themselves stay unchanged. Segments have to know that they don't continue each other, but still belong together (Valentin, 27 December 2026), and there are three ways to compare.

## Promises
- **POSITIONS-1** Attention only depends on differences: moving all tokens by the same distance changes nothing.
- **POSITIONS-2** One part of the rotation follows the start and an equal part the end.
- **POSITIONS-3** Rotating does not change the length of a vector.
- **POSITIONS-4** "Running on": a segment goes on counting where the one before it stopped.
- **POSITIONS-5** "Numbered": every segment starts at 0, and a quarter of the rotation follows the number of the segment. The whole input has number 0.
- **POSITIONS-6** "Related": every segment starts at 0, and every head learns how much it prefers the same segment, an earlier one, a later one, or the whole input.

## Not included
- A mix of start and end that every head learns itself, which `docs/research.md`, 3.2 lists under Revisit.

## Open questions
- **Which of the three?** To be chosen by Valentin. "Numbered" and "related" did equally well on made-up data, and "running on" failed one task: `docs/design-checks.md`, 8.23. A random number per segment also worked there, and is not built. The settings use "related" until then.
