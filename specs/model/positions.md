---
id: POSITIONS
status: proposed
built: yes
code: src/caspr/model/positions.py
thesis: 3.3.2 Positions
needed for: all
---
# Positions

## Purpose
Lets attention see where tokens start and end, by rotating queries and keys. The tokens themselves stay unchanged.

## Promises
- **POSITIONS-1** Attention only depends on differences: moving all tokens by the same distance changes nothing.
- **POSITIONS-2** Half of the rotation follows the start and the other half the end.
- **POSITIONS-3** Rotating does not change the length of a vector.

## Not included
- A mix of start and end that every head learns itself, which `docs/research.md`, 3.2 lists under Revisit.

## Open questions
- None.
