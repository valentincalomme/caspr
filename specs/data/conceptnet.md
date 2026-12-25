---
id: CONCEPTNET
status: proposed
built: yes
code: src/caspr/data/conceptnet.py
thesis: none
needed for: A, B, C
---
# ConceptNet

## Purpose
Reads from ConceptNet 5.7 which words are translations of each other. Valentin chose it together with Wordnet (25 December 2026).

## Promises
- **CONCEPTNET-1** Translations between two languages are found, whichever of the two comes first in the file.
- **CONCEPTNET-2** Words that are marked as something else than a noun are left out. Words without a mark are kept.
- **CONCEPTNET-3** The file of 500 MB is only gone through once for every pair of languages. What was found is kept next to it, and never used for another version of the file or the code.

## Not included
- Its "is a" links. In Dutch there are 1,350, and among them are "een koe" (a cow) is a "hond" (dog) and "hond" is a "gebouw" (building). The English ones partly come from WordNet, which we read directly.

## Open questions
- None.
