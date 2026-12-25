---
id: PAIRS
status: proposed
built: yes
code: src/caspr/data/pairs.py
thesis: 3.4.4 Tasks about Two Texts
needed for: all
---
# Sentence pairs

## Purpose
What every dataset for entailment is turned into, and the count of what came in and what was left out.

## Promises
- **PAIRS-1** Every line of a source becomes a pair or is dropped with a reason. Nothing disappears silently.
- **PAIRS-2** Every pair and every dropped line can be traced to its source, its item and its line.
- **PAIRS-3** The report counts the pairs per language, split and answer, and the dropped lines per reason.
- **PAIRS-4** Examples come in the order of their pairs, so that an example can be traced as well.

## Not included
- Filters. No experiment leaves out usable pairs yet.
- Other kinds of examples, such as one text with a label.

## Open questions
- None.
