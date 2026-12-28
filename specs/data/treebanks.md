---
id: TREEBANKS
built: yes
code: src/caspr/data/treebanks.py
thesis: none
needed for: B
---
# Treebanks

## Purpose
Reads one treebank of Universal Dependencies per language, for all ten. They say of every word which class it has, such as noun or verb.

## Promises
- **TREEBANKS-1** A word has its class at the stretch where it stands in the original text. So Chinese and Japanese words have one too, although no spaces show where they are.
- **TREEBANKS-2** Two words that are written as one, such as `du` for `de le` in French, have several classes. Nothing is said about them.
- **TREEBANKS-3** A sentence whose words are not in its text is dropped with that reason. In release 2.16 there are none in our ten treebanks.
- **TREEBANKS-4** A noun, or a word that goes with one, such as an article or an adjective, has its case at the same stretch. A form that can be two cases, as many pronouns in Spanish, has none.

## Not included
- More grammar: number, tense, and which word depends on which. The files have it (`docs/datasets.md`). The gender of nouns is in `specs/data/inflection.md`.
- The official parts. All three are read and divided by our own rule.

## Open questions
- **Arabic loses the most** by leaving out words that are written as one, because `and` and `the` are often attached there. The other option is a class of its own for them.
