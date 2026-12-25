---
id: WORDNET
status: proposed
built: yes
code: src/caspr/data/wordnet.py
thesis: none
needed for: A, B, C
---
# Wordnet

## Purpose
Reads nouns from the Open Multilingual Wordnet 2.0, which holds wordnets of many languages in one format. Valentin chose it together with ConceptNet (25 December 2026).

## Promises
- **WORDNET-1** Every noun comes with all of its meanings, in the order of the file, in lower case. Other kinds of words are left out.
- **WORDNET-2** Every meaning has the number of times it was seen in the texts that WordNet counted, and 0 if that is not given.
- **WORDNET-3** What is directly broader is read for every concept.
- **WORDNET-4** A concept has the same name in every language.

## Not included
- Verbs, adjectives, and relations other than "is a".
- German. Its wordnet is a separate project with another format of names, and lacks words such as "Hund" for "dog".

## Open questions
- None.
