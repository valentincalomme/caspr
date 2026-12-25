---
id: LEXICON
status: proposed
built: yes
code: src/caspr/data/lexicon.py
thesis: none
needed for: A, B, C
---
# Choosing words

## Purpose
Makes one list of English and Dutch nouns with their concepts, for the tasks in `specs/data/word_pairs.md`. Wordnet says what a word means and what is broader. ConceptNet and Wordnet both give Dutch words.

## Promises
- **LEXICON-1** The list has the most common English nouns of one word, as counted by WordNet.
- **LEXICON-2** Nouns that say too little, such as "object" or "act", are left out. These have fewer than five steps above them.
- **LEXICON-3** Every noun gets one meaning: its most common one, or nouns with several meanings are left out altogether. A setting decides.
- **LEXICON-4** Broader concepts without a noun in the list are skipped. So "dog" and "cat" share "animal", also when "canine" is not in the list.
- **LEXICON-5** The first source with a Dutch word for a noun decides, and the next ones only fill gaps. A setting gives the order.
- **LEXICON-6** A Dutch word that fits several nouns goes with the most common one.
- **LEXICON-7** A Dutch word that is written like an English noun with another meaning, such as "kind", is left out. How many there are is recorded with every run.

## Not included
- Words chosen because they are in SICK. That would fit the training data to the test.

## Open questions
- **Is the most common meaning the right choice?** The alternative is built as well. Leaving out nouns with several meanings avoids wrong ones, but also loses "dog", "man" and "ball".
- **Does ConceptNet come first?** With Wordnet first there are more Dutch words, but also many rare and rude ones for people.
- **Is "same kind" useful for people?** Everything directly under "person" counts as the same kind, such as a judge and an American.
