---
id: WORD_PAIRS
status: proposed
built: yes
code: src/caspr/data/word_pairs.py
thesis: 3.4.4 Tasks about Two Texts
needed for: A, B, C
---
# Word pairs

## Purpose
Makes yes/no tasks about two words from one list of words and concepts. A cheap source of training examples that may help NLI (`docs/experiments.md`, 4).

## Promises

**The words**
- **WORD_PAIRS-1** How two words are linked follows from their concepts only: the same, broader, narrower, a sibling (which shares a directly broader concept), distant (which shares one further up), or none of these.
- **WORD_PAIRS-2** A text with two different concepts is an error, whatever the language, because a pair would then have two answers.

**The tasks**
- **WORD_PAIRS-3** Translation, same kind and "is a" are three entries of data, and the code has no branch for any of them.
- **WORD_PAIRS-4** Every pair for which the answer is yes is there, in both orders if the answer is yes in both.
- **WORD_PAIRS-5** Every hard negative is there: for "is a" the same pair reversed, for translation a sibling in the other language, for same kind a broader or narrower word.
- **WORD_PAIRS-6** The number of other negatives is a given number per yes, as far as there are enough, and the same seed gives the same ones.
- **WORD_PAIRS-7** A pair whose answer is not clear is left out and counted: words that are only distantly of the same kind.
- **WORD_PAIRS-8** Each relation names the roles that would give its answer away, so that they can be hidden (`specs/data/features.md`, FEATURES-10).

**The split**
- **WORD_PAIRS-9** No word of one split occurs in another, in any language.
- **WORD_PAIRS-10** A pair of which the concepts are in different splits is left out and counted.

## Not included
- A real source of words. The list in `src/caspr/data/few_words.py` is made up, and only there to test with.
- Synonyms, until an experiment uses them.
- Lists that are too long to compare every word with every other. That can be solved once the source is known.
- Words that often appear near each other but are of another kind, the hard negatives that `docs/experiments.md` names for same kind. They need counts from a corpus.

## Open questions
- Which source of word pairs?
- What happens to words with several meanings, such as "bank", or "kind" in Dutch and English? A real source will have many. Leaving them out is the simplest, choosing a meaning is the same question as in issue 25.
- WORD_PAIRS-10 costs most of the "is a" pairs in a small split: with 10% of the concepts in the test set, about 1% of those pairs has both words there. Alternative: keep a broader word such as "animal" in every split, and only ask that the narrower one is new.
