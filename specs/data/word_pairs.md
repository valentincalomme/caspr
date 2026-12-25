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
- **WORD_PAIRS-9** Dropped: broad words may be in every split (Valentin, 25 December 2026), see WORD_PAIRS-11.
- **WORD_PAIRS-10** A pair that belongs to two splits is left out and counted.
- **WORD_PAIRS-11** No pair occurs in two splits, in either order or in another language.
- **WORD_PAIRS-12** A word with nothing narrower, such as "dog", occurs in one split only, in any language. A broad word, such as "animal", may occur in all of them.
- **WORD_PAIRS-13** A pair of a broader and a narrower word belongs to the split of the narrower one, so no "is a" pair is lost.

## Not included
- A real source of words. The list in `src/caspr/data/few_words.py` is made up, and only there to test with.
- Synonyms, until an experiment uses them.
- Lists that are too long to compare every word with every other. That can be solved once the source is known.
- Words that often appear near each other but are of another kind, the hard negatives that `docs/experiments.md` names for same kind. They need counts from a corpus.

## Open questions
- Which source of word pairs?
- What happens to words with several meanings, such as "bank", or "kind" in Dutch and English? A real source will have many. Leaving them out is the simplest, choosing a meaning is the same question as in issue 25.
