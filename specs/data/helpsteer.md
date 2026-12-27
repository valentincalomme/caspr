---
id: HELPSTEER
built: yes
code: src/caspr/data/helpsteer.py
thesis: none
needed for: B, C
---
# HelpSteer

## Purpose
Reads two datasets in which people judged the answers of language models. Judging them is the third core experiment (Valentin, 27 December 2026). HelpSteer2 has scores, in English. HelpSteer3 says which of two answers is better, in several languages. Which research question this answers is still open (`docs/status.md`).

## Promises
- **HELPSTEER-1** A record is one prompt and two answers to it. The prompt has the name `segment:prompt`, and both answers `segment:answer`.
- **HELPSTEER-2** In HelpSteer2, each answer has a score from 0 to 4 on five criteria: helpfulness, correctness, coherence, complexity and verbosity. Each is there as a choice and as a rank, so a task can ask for the score or only for the order.
- **HELPSTEER-3** A score that is one off counts as closer than a score that is two off.
- **HELPSTEER-4** In HelpSteer3, the preferred answer has the higher rank. If nobody prefers one, the ranks are equal and there is nothing to ask.
- **HELPSTEER-5** HelpSteer3 is read in one language at a time: English, Dutch, French, German, Spanish, Chinese or Japanese. Prompts about code are left out.
- **HELPSTEER-6** Conversations of several turns are dropped with that reason.

## Not included
- How strongly an answer is preferred, what each person said, and their reasons.
- The official parts. Both files are read, and divided by our own rule: a text is never in two splits.
- Lower case, unlike SICK and MASSIVE: how something is written is part of how good it is.

## Open questions
- **How long may a text be?** In practice we focus on shorter ones (Valentin, 27 December). The setting `longest` holds for every single text. Records with their three texts all within it:

  | Longest | HelpSteer2 | HelpSteer3, English |
  |---|---|---|
  | 500 | 468 | 984 |
  | 1,000 | 1,323 | 2,441 |
  | no limit | 7,565 | 12,043 |

  The settings use 1,000, as a proposal.
- **Dutch.** 22 comparisons are left at 1,000 characters. That is too few to train on, and also too few for a reliable test.
- **Both datasets together.** 151 prompts are in both. If one model learns from both, such a prompt can be for training in one and for testing in the other.
