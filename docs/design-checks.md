# CASPr design checks (Settled as part of the paper and the code)

The basis for Appendix A: 8.1 becomes A.1, and so on. The numbers start with 8 because this was section 8 of `docs/experiments.md`, and other documents refer to them. The scripts are in `design_checks/`.

Small tests that decide how one part of the model works. In the paper: one sentence with the result where Section 3 makes the choice, and the tables in an appendix.

**Rules**
- They show that a mechanism works on made-up data. They never support a claim about language, or a research question.
- Write down the options first, and what result would change the choice.
- Include a control that should fail.
- If an option loses, check whether it only needs more training.
- Report what the test favors.
- Comparisons between versions become experiments in the library, on real data where possible (Valentin, 26 December). Which ones are built, and what happens to each script: `docs/implementation.md`, 8.12.

**Where a check fits:** positions (done), query (done), merging key, value and features (done), negation (done), feature dropout (done, rates open), length of placeholders (done), whether spans must be declared (done), distance and margin.

## 8.1 Positions (22 December 2026, `positions.py`)
Made-up text of 60 characters, with phrases (with gaps between them), segments and placeholders in one sequence, in random array order. Two layers, 750 steps, two seeds. Accuracy in %, as seed 1 / seed 2:

| Position used | Which phrase am I in | Which segment am I in | Next character | Character after a placeholder |
|---|---|---|---|---|
| Start and end | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Start only | 80 / 79 | 100 / 100 | 100 / 100 | 100 / 100 |
| Middle only | 78 / 78 | 97 / 97 | 100 / 100 | 100 / 100 |
| None | 49 / 50 | 45 / 45 | 8 / 9 | 11 / 10 |

- With texts of 100 characters, never seen in training and with longer phrases, start and end drops to 86 / 85 on phrases and 99 / 94 on segments. So train on varied lengths.
- It shows the mechanism works. It says nothing about real language.
- Placeholders had a length of 0 here. Section 8.5 replaces that choice.

## 8.2 How the task and the anchor form a query (22 December 2026, `query.py`)
The same kind of text. The encoder runs once and doesn't see the question. A query asks one of five questions about a character, phrase or segment: its phrase label, its segment label, its first character, its last character, or the character after it. Accuracy in %, mean over the five questions and two seeds:

| Query | 100 steps | 400 steps | 2,000 steps | New question |
|---|---|---|---|---|
| Task, placed at the anchor's start and end | 95 | 100 | - | 100 |
| Both: task mixed with the anchor's vector, and placed | 70 | 100 | - | 100 |
| Task and anchor's vector through a linear layer | 38 | 83 | 100 | 9, and 6 after 2,000 steps |
| Task plus the anchor's vector | 31 | 76 | - | 6 |
| Control: task only, no anchor | - | 25 | - | 9 |

- **New question:** after training, the encoder is frozen, and the model learns "which character comes before it?" in 150 steps. Only the task token and the projection are trained. Guessing gives 5.
- Training only the new task token wasn't enough for any version (at most 16).
- The placed query also answers questions about intervals that no token in the input declares (100 after 400 steps).
- **What the test favors:** all questions are about places in the text, which suits placed queries. The versions without a place also have no positions in the cross-attention.
- **Not measured:** whether learning the new question hurts the old ones. That is experiment C.

## 8.3 How key, value and features merge (22 December 2026, `fusion.py`)
Made-up "languages" with three features each (family, script, order) and a signature of their own. A text shows symbols of both. The nearest of 38 label vectors is the answer. Eight labels never occur in training and are described by features only, in new combinations. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Merge | Known labels | New labels | New labels, value hidden in 30% of training | Structure before training |
|---|---|---|---|---|
| Weighted sum | 98 | 66 (54-73) | 80 (76-86) | 0.62 |
| Gate | 98 | 53 (46-60) | 81 (79-85) | 0.22 |
| Attention over features | 98 | 48 (40-53) | 81 (79-84) | 0.18 |
| Small network | 98 | 66 (59-71) | 74 (71-80) | 0.12 |
| Control: no features | 98 | 0 | - | 0 |

- **Structure before training:** rank correlation between the number of shared features and the similarity of two label vectors.
- **Twins**, labels with identical features, stay apart in every version (96 to 97).
- **A new label with a random value of its own** instead of none, with hiding: sum 52, gate 54, attention 25, network 59. Without hiding: sum 30, gate 7, attention 2, network 29.
- **Declared weights:** moving weight from one feature to another moves the vector the right way in every step for sum, gate and attention. For the network it is about chance (47).
- **What the test favors:** the texts are made by adding up features, which suits a sum. It has no feature combinations with a meaning of their own.
- **Correction made on the way:** attention first started from random weights while the gate didn't. The table has the fair version.

## 8.4 How a role reaches the vector (22 December 2026, `roles.py`)
Labels are pairs such as (source French, target Dutch), merged with the sum. A quarter of the 56 pairs never occurs in training. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Role | Known pairs | New pairs |
|---|---|---|
| Ignored (control) | 57 | 20 (13-30) |
| Added as a vector | 56 | 23 (16-33) |
| One gate per role, nothing else | 95 | 71 (68-74) |
| One gate per number in the vector, per role | 98 | 88 (86-89) |
| Multiplied, number by number, without limits | 98 | 91 (90-92) |
| Rotation per role | 98 | 93 (92-93) |
| Rotation and a gate per role | 98 | 93 (92-94) |
| Matrix per role | 98 | 95 (95-95) |

Ignoring or adding the role gives a pair and its reverse the same vector, so the model can't tell them apart.

## 8.5 How long a placeholder should be (22 December 2026, `placeholders.py`)
A made-up text is a row of six items, either filler words or slots that hold a word of some category. Half of the items follow each other without a space. The questions "which category is the slot before / after this one?" are only trained on templates, where slots are placeholders. Real text is only trained with other questions. The test asks the before / after questions about real text, with words of 2 to 12 characters (7 on average). 500 steps, three seeds, accuracy in %, guessing 12.5, lowest and highest in brackets:

| Length of the placeholder | On templates | On real text | Only short words (2 to 4) | Only long words (10 to 12) |
|---|---|---|---|---|
| 0 | 63 | 33 (28-36) | 28 | 31 |
| 1 | 98 | 29 (22-39) | 37 | 19 |
| Average (7) | 100 | 81 (78-84) | 44 (42-46) | 90 (86-95) |
| Drawn from the lengths of real words | 99 | 85 (72-94) | 72 (62-78) | 81 (66-91) |
| Control: trained on real text directly | 99 | 99 | 94 | 98 |

- **Length 0** loses the order of neighbors. With a space between all items it does work on templates (96), but not on real text (33).
- **Length 1** keeps the order, but real words then lie further apart than anything seen in training.
- Average and drawn are too close to call overall, and the drawn length varies a lot between seeds.
- **What the test favors:** the drawn lengths come from exactly the lengths used in the test. In real data the two will differ.
- **The gap to the control stays** (85 against 99). So mixing in some real examples remains useful.

## 8.6 Many features on one token (22 December 2026, `feature_count.py`)
Same setup as 8.3 with the weighted sum and values hidden in 30% of training, now with more features per label and slightly longer texts. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Features per label | Twins, any version | New, summed | New, divided by the root of the number | New, averaged |
|---|---|---|---|---|
| 3 | 99 | 88 (83-92) | 87 (82-92) | 88 (85-93) |
| 8 | 99 | 37 (21-54) | 42 (28-56) | 47 (34-63) |
| 16 | 99 | 10 (4-19) | 14 (7-25) | 20 (14-31) |

- **The question was** whether a token's own value drowns among many features. It doesn't: twins, labels with identical features, stay apart.
- **The drop for new labels** is at least partly made by the test. The same amount of text is spread over more features, so each one shows up less often. Don't read it as "more features are worse".
- Averaging looks slightly better with many features, but the ranges overlap.

## 8.7 Groups by role and key, with a gate per group (22 December 2026, `groups.py`)
Made-up "languages" with five groups of features: has family, has script, has founder, similar_to one to four languages, borrows_from one to four languages. 48 known labels and 8 new ones, described by features only. In one world all groups show up equally in the texts. In the other, family shows up a lot, script and similar_to a little, founder and borrows_from never. Accuracy in % on new labels, mean of five seeds, lowest and highest in brackets. Known labels are at 96 to 100 everywhere.

| Merge | All groups matter equally | Some groups don't matter |
|---|---|---|
| Weighted sum of all features | 70 (56-82) | 30 (13-39) |
| One gate over all features (earlier design) | 70 (56-81) | 29 (13-38) |
| Groups, averaged, no gate | 84 (78-92) | 39 (33-48) |
| **Groups, averaged, gate per group that sees the kinds** | 84 (77-91) | 58 (50-63) |
| The same, gate also sees values and content | 83 (75-92) | 59 (54-65) |
| The same, a gate for every number in the vector | 85 (79-92) | 53 (44-65) |

- **A new label with a random value of its own:** 16 for the sum, 46 for the gate that sees kinds (some groups don't matter).
- **Gate values, some groups don't matter:** family 0.70, script 0.68, founder 0.58, similar_to 0.92, borrows_from 0.16. Founder should be close to zero and isn't.
- **All versions hid a label's own value in 30% of the steps.** Dropout is now future work, so 8.15 repeats the main comparison without it. Use those numbers in the appendix.
- **It replaces the conclusion of 8.3.** There every group had exactly one feature and all mattered equally, so grouping and gating had nothing to gain.
- **What the test favors:** relevance is set per group in the made-up texts, which is exactly what a gate per group can learn. And there is only one task, so the gate never has to compromise.

## 8.8 How key and value form the identity (23 December 2026, `identity.py`)
Three label sets (languages, nationalities, topics), each with its own table of values, 20 known and 6 new labels per set, three features per label. A text shows one label from every set, and the question asks for one of them, using the key's own vector. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Identity | Known, own set | New, own set | New, compared with all three sets |
|---|---|---|---|
| Key + value | 97 | 68 (65-73) | 66 (64-71) |
| Value only | 97 | 68 (64-74) | 67 (63-74) |
| Value, with the key as a gated feature | 97 | 68 (64-73) | 67 (64-71) |
| Half key, half value | 97 | 69 (64-74) | 68 (64-74) |
| Small network | 97 | 69 (64-75) | 68 (64-74) |

- **No difference.** The choice can be made on simplicity.
- **Limit:** every label had three features that only occur in its own set, so the features already tell which set it belongs to.

**The same without any features** (`identity.py nofeatures`), known labels only, because nothing is known about a new label:

| Identity | Own set | Compared with all three sets, never trained |
|---|---|---|
| Key + value | 98 | 64 (56-75) |
| Value, with the key as a gated feature | 98 | 87 (84-91) |
| Value only | 98 | 92 (90-93) |
| Half key, half value | 97 | 95 (93-96) |
| Small network | 97 | 97 (96-97) |

- Tokens work without features: within their own set all versions are equal.
- The plain sum is the weakest once labels of different sets are compared. In CASPr a task normally names its set, so this is a safety margin and not a daily case.

## 8.9 How many levels of features (23 December 2026, `depth.py`)
56 made-up languages. A language has a family and a script, and is similar to two others of its family, so there are loops. A family is part of a branch and has a sound type. Eight new languages belong to families that never occur in training. Accuracy in %, mean of five seeds, lowest and highest in brackets, guessing 2:

| Levels | Known languages | New languages in a new family |
|---|---|---|
| 0, no features | 97 | 2 (1-4) |
| 1 | 97 | 20 (12-31) |
| 2 | 97 | 86 (79-92) |
| 3 | 97 | 87 (80-93) |
| 4 | 97 | 87 (79-92) |
| 6 | 97 | 88 (80-93) |

- **Loops are harmless,** and tokens don't become more alike with more levels, a known risk in graph networks. A likely reason is that every level adds the token's own identity again.
- **What the test favors:** what tells a new family apart sits exactly two steps away, so one level can't succeed by design.

## 8.10 Do features matter less with more data? (23 December 2026, `amount.py`)
The made-up languages of 8.3, 30 known labels with three features each, and a fixed number of training texts per label. Accuracy in % on new texts for known labels, mean of five seeds, lowest and highest in brackets, guessing 3:

| Texts per label | With features | Without |
|---|---|---|
| 1 | 55 (52-60) | 38 (34-45) |
| 3 | 78 (73-81) | 71 (69-73) |
| 10 | 91 (91-92) | 90 (89-90) |
| 30 | 96 (96-96) | 95 (95-96) |
| 100 | 97 (97-98) | 97 (97-97) |
| 1,000 | 98 (98-98) | 98 (98-98) |

- Features help when data is scarce, and stop mattering for known labels when there is enough.
- This is the pattern that experiment A should look for in real language. It is not evidence for it: the texts were made so that features carry real information.

## 8.11 Group gate, number gate, or a standard graph network (23 December 2026, `groups.py`)
The setup of 8.7, now with fewer and more known labels, and with R-GCN as an alternative (one matrix per kind of group, one for the token itself, no gates). Accuracy in % on eight new labels, mean of five seeds, lowest and highest in brackets:

| Merge | Some groups don't matter, 16 known labels | 48 | 150 | All groups matter, 48 |
|---|---|---|---|---|
| Group gate | 33 (18-52) | 59 (52-63) | 58 (55-60) | 84 (77-91) |
| Number gate | 31 (18-52) | 53 (44-65) | 58 (54-62) | 85 (79-92) |
| Number gate, separate row per kind of group | 29 (16-55) | 43 (37-54) | 51 (48-55) | 84 (78-91) |
| R-GCN | 35 (24-62) | 52 (45-63) | 56 (53-63) | 88 (82-91) |

Without rotation, 48 known labels:

| Merge | Some groups don't matter | All groups matter |
|---|---|---|
| Group gate | 57 (51-62) | 82 (72-92) |
| Number gate | 53 (43-64) | 86 (80-91) |

- Group gate, number gate and R-GCN can't be told apart here. The ranges overlap in every column.
- Computing gates from the kinds is better than learning a separate row for every kind of group.
- Rotation makes no difference in this test. It did in 8.4, where only the role tells two features apart.
- With 150 known labels there are more labels to confuse a new one with, so compare within a column, not between columns.

## 8.12 Is "not" needed in a question? (23 December 2026, `negation.py`)
Twenty labels. Each made-up text has equally strong evidence for the right label X and a wrong one, Z. The task token carries hints. Accuracy in %, mean of five seeds, lowest and highest in brackets. "Never excluded before" means that the label appears as Z in training texts, but no hint ever excluded it.

| Hint | Minus sign | A "not" role with its own gates | A "not" role that rotates |
|---|---|---|---|
| None | 49 | 48 | 49 |
| X or Y | 100 | 100 | 100 |
| X or Y, and not Z | 100 | 100 | 100 |
| Not Z | 99 | 99 | 99 |
| Not Z, never excluded before | 99 (99-99) | 68 (59-78) | 60 (40-73) |
| All nineteen others | 99 | 99 | 99 |

- **No hint, but Z removed from the possible answers:** 99.
- **"Not Z" adds nothing to "X or Y".** It helps only when nothing positive is known, and then there are two ways without negation: list all others, or remove Z.
- **Why the minus carries over:** it is the exact opposite of a positive hint, so what the model learns about one also holds for the other. A minus is a rotation by 180 degrees, but a model that has to learn the angle doesn't find that by itself.
- A minus plus a separate learned "something is excluded" vector did the same as a minus.
- **Correction made on the way:** in a first version, the held-out labels never appeared as wrong answers in training, which taught the model to always pick them.
- **What the test favors:** the hints are always true, and the list of labels is closed.
- **For the steering experiments (D):** always include "remove the label from the list" as a baseline for excluding.

## 8.13 Dropping groups of features during training (25 December 2026, `dropout.py`)
The made-up languages of 8.7 with the number gate, 48 known and 8 new labels, five groups of features. *Drop* leaves out each group of each label with the given chance per step. *Hide* leaves out the label's own value. Accuracy in %, mean of five seeds, lowest and highest in brackets, all groups matter:

| Hide | Drop | Known, 2 of 5 groups missing | Known, no features | New | New, 2 groups missing |
|---|---|---|---|---|---|
| 0 | 0 | 89 (87-92) | 78 (74-85) | 75 (65-81) | 38 (25-48) |
| 0 | 10% | 99 (99-100) | 99 (99-100) | 30 (19-36) | 12 (9-15) |
| 0 | 30% | 100 (100-100) | 100 (100-100) | 1 (0-2) | 0 (0-0) |
| 30% | 0 | 83 (81-85) | 64 (60-72) | 84 (78-92) | 47 (39-62) |
| 30% | 10% | 98 (96-98) | 99 (98-99) | 73 (58-84) | 48 (37-60) |
| 30% | 30% | 99 (99-100) | 100 (100-100) | 67 (61-74) | 50 (38-58) |
| 50% | 10% | 97 (96-98) | 97 (97-98) | 72 (55-80) | 48 (36-59) |

- Known labels with all features are at 100 everywhere.
- Group dropout does what it should for known labels. Without hiding, the model learns to rely on the name alone.
- Where some groups don't matter, the same pattern: new labels 46 without either, 0 with 30% group dropout, 52 with 30% hiding, 20 with both.
- **Limit:** labels only. Dropout on the features of input tokens was not tested.

## 8.14 Sentiment as one feature on a scale (25 December 2026, `spectrum.py`)
Made-up texts mix positive and negative symbols. Five possible labels: -1, -0.5, 0, 0.5, 1. Training only has -1, 0 and 1, and the test has all five. Accuracy in %, mean of ten seeds:

| Labels described by | Overall, 3 / 30 / 300 texts per label | The two new labels |
|---|---|---|
| Their own names | 48 / 60 / 61 | 2 / 4 / 3 |
| Two features, positive and negative (0 to 1) | 50 / 64 / 64 | 2 / 11 / 9 |
| One feature from -1 to 1, on the whole vector | 62 / 71 / 74 | 60 / 73 / 59 |
| One feature from -1 to 1, on the value half only | 70 / 83 / 75 | 63 / 77 / 50 |

- One scale places labels it has never seen, and its mistakes are smaller (average distance 0.09 to 0.20, against 0.18 to 0.33).
- **The price:** on the three known labels it is less accurate (87 against 98 to 99 with 30 texts per label), because it now also considers the labels in between. The other two hardly ever choose those.
- New labels vary a lot between seeds (43 to 81 for the best version, lower with 300 texts).
- **What the test favors:** the made-up sentiment really is one straight scale. Real sentiment can be mixed.
- **Candidate for a real experiment:** train on very negative, neutral and very positive reviews, test on the ones in between.

## 8.15 The merge without any dropout (25 December 2026, `groups.py ... hide=0 norotation=1`)
Same as 8.7 and 8.11, but a label's own value is never hidden, and roles don't rotate. This is the design as it stands. Accuracy in % on new labels, mean of five seeds, lowest and highest in brackets. Known labels are at 97 to 100.

| Merge | All groups matter | Some groups don't matter |
|---|---|---|
| Weighted sum of all features | 60 (53-74) | 24 (12-33) |
| Groups, averaged, no gate | 73 (63-80) | 32 (21-39) |
| **Groups, averaged, number gate (our design)** | 77 (68-84) | 47 (32-61) |
| R-GCN | 85 (83-88) | 52 (39-64) |

- The order of the options is the same as before: grouping helps, gates help more when some groups are useless.
- R-GCN is slightly ahead here, and less sensitive to the seed. With hidden values the two were equal (8.11). A possible reason is that its matrix also transforms the token's own identity. Not tested.
- So the reason to prefer our merge is that it is simple and can be followed, not that it scores higher.

## 8.16 Do words have to be declared? (25 December 2026, `spans.py`)
A made-up text is eight words from a lexicon of 60. Every word belongs to one of eight categories. A question is placed on a word and asks for its category or that of the next word, or on two words together and asks for the category of the second. Accuracy in %, mean of the three questions and three seeds, guessing 12.5:

| What the encoder gets | 50 steps | 100 steps | 150 steps | No spaces, 100 steps | No spaces, 300 steps |
|---|---|---|---|---|---|
| Characters only | 31 | 91 | 100 | 88 | 100 |
| Plus a token per word that says nothing | 29 | 89 | 100 | 86 | 100 |
| Plus a token per word with its category (control) | 100 | 100 | 100 | 100 | 100 |

- Declaring where words are, without saying anything about them, makes no difference. Seeds differ by up to 20 points at 100 steps, far more than the two versions do.
- Declaring something about them does, here trivially so, because the feature is the answer.
- **Limit:** short texts and a small, fixed lexicon. In real language, marking where words start does help models that read characters (Gigant et al., 2026). Worth one extra run in experiment A.

## 8.17 How characters are produced (25 December 2026, `generate.py`)
A made-up text is a row of words from a lexicon of 40. Every word has two correct translations, and training uses either one at random. Trained on texts of 1 to 6 words, 3,000 steps. Share of words translated correctly, in %. **One seed so far, so these numbers are preliminary.** Not urgent: the choice of strategy is made on real data.

| Way of producing | 1 word | 3 words | 6 words | 9 words (longer than trained) |
|---|---|---|---|---|
| All at once | 25 | 4 | 0 | 0 |
| In rounds, 10 rounds | 46 | 34 | 19 | 1 |
| In rounds, as many as there are characters | 90 | 80 | 56 | 1 |
| **One character at a time** | 100 | 100 | 99 | 3 |
| Control: all at once, only one correct translation | 100 | 97 | 58 | 0 |
| Control: 10 rounds, only one correct translation | 100 | 81 | 58 | 1 |
| Control: many rounds, only one correct translation | 100 | 100 | 95 | 1 |

- The control shows why all at once fails: with a single correct translation it works for short texts. With two, it mixes them.
- None of the options handles texts longer than those in training.
- The first version of this check was unfair to the first two options, because it asked fewer questions in the test than in training. The numbers above are from the corrected version. One at a time was measured before the correction, which does not affect it, because it never sees later questions.
- **Limit:** made-up words, a fixed lexicon, and a standard loss (cross-entropy) instead of our distance loss.
- **Still to run:** two more seeds.

## 8.18 Can two expectations be combined? (25 December 2026, `combine.py`)
Four made-up languages, 40 concepts, and a plural ending per language. The model learns to translate, and to make plurals within a language. The test asks for a translation and a plural in one question, for words it has seen. Whole words right in %, mean of three seeds, lowest and highest in brackets:

| Asked | Result |
|---|---|
| Translation only | 100 |
| Plural only | 100 |
| Both in one question, never trained together | 2 (0-4) |
| First the translation, then the plural of the result | 100 |

- Expectations do not combine by themselves. Asking in two steps does.
- **Still to run:** the version in which both are trained together for three languages, and tested on the fourth.

## 8.19 Adaptive mixing of tasks (25 December 2026, `sampling.py`)
Twelve made-up tasks share a small network: six easy ones, four hard ones (the label depends on a combination of three inputs), and two in which 80% of the training labels are random. Every 50 steps, the same 64 held-out examples per task go through the model, and the mix is updated. Every task keeps at least a third of an equal share. 5,000 steps, five seeds. Accuracy at the end in %, lowest and highest in brackets:

| How often a task is drawn depends on | Easy | Hard | Noisy | Share of the batches for hard tasks |
|---|---|---|---|---|
| Nothing: all equally often | 100 | 59 (45-79) | 71 (63-77) | 33% |
| How far the projections moved | 100 | 57 (43-77) | 69 (61-77) | 34% |
| The same, with differences made larger | 100 | 61 (44-83) | 61 (55-70) | 39% |
| **How many answers changed** | 100 | 85 (58-100) | 89 (74-99) | 51% |
| How many answers are wrong | 100 | 85 (51-100) | 94 (89-100) | 48% |
| Movement times wrong answers | 100 | 86 (62-100) | 88 (83-98) | 48% |

- **Movement of the projections doesn't work.** Solved tasks keep moving as well, because the shared network changes under them. So the mix hardly differs from equal.
- **Changing answers do work,** as well as counting errors, and without needing labels.
- **No task got worse.** The easy tasks stay at 100% with a third of the batches they had.
- Tasks with bad labels get a large share (31 to 34%), because their answers never settle. Here that did no harm, but it can be wasteful.
- **Limits:** the ranges of the hard tasks overlap between versions. Easy tasks were solved within 100 steps. A task that is stuck at a wrong but stable answer did not occur, while the literature says it does (Swayamdipta et al., 2020).

## 8.20 Merging without changing the scale (26 December 2026, `scale.py`)
**Outcome:** Valentin chose the version under "Gates that pick". "Our design" in the first tables is the earlier one: add, then scale to length 1.

Valentin's requirements: none or many features give similar lengths, features only adjust the position, the space inside the circle stays usable, and a token that its features explain perfectly doesn't change. x is the token, a the average of a group, g its gate per number.

**Without training.** x and the features are random vectors of length 1, gates random. Length of the result, with its similarity to x in brackets:

| Merge | 1 group | 4 groups | 64 groups | Moves if every feature equals x |
|---|---|---|---|---|
| Add: `x + sum(g a)` | 1.15 (0.87) | 1.53 (0.66) | 4.69 (0.21) | 2.08 |
| Add, scaled to length 1 (our design) | 1.00 (0.87) | 1.00 (0.66) | 1.00 (0.22) | 0.18 |
| Average: `(x + sum(g a)) / (1 + sum(g))` | 0.78 (0.89) | 0.55 (0.74) | 0.17 (0.38) | 0 |
| **Average, scaled back to the length of x** | 1.00 (0.89) | 1.00 (0.74) | 1.00 (0.38) | 0 |
| Half: at most half the way from x to the average | 0.86 (0.98) | 0.73 (0.97) | 0.54 (0.99) | 0 |

- Adding grows with the number of groups. Averaging shrinks, because unrelated features cancel each other out.
- **Depth,** 200 tokens with eight random neighbors each. After two levels, tokens are hardly more alike (0.03 at most). After eight, both versions that scale at every level give nearly the same vector for all (0.93), and the averages without scaling don't (0.01). That holds if every level starts from x again. If it starts from the level before, all versions end up the same.

**With training.** 48 known labels with none to five groups of features, eight new ones with three to five, 1,500 steps, ten seeds. A new label has the average of the known values. Accuracy in % on new labels, lowest and highest in brackets. Known labels are at 92 to 96 everywhere. Texts are scaled to length 1 only in the version that scales the labels to 1. The last three columns differ in the fixed part of its own that a new label gets (`apart`), and in whether all groups show up in the texts:

| Merge | No fixed part, all groups matter | Fixed part, all groups matter | Fixed part, some don't matter |
|---|---|---|---|
| Add | 29 (15-42) | 16 (4-34) | 9 (1-24) |
| Add, scaled to length 1 (our design) | 41 (22-64) | 18 (6-37) | 9 (0-22) |
| Average | 1 (0-3) | 4 (0-14) | 2 (0-9) |
| Average, scaled to length 1 | 40 (21-63) | 18 (6-36) | 9 (0-20) |
| **Average, scaled back to the length of x** | 39 (26-48) | 20 (7-42) | 12 (3-26) |
| Half | not run | 0 (0-4) | 0 (0-0) |
| Half, scaled back to the length of x | not run | 2 (0-8) | 0 (0-3) |

- **An average alone fails on new labels.** Scaling is needed, but to length 1 or to the length of x makes no difference here.
- **"Only adjust" can't be a fixed limit.** If features can never outweigh the token itself, new labels fail, because features are all they have.
- **The fixed part costs a lot here:** 41 against 18 with our design. It is there to tell unknown values apart (`docs/implementation.md`, 8.9). In the library a new value gets its own row after one example, which this check doesn't have.
- **What the test favors:** lengths carry no meaning in the made-up data, so nothing can be gained from using them.
- **Limits:** ranges overlap widely.

**Every number between -1 and 1.** Valentin made two points precise: "explained" means that the token equals the combined value of its features, not that each feature equals it. And if every number is limited, the whole space can be used. So tables and network outputs stay free, and a tanh limits every number of the final vector. Starting values are spread evenly over the range.

A random point in this range, with 64 numbers, has length 4.61 on average and a spread of 0.26. So lengths are similar without being forced to be. With 2 numbers they are not: 0.76, with a spread of 0.28.

m is the gated average `(x + sum(g a)) / (1 + sum(g))`. Without training, length by number of unrelated groups:

| Merge | 0 | 4 | 64 | Moves if the gated average of four different features equals x |
|---|---|---|---|---|
| `tanh(x + sum(g a))` | 4.57 | 5.43 | 6.76 | 2.74 |
| `tanh(m)` | 4.57 | 3.08 | 1.06 | 0 |
| **`tanh(m, scaled to the length of x)`** | 4.57 | 4.51 | 4.27 | 0 |
| tanh first, then average | 4.57 | 2.49 | 0.77 | 0 |

With training, set up as above. Accuracy in % on new labels, ten seeds. Known labels are at 92 to 96 everywhere:

| Merge | No fixed part, all groups matter | Fixed part, all groups matter | Fixed part, some don't matter |
|---|---|---|---|
| `tanh(x + sum(g a))` | 44 (29-69) | 20 (9-31) | 12 (3-31) |
| `tanh(m)` | 29 (16-46) | 20 (9-28) | 10 (2-20) |
| **`tanh(m, scaled to the length of x)`** | 43 (31-66) | 19 (8-26) | 11 (1-24) |
| tanh first, then average | 15 (6-30) | 12 (4-19) | 4 (0-14) |

- The range alone doesn't stop an average from shrinking, and adding pushes numbers against the edges: with 64 groups, 59% are beyond 0.9.
- Scaled back, tanh does as well as our current design (41, 18 and 9), and meets all of the requirements.
- The range also helps the average without scaling: 29 against 1. Why was not tested.
- The even spread is only where training starts. A random point says nothing about lengths afterwards, so those were measured below.

**Gates that pick.** Valentin: gates should value some numbers of a feature more than others, so unrelated features need not cancel out. The random gates above did not do that. If every number comes from a single source, an average keeps its length without scaling. Length without training, by number of unrelated groups:

| Gates | 1 | 4 | 64 |
|---|---|---|---|
| Random | 3.99 | 3.00 | 0.96 |
| One group per number, and x always counts for 1 | 3.78 | 3.76 | 3.76 |
| One source per number, and that can be x | 4.57 | 4.56 | 4.56 |

So x needs a gate as well: `tanh((h x + sum(g a)) / (h + sum(g)))`, number by number. Gates are any positive number here, and only their shares count. A token that equals the gated average of its features still doesn't change. Accuracy in % on new labels, set up as above. Known labels are at 92 to 96:

| Start of the gates | No fixed part, all groups matter | Fixed part, all groups matter | Fixed part, some don't matter |
|---|---|---|---|
| All equal | 37 (25-49) | 32 (22-45) | 19 (8-30) |
| Each favors some numbers | 38 (18-58) | 30 (17-48) | 12 (5-25) |

Lengths in training, six seeds, in the world where some groups don't matter. A random point has length 4.6, the largest possible is 8:

| Merge | Steps | Labels with 0-1 groups | With 4-5 groups | Biggest share of one source per number |
|---|---|---|---|---|
| Equal start | 0 | 4.1 | 2.5 | 17% |
| | 1,500 | 4.6 | 3.8 | 22% |
| | 4,000 | 4.8 | 4.7 | 25% |
| Start that favors | 0 | 4.4 | 3.9 | 72% |
| | 1,500 | 4.8 | 4.9 | 72% |
| | 4,000 | 5.0 | 5.6 | 72% |

- **With a gate for x, scaling back isn't needed.** Lengths come out similar after training, from either start.
- **Training hardly learns to pick by itself.** With equal gates the biggest share goes from 17% to 25%. A start that favors some numbers stays that way, at random, and doesn't score better.
- **New labels with a fixed part of their own do better** than with the weight of x fixed at 1 and scaling back: 32 against 19, and 19 against 11. The ranges overlap. A likely reason, not tested: the gate can turn down a value that is unknown.
- **Texts do not use the whole space.** After 4,000 steps, 77 to 81% of their numbers are beyond 0.9, with every version. The objective only compares distances, and longer vectors make those differences larger. Without a limit, text lengths kept growing, from 2 to 19. Scaling to length 1 prevents this. Not solved.

## 8.21 Producing text with the library (26 December 2026, `produce.py`)
Two made-up tasks in one model of the library, with our own loss, one character at a time: plurals of made-up words (400 to learn from), and two words that each have one translation (100 of the 144 combinations). 64 numbers, 2 layers, about 8,000 steps, three seeds. Whole texts right:

| | Learned texts | New texts |
|---|---|---|
| Plural | 40 of 40, all seeds | 56, 46 and 54 of 60 |
| Two words translated | 40, 40 and 38 of 40 | 23, 13 and 10 of 44 |

- Text fits the same form as every other task: the task stands where the next character will come, and the candidates are all characters and an end.
- The rule for plurals carries over to new words. It has to copy the word and choose between s, es and ies. Typical mistake: a character too many or too few, "turkks".
- New combinations of known words go wrong more often than not. Whether more combinations or more training solve that was not tested. Check 8.17 used 40 words, new texts in every step and another loss, and got 100% on three words.
- **Limit:** made-up words, a tiny model, short texts. The whole model ran again for every character.

**The three ways, 28 December 2026.** The library now reads a text once, and can write in each of the three ways (`specs/model/producer.md`). The same two tasks and a third one, learned together: a word with either of two translations, both right and both in training. 3,504 steps of 8 texts, about 45 seconds on a processor, reader with 1 layer. Whole texts right, for three seeds:

| | One at a time | All at once | In rounds, 10 rounds |
|---|---|---|---|
| Plural, learned (of 40) | 40, 40, 40 | 40, 40, 40 | 40, 39, 40 |
| Plural, new (of 60) | 58, 57, 59 | 57, 54, 57 | 57, 56, 59 |
| Two words, learned (of 40) | 40, 37, 39 | 33, 36, 37 | 15, 9, 11 |
| Two words, new (of 44) | 15, 0, 7 | 1, 0, 3 | 1, 0, 1 |
| Either of two translations, learned (of 40) | 23, 16, 23 | 7, 4, 6 | 2, 0, 1 |

- **One at a time is best again,** most of all if several answers are right, as in 8.17. With only that third task and 4,000 steps, it got 40 of 40 and all at once 11 (one seed).
- **For plurals the way hardly matters.** There is one right answer, and most of it is copied.
- **In rounds learns slowest,** because every round of training hides other characters. More rounds in use didn't help with this reader: 15, 9 and 14 of 40 in the first round, and 14, 7 and 11 after ten (third task only, 4,000 steps). Even with all other characters right in front of it, the model found only two thirds of the missing ones.
- **A deeper reader may help it.** With 3 layers instead of 1, the first round gave 17, 16 and 17 of 40, and ten rounds 24, 21 and 17. That is better than with 1 layer, and still far below one at a time. So a choice for rounds needs a look at the size of the reader as well.
- **The certainty is not the weak spot.** Asking again for random characters, or for those that are farthest from their nearest candidate, was about as good as asking for the smallest gap.
- **Reading once costs no quality.** In the same time, the version before it (the written part as an extra segment, read again for every character) got 58, 60 and 59 new plurals and 12, 11 and 5 new pairs. Now it was 60, 56 and 58, and 18, 5 and 16, on the first two tasks alone.
- **Limit:** the same as above, and short training. Which way is best is decided on real data (issue 37).

## 8.22 All kinds of tasks in one model (26 December 2026, `kinds_of_tasks.py`)
400 made-up sentences such as "the big dog runs near the house", split 60/10/30. One supervised task (the kind of verb) and twelve self-supervised ones, learned together: 240 texts to learn from, 64 numbers, 2 layers, 40 rounds, two seeds. Accuracy on the test in %:

| Task | Seed 0 | Seed 1 | Always the same answer |
|---|---|---|---|
| Kind of verb (labels) | 98 | 84 | 32 |
| Shuffled characters, reversed characters, random characters | 100 | 100 | 41 to 48 |
| Reversed in words, random words | 99 to 100 | 98 to 99 | 56 to 58 |
| Shuffled words, shuffled in words | 98 to 99 | 96 | 43 to 55 |
| Dropped word | 94 | 83 | 48 |
| Typo | 67 | 59 | 55 |
| Missing space | 100 | 100 | 50 |
| Hidden character | 81 | 73 | 19 |
| Same text | 72 | 69 | 54 |

- All thirteen are examples of the same type, and training needed no change for any of them.
- Some are far easier than others. Typos are hard here. "Same text" can't be fully solved, because many halves of these sentences also fit another one. It was removed after this check (Valentin, 26 December), so the script now trains twelve tasks.
- **Made with the same examples in every round.** Since then, self-supervised tasks make new ones in every round. The script does that too, and `fixed` gives the earlier way. It has not been run again.
- **Limit:** the sentences come from a small pattern. This shows that the tasks can be learned together, not that they help each other. That is experiment B.

## 8.23 Telling segments apart (27 December 2026, `segments.py`)
Ways to give attention the segments (`specs/model/positions.md`), in the model of the library. One model learns three made-up tasks together: does "ab" stand inside one segment and not run over from one to the next, do two segments have the same letter at the third place, and which segment has the most a's (a rank). 3,000 texts per task, 64 numbers, 2 layers, 40 rounds, an epsilon of 0.001. Tested on 500 new texts per task, one number per seed, in %:

| | "ab" inside one segment | Same letter at one place | Most a's, 2 or 3 segments | Most a's, 5 segments, never seen in training |
|---|---|---|---|---|
| Running on | 100, 100, 100 | 60, 54, 54 | 100, 100, 100 | 100, 100, 100 |
| Numbered | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 |
| Related | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 |
| Random turn | 100, 100 | 100, 100 | 100, 100 | 100, 100 |
| Random vector added to the tokens | 48, 48, 52 | 46, 46, 54 | 69, 70, 69 | 70, 70, 71 |
| The same, a tenth as long at the start | 79, 83 | 100, 100 | 69, 70 | 70, 70 |

**The random ones are Valentin's idea of 27 December:** an embedding per segment, random where the segment has no name. They are new for every example in training, and come from a fixed seed afterwards. They are only in the script, not in the library.
- **Random vector:** added to every token of the segment, and to the tasks on it.
- **Random turn:** as numbered, with random angles in place of the number. So only attention sees them, and the tokens stay as they are.

What it shows:
- **Running on can't compare the same place in two texts.** Otherwise it does as well as the others.
- **Numbered, related and random turn all solve everything.** This check doesn't choose between them. Valentin chose numbered (27 December), as the simplest one that keeps the order.
- **A random identity works in attention, and not when it is added to the tokens.** Probably because it is then noise on top of what a token means. That fits the earlier reason not to add a vector for the position.
- **Limit:** made-up letters, small models, two or three seeds, at most five segments.

**An earlier version of this check had no epsilon,** and pointed to related. Then only related ranked well (100%, the others 28 to 69%), the first task was learned in some runs only, and the second in none. With the epsilon nearly all of that disappears, so it was the loss and not the segments.

## 8.24 Ranks need an epsilon (27 December 2026, `segments.py` with one task)
A rank only says that one segment has to be nearer to the high end than another. **If a model gives every segment the same place, both distances are equal, and without an epsilon the loss is zero.** A choice has a similar way out, a place exactly between its candidates. That was not measured here.

With an epsilon, two distances have to differ by at least that much before the loss is zero. Only the task about the most a's: 2,500 texts, 12 rounds, two seeds. Pairs in the right order, and how far the two distances of neighbors in the order are apart (the median):

| | Epsilon | 2 or 3 segments | 5 segments | Difference, 2 or 3 segments |
|---|---|---|---|---|
| Running on | 0 | 82, 78 | 57, 55 | under 0.0001 |
| Running on | 0.0001 | 100, 100 | 100, 100 | 0.001 |
| Running on | 0.001 | 100, 100 | 100, 100 | 0.010 |
| Running on | 0.01 | 100, 100 | 100, 100 | 0.05 to 0.06 |
| Running on | 0.1 | 100, 100 | 100, 100 | not measured |
| Related | 0 | 100, 100 | 97, 96 | under 0.0001 |
| Related | 0.0001 | 100, 100 | 100, 100 | 0.001 |
| Related | 0.001 | 100, 100 | 100, 99 | 0.007 to 0.009 |
| Related | 0.01 | 100, 100 | 99, 99 | 0.05 |
| Related | 0.1 | 100, 100 | 100, 100 | not measured |

- **Without an epsilon all segments end up at almost the same place.** The order can still be right, but by differences so small that rounding may decide them.
- **Any of these epsilons solves it,** also the smallest. The differences end up roughly five to ten times as large as the epsilon, because the loss pulls as hard on a tiny mistake as on a large one.
- With an epsilon, the way to tell segments apart no longer matters on this task.
- **Limit:** one easy task on made-up texts. In 8.23, with three tasks together, the epsilon helped the two tasks with a choice as well: one went from 59 to 100% in the different runs to 100% in all of them, and the other from guessing to 100%, except with running on.

## 8.25 Templates and real words (28 December 2026, `templates.py`)
Does a model do with real words what it learned from templates? 8.5 found that it mostly does, with a model of its own and a task whose answer was the category of the word itself. Here the library is used, and the answer only follows from the category, as in "a [animal] runs" entails "something moves".

120 made-up words, 20 of each of six kinds. In "the X sees the Y", the kind of X decides between three answers. The test is real sentences, with ten words of each kind that never stood in a sentence with an answer. Guessing gives 33%. Three seeds, 2,500 steps of 16 sentences, about 45 seconds each on a processor. The last row had 1,000 steps:

| Trained on | Real sentences, new words | Real sentences, the first ten words |
|---|---|---|
| Templates, and which kind every word is | 30, 27, 38 | 33, 38, 28 |
| Filled-in sentences, and which kind every word is | 41, 40, 41 | 100, 100, 100 |
| Templates, filled-in sentences, and which kind every word is | 45, 44, 37 | 100, 100, 100 |
| Only templates, and the kind of every word is **declared** as a feature | **100, 100, 100** | 100, 100, 100 |

All of them answered 100% of the templates correctly where they were trained on them. "Which kind every word is" was a task, about all words by themselves and about the first ten in sentences. The models learned it: 100% of the words by themselves, and 57 to 70% of the new words in a sentence, where guessing gives 17%.

- **A template only helped if the word said the same thing as the placeholder.** Both then have `means concept:k1`, and the model answered sentences with words that it had never seen.
- **Knowing the kind of a word from another task was not enough.** Even for the first ten words, whose kind it was asked for in the same sentences, the model didn't use what it had learned from the templates. Nothing in training makes the vector of a word look like that of a placeholder.
- **Asking for the kind of the placeholders as well didn't change that** (38 and 46, one seed each). The library doesn't allow it, because the answer is then in the input.
- **More training didn't help either:** the third row gave 37% after 7,000 steps instead of 45 (one seed).
- **What this means for experiment E:** E2 asks whether templates and word lists do more together. Here they did so only when the word lists were declared, not when they were learned as a task. So E2 needs both forms of word lists. And in E3, a typed placeholder may do no better than a generic one if the real words have no features.
- **What the test favors:** with declared kinds, a template and a real sentence are the same but for the characters, so there is little left to learn. In real data, the kind of most words isn't known: with the rule of `specs/data/words.md`, 2 to 6% of them have a meaning.
- **Limit:** made-up words, a tiny model, short training. A large model may well connect the two by itself.
