---
id: PROGRAMS
built: yes
code: src/caspr/data/programs.py
thesis: none
needed for: B
---
# Programs

## Purpose
Reads Rosetta Code: the same problems, solved in many programming languages. Whether code is a part of the thesis is Valentin's to decide. This makes it possible.

## Promises
- **PROGRAMS-1** Only programming languages with at least 500 programs are used, which are 53. All programs for one problem are in the same split.
- **PROGRAMS-2** For two programs in different languages, the question is whether they solve the same problem. A program is in one pair at most, and there are about as many pairs with `yes` as with `no`. A pair that is wrong comes from two problems that are in the same split.
- **PROGRAMS-3** A program in Python has a label on every stretch that the parser of Python 3 finds: a loop, a condition, a function, a class, an import, a return, an assignment or a comment. The program is never run.
- **PROGRAMS-4** A program in Python that this parser refuses is dropped with that reason. Most of those are in Python 2.
- **PROGRAMS-5** Spaces that can't be broken, which the website puts in empty lines, become normal spaces.

## Not included
- Parsers for other programming languages.
- The natural language of the comments. The settings say `en`, because they ask for a language, and no label is made from it.

## Open questions
- **Is code a part of the thesis?** Experiments B and the further tasks could use it (`docs/experiments.md`, section 4).
