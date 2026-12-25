---
id: TRACKER
status: proposed
built: yes
code: src/caspr/tracking/
thesis: none
needed for: all
---
# Tracker

## Purpose
Keeps a record of every run: what it was, and what came out. MLflow does the work, in one local file, and nothing outside this package knows that.

## Promises
- **TRACKER-1** A finished run can be read back with its facts and its scores.
- **TRACKER-2** A run that was not finished is not among the finished ones.
- **TRACKER-3** Starting a run again that was broken off goes on with the same record. There are never two records of one run, and what the first start wrote is not changed.
- **TRACKER-4** Scores along the way are kept per round. The record gives the last one.
- **TRACKER-5** Records are still there after closing the program, without a server.
- **TRACKER-6** Every tracker behaves the same, also the one in memory that tests use.

## Not included
- What has to be recorded: `specs/experiments/run.md`.
- Files that belong to a run, such as the plan of a sampler. They come with experiment B (issue 34).

## Open questions
- None.
