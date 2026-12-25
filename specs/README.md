# Specs

What the main parts of the code promise, one page per part. State as of 25 December 2026. The structure is a proposal until Valentin approves it.

**Spec-driven:** the spec is written before the code. **Spec-anchored:** the spec stays after the code is done, and changes together with it. A pull request that changes what a part does changes its spec too.

## Where something belongs

| Question | Where |
|---|---|
| Why does the model work this way? | `docs/research.md` and `paper/` |
| What do we measure, and with which data? | `docs/experiments.md` |
| How do the parts fit together? | `docs/implementation.md`, section 8 |
| What does this one part promise? | `specs/` |
| What do we build next? | `docs/plan.md`, and the issues on GitHub |

A spec links to the other documents and does not repeat their reasons.

## Which parts have a spec

A part has a spec if the thesis describes it, or if it holds a real choice, such as how the data is split (Valentin, 25 December 2026). Reading a file, filling up a batch or keeping records needs none: its docstrings and tests are enough. The rule of 100% coverage holds for every part.

## One spec

- The folders follow those of `src/caspr`: the spec of `src/caspr/model/merge.py` is `specs/model/merge.md`. Start from `template.md`.
- **A promise is one sentence that a test can check,** with a number: `MERGE-1`. Numbers are never used twice. A promise that is no longer true stays as a line that only says "Dropped", with the reason.
- **Agreed and built are two separate things:**

| Field | Values | Who changes it |
|---|---|---|
| `status` | `proposed`, `settled` | Only Valentin makes a spec settled |
| `built` | `no`, `yes` | Whoever builds it, once every promise has a test |

- Something undecided goes under "Open questions". It is never written as a promise.

## From promise to test

```python
@pytest.mark.spec("MERGE-1")
def test_every_vector_has_length_one() -> None:
    """Tokens with many features don't win by being longer."""
```

A module with a spec says where it is, with one line in its docstring: `Spec: specs/model/merge.md`. The section of the thesis and the experiments that need the part are in the spec only.

`python specs/check_specs.py` prints every spec with its state, and fails if:
- a test names a promise that doesn't exist or was dropped
- a built spec has a promise without a test, or its code is missing or doesn't link back
- a section of the thesis was renumbered or renamed
- a number is used twice, or a field is missing or misspelled

It can't tell whether a test really checks its promise. That is what the review is for.

## Steps for one issue

1. Valentin refines the issue and gives it the label `approved`.
2. Claude writes or changes the spec, if the part has one. If it holds a choice that is Valentin's, the spec is reviewed before any code. Otherwise spec and code come in one pull request, with the spec as the first commit.
3. Tests, those for the promises first, then the code.
4. `built: yes`, and the check passes.
5. Valentin reviews. Merging closes the issue.
