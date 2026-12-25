# Training

```python
--8<-- "tests/usage/test_training.py:imports"
```

The examples are the same ten pairs as on the previous page.

```python
--8<-- "tests/usage/test_training.py:examples"
```

## Put it together

`Training` takes the model and everything that decides how it learns.

```python
--8<-- "tests/usage/test_training.py:training"
```

- **`objective`** says how wrong an answer is. `RankingHinge` gives no loss once the right candidate is nearer than every other by the margin. With a margin of 0.2 and the right one at 0.9, a wrong one at 1.0 still gives a loss of 0.1, and one at 1.1 or further gives none.
- **`course`** decides which examples are in which batch. `RoundsByLength` uses every example once per round.
- **`rules`** decide when to stop. The number of rounds always ends training as well.
- **`settings`** has the numbers, such as the learning rate. `unknown_share` is one of them: in every step, 2% of the values in the input are made unknown. This way the unknown values are learned also when all training examples are in the vocabulary. Set it to 0 to leave that out.

## Run it

```python
--8<-- "tests/usage/test_training.py:run"
```

The model is trained in place, and on the graphics card if there is one. Something in the examples that is not in the vocabulary is added along the way, as in [teach it something new](saving.md#teach-it-something-new).

## Ask it something

```python
--8<-- "tests/usage/test_training.py:predict"
```

!!! warning "Features are optional, but they change the distances"

    A request without features works too, but the model then gets other vectors than in training, so the distances differ:

```python
--8<-- "tests/usage/test_training.py:without-features"
```

## Score it

Compare the score with something simple. On these ten pairs, always giving the most common answer gets 40%.

```python
--8<-- "tests/usage/test_training.py:score"
```

These are the pairs it was trained on. For a score that means something, use pairs it has never seen, as in [your own data](data.md).

## Stop earlier

The first rule that applies ends training, and the outcome says which one it was.

```python
--8<-- "tests/usage/test_training.py:stop"
```

## Break off and continue

With a checkpoint, everything is saved after every round. Start the same training again, and it goes on from there. Here it is cut off in the third round:

```python
--8<-- "tests/usage/test_training.py:checkpoint"
```

The third round is done again, and the result is the same as without the break.

Next: [save the model for later](saving.md).
