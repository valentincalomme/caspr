"""Tokenization experiments."""

from __future__ import annotations

import itertools
import math
import statistics as stats
from collections import defaultdict
from typing import TYPE_CHECKING, override

import mlflow

from caspr.experiments import Experiment, Metric
from caspr.tokenizer import PreTrainedTokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

    from caspr.tokenizer import PRE_TRAINED_MODELS


class VocabularyExperiment(Experiment):
    """The experiment analyzes the vocabulary of various tokenizers."""

    __slots__ = ("__tokenizer",)

    def __init__(self, tokenizer: PRE_TRAINED_MODELS) -> None:
        """Defines an experiment based on a particular pre-trained tokenizer."""
        super().__init__(run_name=tokenizer)
        self.__tokenizer = tokenizer

    @override
    def run(self) -> None:
        """Investigates the length of tokens under different tokenizers."""
        tokenizer = PreTrainedTokenizer(self.__tokenizer)

        mlflow.log_param("tokenizer", self.__tokenizer)

        mlflow.log_text(
            "\n".join(sorted(tokenizer.vocabulary, key=len, reverse=True)),
            "vocabulary.txt",
        )

        for metric in itertools.chain.from_iterable((
            self.__basic_analysis(tokenizer.vocabulary),
            self.__substring_analysis(tokenizer.vocabulary),
        )):
            mlflow.log_metric(**metric)

    @staticmethod
    def __substring_analysis(vocabulary: Set[str]) -> Iterable[Metric]:
        """Analyses the substring relationships within the vocabulary."""
        substrings: dict[str, set[str]] = defaultdict(set)
        superstrings: dict[str, set[str]] = defaultdict(set)

        for token in vocabulary:
            for substring in (
                token[i:j] for i, j in itertools.combinations(range(len(token) + 1), 2)
            ):
                if substring != token and substring in vocabulary:
                    superstrings[substring].add(token)
                    substrings[token].add(substring)

        n_substrings = [len(substrings.get(token, [])) for token in vocabulary]
        n_superstrings = [len(superstrings.get(token, [])) for token in vocabulary]

        # Percentage of tokens in the vocabulary that do not have substrings
        yield Metric(
            key="does_not_have_substrings",
            value=(len(vocabulary) - len(substrings)),
        )
        yield Metric(
            key="does_not_have_substrings__percentage",
            value=(len(vocabulary) - len(substrings)) / len(vocabulary),
        )
        yield Metric(
            key="number_of_substrings__mean",
            value=stats.mean(n_substrings),
        )
        yield Metric(
            key="number_of_superstrings__mean",
            value=stats.mean(n_superstrings),
        )
        yield Metric(
            key="number_of_substrings__std",
            value=stats.stdev(n_substrings),
        )
        yield Metric(
            key="number_of_superstrings__std",
            value=stats.stdev(n_superstrings),
        )
        yield Metric(
            key="number_of_substrings__max",
            value=max(n_substrings),
        )
        yield Metric(
            key="number_of_superstrings__max",
            value=max(n_superstrings),
        )

    @staticmethod
    def __basic_analysis(vocabulary: Set[str]) -> Iterable[Metric]:
        """Analyzes the tokens inside a vocabulary."""
        lengths = defaultdict(set)

        vocab_size = 0
        for idx, token in enumerate(vocabulary):
            lengths[len(token)].add(token)
            vocab_size = idx

        characters = {char for token in vocabulary for char in token}
        yield Metric(key="characters", value=len(characters))
        yield Metric(
            key="characters_in_vocab", value=len(characters.intersection(vocabulary))
        )

        yield Metric(key="vocab_size", value=vocab_size)
        for length in range(max(lengths)):
            yield Metric(
                key="token_length",
                value=len(lengths.get(length, [])) / vocab_size,
                step=length,
            )

        total = sum(len(items) for items in lengths.values())
        average = sum(length * len(items) for length, items in lengths.items()) / total

        yield Metric(key="token_length__mean", value=average)
        yield Metric(
            key="token_length__std",
            value=math.sqrt(
                sum(
                    len(items) * (length - average) ** 2
                    for length, items in lengths.items()
                )
                / total
            ),
        )
        yield Metric(key="token_length__min", value=min(lengths))
        yield Metric(key="token_length__max", value=max(lengths))


if __name__ == "__main__":
    for tokenizer in PreTrainedTokenizer.supported_models():
        VocabularyExperiment(tokenizer=tokenizer).run_experiment()
