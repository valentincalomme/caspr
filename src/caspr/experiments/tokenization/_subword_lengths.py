from collections import Counter
from typing import TYPE_CHECKING, override

from caspr.data.models import ExperimentConfig
from caspr.experiments import Experiment
from caspr.tokenizer import PRE_TRAINED_MODELS, PreTrainedTokenizer

if TYPE_CHECKING:
    from collections.abc import Mapping


class Config(ExperimentConfig):
    pre_trained_model: PRE_TRAINED_MODELS


class SubwordLengthExperiment(Experiment[Config]):
    @override
    def run_experiment(self) -> None:
        """Investigates the length of tokens under different tokenizers."""
        results: dict[str, object] = {}

        tokenizer = PreTrainedTokenizer(self.config.pre_trained_model)

        # The size of the vocabulary
        results["size"] = len(tokenizer.vocabulary)
        # The frequency of each token length (i.e. how many 1 character tokens)
        lengths = Counter(len(token) for token in tokenizer.vocabulary)
        total = lengths.total()
        average = sum(val * freq for val, freq in lengths.items()) / total
        results["lengths"] = {
            "average": average,
            "variance": sum(
                freq * (val - average) ** 2 for val, freq in lengths.items()
            )
            / total,
            "min": min(lengths),
            "max": max(lengths),
            "frequencies": lengths,
        }

        overlaps: Mapping[str, set[str]] = {
            token: substrings
            for token in tokenizer.vocabulary
            if (
                substrings := {
                    other
                    for other in tokenizer.vocabulary
                    if len(other) < len(token) and other in token
                }
            )
        }

        n_superstrings = len(overlaps)
        n_substrings = len(set.union(*overlaps.values()))
        n_unique = len(
            set(tokenizer.vocabulary).difference(
                set(overlaps).union(*overlaps.values())
            )
        )

        results["overlaps"] = {
            # how many tokens have substrings
            "n_superstrings": n_superstrings,
            "n_superstrings_percentage": n_superstrings / len(tokenizer.vocabulary),
            # how many tokens are substrings
            "n_substrings": n_substrings,
            "n_substrings_percentage": n_substrings / len(tokenizer.vocabulary),
            # how many tokens are neither
            "unique": n_unique,
            "n_unique_percentage": n_unique / len(tokenizer.vocabulary),
        }

        # how many tokens are substrings of other tokens
