"""Measures how fast this machine trains, and how much memory that takes, for a few sizes of the model.

  uv run python -m caspr.experiments.speed

It really trains on SICK, for a few steps per size. The models are of no use after that.
"""

from collections.abc import Sequence

import torch

from caspr.data.pairs import Dataset
from caspr.experiments.sick import Settings, load, train
from caspr.training.stopping import MaxExamples

SIZES = ((128, 4), (256, 4), (256, 8), (384, 8), (512, 12))
FULL_RUN = 40 * 4439  # 40 rounds of the training pairs


def measure(dataset: Dataset, *, sizes: Sequence[tuple[int, int]], examples: int) -> list[str]:
    """Train with every size on this number of examples, and return one line per size."""
    lines = []
    for size, layers in sizes:
        card = torch.cuda.is_available()
        if card:  # pragma: no cover, there is no graphics card where the tests run
            torch.cuda.reset_peak_memory_stats()
        settings = Settings(size=size, layers=layers, look_every=Settings.rounds + 1)  # don't spend time on scores
        try:
            trained = train(dataset, settings, rules=[MaxExamples(limit=examples)])
        except torch.cuda.OutOfMemoryError:
            lines.append(f"{size} x {layers} layers: does not fit")
            torch.cuda.empty_cache()
            continue
        done = trained.outcome.progress
        minutes = done.hours * 60 / done.examples * FULL_RUN
        memory = f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if card else "no graphics card"
        parameters = f"{trained.parameters / 1e6:.1f}M parameters"
        lines.append(f"{size} x {layers} layers, {parameters}: 40 rounds of SICK in {minutes:.0f} minutes, {memory}")
    return lines


def main() -> None:
    """Print one line per size."""
    if torch.cuda.is_available():  # pragma: no cover, there is no graphics card where the tests run
        print(torch.cuda.get_device_name())
    for line in measure(load("en"), sizes=SIZES, examples=1920 if torch.cuda.is_available() else 320):
        print(line)


if __name__ == "__main__":  # pragma: no cover, only starts the function above
    main()
