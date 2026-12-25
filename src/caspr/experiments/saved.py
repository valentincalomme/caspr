"""Keeps a trained model in a file, and gets it back.

Spec: specs/experiments/saved.md
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from caspr.core.vocabulary import Symbol, Vocabulary
from caspr.experiments.build import build_model
from caspr.experiments.settings import ModelSettings, parse
from caspr.model.predictor import Predictor


def save_model(path: Path, predictor: Predictor, settings: ModelSettings) -> None:
    """Write the weights, the vocabulary and the settings that the model was built with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".unfinished")  # first, so that breaking off halfway leaves an old file whole
    state = {
        "settings": asdict(settings),
        "symbols": [(symbol.key, symbol.name) for symbol in predictor.vocabulary],
        "weights": predictor.model.state_dict(),
    }
    torch.save(state, unfinished)
    unfinished.replace(path)


def load_model(path: Path) -> Predictor:
    """Build the model again, with the same weights and vocabulary. It goes to the graphics card if there is one."""
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)  # never runs code from the file
    vocabulary = Vocabulary(Symbol(key, name) for key, name in state["symbols"])
    model = build_model(parse(ModelSettings, state["settings"], "model"), vocabulary, seed=0)
    model.load_state_dict(state["weights"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return Predictor(model=model, vocabulary=vocabulary)
