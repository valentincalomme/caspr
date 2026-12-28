"""Keeps a trained model in a file, and gets it back: all of it, or only its features.

Spec: specs/experiments/saved.md
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from caspr.core.vocabulary import Symbol, Vocabulary
from caspr.experiments.build import build_model
from caspr.experiments.settings import (
    FeatureSettings,
    ModelSettings,
    RunSettings,
    SavedFeatureSettings,
    SavedModelSettings,
    parse,
)
from caspr.model.caspr import CasprModel
from caspr.model.predictor import Predictor

FEATURES = "merge."  # how the weights begin that belong to the features
TABLE = "merge.embedding.weight"


@dataclass(frozen=True, kw_only=True)
class Saved:
    """What is in the file of a model."""

    features: FeatureSettings
    model: ModelSettings
    vocabulary: Vocabulary
    weights: Mapping[str, Tensor]


@dataclass(frozen=True, kw_only=True)
class Start:
    """A model as it is before training, and what it was built from."""

    features: FeatureSettings
    model: ModelSettings
    predictor: Predictor


def save_model(path: Path, predictor: Predictor, features: FeatureSettings, model: ModelSettings) -> None:
    """Write the weights, the vocabulary and the settings that the model was built with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".unfinished")  # first, so that breaking off halfway leaves an old file whole
    state = {
        "features": asdict(features),
        "model": asdict(model),
        "symbols": [(symbol.key, symbol.name) for symbol in predictor.vocabulary],
        "weights": predictor.model.state_dict(),
    }
    torch.save(state, unfinished)
    unfinished.replace(path)


def read_saved(path: Path) -> Saved:
    """Read a file, without building anything."""
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)  # never runs code from the file
    return Saved(
        features=parse(FeatureSettings, state["features"], "features"),
        model=parse(ModelSettings, state["model"], "model"),
        vocabulary=Vocabulary(Symbol(key, name) for key, name in state["symbols"]),
        weights=state["weights"],
    )


def load_model(path: Path) -> Predictor:
    """Build the model again, with the same weights and vocabulary. It goes to the graphics card if there is one."""
    saved = read_saved(path)
    model = build_model(saved.features, saved.model, saved.vocabulary, seed=0)
    model.load_state_dict(saved.weights)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return Predictor(model=model, vocabulary=saved.vocabulary)


def features_of(settings: FeatureSettings | SavedFeatureSettings) -> FeatureSettings:
    """Look up in the checkpoint what the settings leave to it."""
    if isinstance(settings, FeatureSettings):
        return settings
    saved = read_saved(Path(settings.checkpoint)).features
    return replace(
        saved,
        levels=saved.levels if settings.levels is None else settings.levels,
        files=saved.files if settings.files is None else settings.files,
        words=settings.words or saved.words,
    )


def start_model(settings: RunSettings) -> Start:
    """Build the model of a run. What doesn't come from a checkpoint gets random weights, or an empty vocabulary."""
    vocabulary, weights = Vocabulary(), dict[str, Tensor]()
    features, model = features_of(settings.features), settings.model
    if isinstance(settings.features, SavedFeatureSettings):
        saved = read_saved(Path(settings.features.checkpoint))
        vocabulary = saved.vocabulary
        weights |= {name: weight for name, weight in saved.weights.items() if name.startswith(FEATURES)}
    if isinstance(model, SavedModelSettings):
        saved = read_saved(Path(model.checkpoint))
        weights, model = dict(saved.weights), saved.model
    built = build_model(features, model, vocabulary, seed=settings.seed)
    built.load_state_dict(built.state_dict() | weights)
    _freeze(built, settings)
    return Start(features=features, model=model, predictor=Predictor(model=built, vocabulary=vocabulary))


def _freeze(model: CasprModel, settings: RunSettings) -> None:
    if isinstance(settings.model, SavedModelSettings):
        for part in settings.model.frozen:
            model.get_submodule(part).requires_grad_(requires_grad=False)
    if isinstance(settings.features, SavedFeatureSettings) and settings.features.frozen != "no":
        for name, weight in model.named_parameters():
            # With "known", the embeddings of new symbols learn. The training keeps the others as they are
            if name.startswith(FEATURES) and (name != TABLE or settings.features.frozen == "all"):
                weight.requires_grad = False
