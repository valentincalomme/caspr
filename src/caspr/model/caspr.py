"""The whole model: from requests to a distance for every candidate.

Spec: specs/model/caspr.md
"""

from typing import override

import torch
from torch import Tensor, nn

from caspr.model.batch import Batch
from caspr.model.encoder import Encoder
from caspr.model.identity import Merge
from caspr.model.reader import Reader


class CasprModel(nn.Module):
    """Encodes the input, lets the task read it, and compares the projection with the candidates."""

    def __init__(self, *, merge: Merge, encoder: Encoder, reader: Reader) -> None:
        """Take the parts as they are. Their sizes have to match."""
        super().__init__()
        self.merge = merge
        self.encoder = encoder
        self.reader = reader

    @override
    def forward(self, batch: Batch) -> Tensor:
        """Return distances of shape (requests, candidates), with infinity where a candidate was not asked for."""
        encoded = self.encoder(self.merge(batch.inputs), batch.input_places)
        projections = self.reader(self.merge(batch.tasks), batch.task_places, encoded, batch.input_places)
        candidates = self.merge(batch.candidates)[0]
        # Per number, so that the same margin means the same for a small and a large model
        distances: Tensor = torch.cdist(projections[:, 0], candidates) / candidates.shape[-1] ** 0.5
        return distances.masked_fill(~batch.allowed, torch.inf)
