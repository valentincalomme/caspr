"""The whole model: from requests to a distance for every candidate.

Spec: specs/model/caspr.md
"""

from typing import override

import torch
from torch import Tensor, nn

from caspr.model.batch import Batch
from caspr.model.connector import Resize
from caspr.model.encoder import Encoder
from caspr.model.identity import Merge
from caspr.model.reader import Reader


class CasprModel(nn.Module):
    """Encodes the input, lets the task read it, and compares the projection with the candidates.

    The merge has the size of the features, and so has the projection. The encoder and the reader have that of the
    model. The connector and the projector go from one to the other.
    """

    def __init__(self, *, merge: Merge, connector: Resize, encoder: Encoder, reader: Reader, projector: Resize) -> None:
        """Take the parts as they are."""
        super().__init__()
        self.merge = merge
        self.connector = connector
        self.encoder = encoder
        self.reader = reader
        self.projector = projector

    @override
    def forward(self, batch: Batch) -> Tensor:
        """Return distances of shape (requests, candidates), with infinity where a candidate was not asked for."""
        asked, candidates = self.project(batch), self.merge(batch.candidates)[0]
        # Per number, so that the same epsilon means the same for a small and a large model
        distances: Tensor = torch.cdist(asked, candidates) / candidates.shape[-1] ** 0.5
        return distances.masked_fill(~batch.allowed, torch.inf)

    def project(self, batch: Batch) -> Tensor:
        """Return one projection per request, of shape (requests, size of the features)."""
        inputs, tasks = (self.connector(self.merge(tokens)) for tokens in (batch.inputs, batch.tasks))
        encoded = self.encoder(inputs, batch.input_places)
        projections = self.projector(self.reader(tasks, batch.task_places, encoded, batch.input_places))
        return projections[batch.rows, batch.columns]
