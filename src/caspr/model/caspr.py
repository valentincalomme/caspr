"""The whole model: from requests to a distance for every candidate.

Spec: specs/model/caspr.md
"""

from typing import override

import torch
from torch import Tensor, nn

from caspr.model.batch import Asked, Batch, Places, TokenIds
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
        return self.answer(batch.asked, self.encode(batch.inputs, batch.input_places), batch.input_places)

    def encode(self, inputs: TokenIds, places: Places) -> Tensor:
        """Read the inputs, whatever is asked about them. The result has the shape (inputs, tokens, size)."""
        return self.encoder(self.connector(self.merge(inputs)), places)

    def answer(self, asked: Asked, encoded: Tensor, places: Places) -> Tensor:
        """Return the distances for what is asked about inputs that were read."""
        projections, candidates = self.project(asked, encoded, places), self.merge(asked.candidates)[0]
        # Per number, so that the same epsilon means the same for a small and a large model
        distances: Tensor = torch.cdist(projections, candidates) / candidates.shape[-1] ** 0.5
        return distances.masked_fill(~asked.allowed, torch.inf)

    def project(self, asked: Asked, encoded: Tensor, places: Places) -> Tensor:
        """Return one projection per request, of shape (requests, size of the features).

        What is written of a new text stands next to the encoded input, and only some tasks see it.
        """
        tasks, visible = self.connector(self.merge(asked.tasks)), places.present[:, None]
        if asked.written is not None:
            encoded = torch.cat([encoded, self.connector(self.merge(asked.written.tokens))], dim=1)
            places = places.followed_by(asked.written.places)
            visible = torch.cat([visible.expand(-1, tasks.shape[1], -1), asked.written.seen], dim=-1)
        projections = self.projector(self.reader(tasks, asked.task_places, encoded, places, visible))
        return projections[asked.rows, asked.columns]
