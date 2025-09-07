import hashlib

import torch


def seeded_vector(key: str, dim: int) -> torch.Tensor:
    """Return a random vector seeded by a string."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "big", signed=False) % (2**63)
    return torch.randn(dim, generator=torch.Generator().manual_seed(seed))
