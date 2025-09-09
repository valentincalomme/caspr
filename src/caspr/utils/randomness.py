import hashlib

from torch import Generator, Tensor, randn


def seeded_vector(key: str, dim: int) -> Tensor:
    """Return a random vector seeded by a string."""
    if dim < 0:
        msg = "Invalid dim: must be strictly positive"
        raise ValueError(msg)

    h = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "big", signed=False) % (2**63)
    return randn(dim, generator=Generator().manual_seed(seed))
