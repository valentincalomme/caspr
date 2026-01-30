from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Final, Self, override

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class ShuffledCycle:
    """Infinite stream of uniformally distributed integers in [0, n).

    Each epoch yields a permutation of [0, n) with O(1) memory.
    Construction: Feistel PRP over 2**width with cycle-walking.

    - `epoch` is the number of completed permutations so far.
    - Iteration is infinite; every `n` items, `epoch` increments by 1.
    """

    __slots__ = (
        "__epoch",
        "__items_seen_in_epoch",
        "__n",
        "__rounds",
        "__seed",
        "__width",
    )

    def __init__(self, n: int, *, seed: int = 0, rounds: int = 4) -> None:
        if n <= 0:
            msg = "n must be > 0"
            raise ValueError(msg)
        if rounds < (minimum_rounds := 4):
            msg = (
                f"{minimum_rounds} rounds is the theoretical minimum to reach"
                " provable pseudorandomness."
                " See: https://en.wikipedia.org/wiki/Feistel_cipher for more details."
            )
            raise ValueError(msg)

        self.__n = int(n)
        self.__seed = int(seed)
        self.__rounds = int(rounds)
        self.__width = max(1, (n - 1).bit_length())

        self.reset_counters()

    def __iter__(self) -> Iterator[int]:
        """Allows the object itself to be used as an iterator."""
        return self.stream()

    @override
    def __repr__(self) -> str:
        """Representation showing the range of the cycle."""
        return type(self).__name__ + f"[0, {self.n})"

    @property
    def epoch(self) -> int:
        """Number of fully completed permutations so far."""
        return self.__epoch

    @property
    def items_seen_in_epoch(self) -> int:
        """How many items have been produced in the current epoch."""
        return self.__items_seen_in_epoch

    @property
    def n(self) -> int:
        """The number of integers being returned in the range: [0, n)."""
        return self.__n

    def reset_counters(self) -> Self:
        """Reset the epoch counters to zero."""
        self.__epoch = 0
        self.__items_seen_in_epoch = 0
        return self

    def stream(self) -> Iterator[int]:
        """Infinite iterator. Each block of n is a random permutation of [0, n)."""
        while True:
            keys = self.__round_keys(
                self.__seed, self.__epoch, self.__rounds, self.__width
            )
            # Emit one permutation for this epoch
            while self.__items_seen_in_epoch < self.__n:
                x = self.__items_seen_in_epoch
                # Advance to next epoch if we iterated through the full range
                self.__items_seen_in_epoch += 1
                self.__epoch += self.__items_seen_in_epoch == self.__n
                self.__items_seen_in_epoch %= self.__n
                yield self.__permute(x, keys)

    def __permute(self, x: int, keys: Iterable[int]) -> int:
        """Format-preserving permutation with cycle-walking into [0, n)."""
        y = x
        while True:
            y = self.__feistel(y, keys)
            if y < self.__n:
                return y

    def __feistel(self, x: int, keys: Iterable[int]) -> int:
        """Feistel over domain 0..2**width-1."""
        width = self.__width
        left_bits = width // 2
        right_bits = width - left_bits

        lmask = (1 << left_bits) - 1
        rmask = (1 << right_bits) - 1

        left = (x >> right_bits) & lmask
        right = x & rmask

        for key in keys:
            f = self.__round_function(right, key, left_bits)
            left, right = right, (left ^ f) & rmask

        return ((left & rmask) << right_bits) | (right & rmask)

    @staticmethod
    def __round_function(right: int, key: int, out_bits: int) -> int:
        """Round function using BLAKE2s as a PRF to produce out_bits bits."""
        h = hashlib.blake2s(digest_size=4)
        h.update(right.to_bytes(8, "big"))
        h.update(key.to_bytes(8, "big"))
        v = int.from_bytes(h.digest(), "big")
        return v & ((1 << out_bits) - 1)

    @staticmethod
    def __round_keys(seed: int, epoch: int, rounds: int, width: int) -> list[int]:
        """Derive per-epoch round keys deterministically."""
        keys: list[int] = []
        golden: Final[int] = 0x9E3779B97F4A7C15
        """64-bit “golden ratio” multiplier used for Fibonacci hashing."""

        base = (
            (seed & ((1 << 64) - 1))
            ^ ((epoch * golden) & ((1 << 64) - 1))
            ^ (width << 32)
        )

        for current_round in range(rounds):
            h = hashlib.blake2s(digest_size=8)
            h.update(base.to_bytes(16, "big", signed=False))
            h.update(current_round.to_bytes(4, "big"))
            key = int.from_bytes(h.digest(), "big")
            keys.append(key)
            base ^= key

        return keys
