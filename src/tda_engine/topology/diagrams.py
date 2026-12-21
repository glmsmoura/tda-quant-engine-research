"""Persistence diagram data contract and finite-bar conventions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PersistenceDiagram:
    """Sorted persistence diagram for one or more homology dimensions.

    Essential H0 bars may be stored with ``death = inf`` in raw backend output;
    the backend caps them explicitly and records ``essential_h0_count``.
    Invariants: ``0 <= essential_h0_count <= number of H0 bars``; only the H0
    slice preserves the count (other dimensions report 0), and ``finite()``
    removes non-finite deaths and clears the count. ``from_triples`` accepts
    finite diagrams with integer homology dimensions only.
    """

    dim: np.ndarray
    birth: np.ndarray
    death: np.ndarray
    essential_h0_count: int = 0
    truncated: bool = False
    threshold: float | None = None

    def __post_init__(self) -> None:
        dim = np.asarray(self.dim)
        birth = np.asarray(self.birth, dtype=float)
        death = np.asarray(self.death, dtype=float)

        if dim.ndim != 1 or birth.ndim != 1 or death.ndim != 1:
            raise ValueError("dim, birth and death must be 1D arrays")
        if not (len(dim) == len(birth) == len(death)):
            raise ValueError("dim, birth and death must have the same length")
        if len(dim) > 0:
            if not np.issubdtype(dim.dtype, np.integer):
                if not np.all(np.isfinite(dim)) or not np.all(dim == np.round(dim)):
                    raise ValueError("dim must contain integer values")
                dim = dim.astype(int)
            if np.any(dim < 0):
                raise ValueError("dim values must be non-negative")
            if not np.all(np.isfinite(birth)):
                raise ValueError("birth values must be finite")
            if np.any(np.isnan(death)) or np.any(np.isneginf(death)):
                raise ValueError("death values must be finite or +inf")
            if np.any(birth < 0.0):
                raise ValueError("birth values must be non-negative")
            if np.any(birth > death):
                raise ValueError("birth must not exceed death")
        if (
            not isinstance(self.essential_h0_count, (int, np.integer))
            or self.essential_h0_count < 0
        ):
            raise ValueError("essential_h0_count must be a non-negative integer")
        h0_bars = int(np.sum(dim == 0)) if len(dim) else 0
        if self.essential_h0_count > h0_bars:
            raise ValueError("essential_h0_count cannot exceed the number of H0 bars")
        if self.threshold is not None and (not np.isfinite(self.threshold) or self.threshold < 0.0):
            raise ValueError("threshold must be non-negative and finite or None")

        if len(dim) > 1:
            order = np.lexsort((death, birth, dim))
            dim = dim[order]
            birth = birth[order]
            death = death[order]

        object.__setattr__(self, "dim", np.asarray(dim, dtype=int))
        object.__setattr__(self, "birth", np.asarray(birth, dtype=float))
        object.__setattr__(self, "death", np.asarray(death, dtype=float))
        object.__setattr__(self, "essential_h0_count", int(self.essential_h0_count))

    @classmethod
    def empty(cls, **kwargs: object) -> PersistenceDiagram:
        """Return an empty diagram with optional metadata."""
        return cls(
            dim=np.empty(0, dtype=int),
            birth=np.empty(0, dtype=float),
            death=np.empty(0, dtype=float),
            **kwargs,  # type: ignore[arg-type]
        )

    @classmethod
    def from_triples(cls, triples: object) -> PersistenceDiagram:
        """Build a finite diagram from rows ``(dim, birth, death)``."""
        array = np.asarray(triples, dtype=float)
        if array.size == 0:
            return cls.empty()
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError("triples must have shape (n, 3)")
        if not np.all(np.isfinite(array)):
            raise ValueError("from_triples requires finite values")
        if not np.all(array[:, 0] == np.round(array[:, 0])):
            raise ValueError("dim values must be integers")
        return cls(
            dim=array[:, 0].astype(int),
            birth=array[:, 1],
            death=array[:, 2],
        )

    @property
    def n_features(self) -> int:
        return int(len(self.dim))

    @property
    def is_empty(self) -> bool:
        return self.n_features == 0

    def lifetimes(self) -> np.ndarray:
        """Return ``death - birth`` for every stored bar."""
        return self.death - self.birth

    def for_dimension(self, dimension: int) -> PersistenceDiagram:
        """Return the sub-diagram for one homology dimension."""
        if not isinstance(dimension, (int, np.integer)) or dimension < 0:
            raise ValueError("dimension must be a non-negative integer")
        mask = self.dim == dimension
        essential = self.essential_h0_count if dimension == 0 else 0
        return PersistenceDiagram(
            dim=self.dim[mask],
            birth=self.birth[mask],
            death=self.death[mask],
            essential_h0_count=essential,
            truncated=self.truncated,
            threshold=self.threshold,
        )

    def finite(self) -> PersistenceDiagram:
        """Return only bars with finite death, clearing essential H0 count."""
        mask = np.isfinite(self.death)
        return PersistenceDiagram(
            dim=self.dim[mask],
            birth=self.birth[mask],
            death=self.death[mask],
            essential_h0_count=0,
            truncated=self.truncated,
            threshold=self.threshold,
        )

    def positive_bars(self, min_lifetime: float = 0.0) -> PersistenceDiagram:
        """Return finite bars whose lifetime is strictly above ``min_lifetime``.

        This is the frozen descriptor convention: zero-persistence bars are
        excluded by default (``min_lifetime = 0.0``), so an empty or
        zero-persistence-only diagram yields an empty descriptor view and every
        descriptor is zero. Metadata ``essential_h0_count`` is cleared because
        the descriptor view contains finite bars only.
        """
        if not np.isfinite(min_lifetime) or min_lifetime < 0.0:
            raise ValueError("min_lifetime must be non-negative and finite")
        lifetimes = self.death - self.birth
        mask = np.isfinite(self.death) & (lifetimes > min_lifetime)
        return PersistenceDiagram(
            dim=self.dim[mask],
            birth=self.birth[mask],
            death=self.death[mask],
            essential_h0_count=0,
            truncated=self.truncated,
            threshold=self.threshold,
        )
