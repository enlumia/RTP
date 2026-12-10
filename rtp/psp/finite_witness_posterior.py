"""Finite-witness posterior used by the exact PSP selector.

For one visual role, this module evaluates the posterior probability that a
selected crop subset covers its latent non-empty finite witness set. The PSP
selector combines role-wise values with an exact cardinality allocation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


EPS = 1e-12


def _cardinality_log_prior(cardinality: int, count: int) -> float:
    if not 1 <= cardinality <= count:
        return -math.inf
    normalizer = 1.0 - 1.0 / (float(count) + 1.0)
    return -math.log(float(cardinality) * float(cardinality + 1) * normalizer)


def _log_elementary(log_factors: Sequence[float]) -> np.ndarray:
    """Log elementary symmetric polynomials of exp(log_factors)."""
    count = len(log_factors)
    values = np.full(count + 1, -np.inf, dtype=np.float64)
    values[0] = 0.0
    for position, factor in enumerate(log_factors):
        # Descending k prevents the current factor from being used twice.
        for cardinality in range(position + 1, 0, -1):
            values[cardinality] = np.logaddexp(
                values[cardinality], factor + values[cardinality - 1]
            )
    return values


def _logsumexp(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


@dataclass(frozen=True)
class LeafPosterior:
    """Posterior over nonempty witness subsets for a single visual role.

    The cardinality prior is proportional to 1 / (k * (k + 1)); subsets of
    equal size share the prior mass. Evidence weights are products of crop odds.
    """
    leaf_id: str
    entry_indices: tuple[int, ...]
    log_factors: tuple[float, ...]
    log_normalizer: float
    map_indices: tuple[int, ...]
    map_probability: float

    @classmethod
    def from_observations(
        cls, observations: Sequence[Mapping[str, object]], leaf_id: str
    ) -> "LeafPosterior":
        rows = sorted(observations, key=lambda row: int(row["entry_idx"]))
        if not rows:
            raise ValueError("Program-complete closure requires at least one crop")
        entry_indices = tuple(int(row["entry_idx"]) for row in rows)
        if len(entry_indices) != len(set(entry_indices)):
            raise ValueError("Crop entry indices must be unique")
        factors = []
        for row in rows:
            by_leaf = row.get("leaf_bayes_factors")
            if not isinstance(by_leaf, Mapping) or leaf_id not in by_leaf:
                raise ValueError(f"Missing Bayes factor for leaf {leaf_id}")
            value = float(by_leaf[leaf_id])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"Invalid Bayes factor for leaf {leaf_id}: {value}")
            factors.append(max(value, EPS))
        log_factors = tuple(math.log(value) for value in factors)
        count = len(rows)
        elementary = _log_elementary(log_factors)
        # Divide each cardinality's prior mass among all C(count, k) subsets.
        terms = [
            _cardinality_log_prior(cardinality, count)
            - math.log(math.comb(count, cardinality))
            + float(elementary[cardinality])
            for cardinality in range(1, count + 1)
        ]
        log_normalizer = _logsumexp(terms)

        # For fixed cardinality, the MAP subset consists of the largest BFs.
        ranked = sorted(
            range(count), key=lambda position: (-log_factors[position], entry_indices[position])
        )
        map_candidates = []
        cumulative = 0.0
        for cardinality, position in enumerate(ranked, start=1):
            cumulative += log_factors[position]
            score = (
                _cardinality_log_prior(cardinality, count)
                - math.log(math.comb(count, cardinality))
                + cumulative
                - log_normalizer
            )
            map_candidates.append((score, cardinality))
        map_log_probability, map_cardinality = max(
            map_candidates, key=lambda item: (item[0], -item[1])
        )
        map_positions = ranked[:map_cardinality]
        return cls(
            leaf_id=str(leaf_id),
            entry_indices=entry_indices,
            log_factors=log_factors,
            log_normalizer=float(log_normalizer),
            map_indices=tuple(sorted(entry_indices[position] for position in map_positions)),
            map_probability=float(math.exp(map_log_probability)),
        )

    def coverage(self, selected_indices: Sequence[int]) -> float:
        """Return P(H is contained in selected_indices | crop observations)."""
        selected = set(int(value) for value in selected_indices)
        local = [
            self.log_factors[position]
            for position, entry_idx in enumerate(self.entry_indices)
            if entry_idx in selected
        ]
        if not local:
            return 0.0
        count = len(self.entry_indices)
        elementary = _log_elementary(local)
        # Keep the full candidate count in the prior. Only the numerator's
        # witness subsets are restricted to the selected crops.
        log_numerator = _logsumexp(
            [
                _cardinality_log_prior(cardinality, count)
                - math.log(math.comb(count, cardinality))
                + float(elementary[cardinality])
                for cardinality in range(1, len(local) + 1)
            ]
        )
        return float(np.clip(math.exp(log_numerator - self.log_normalizer), 0.0, 1.0))


__all__ = ["LeafPosterior"]
