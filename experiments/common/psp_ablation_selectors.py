"""Selector controls for the reportable PSP mechanism ablation.

All variants receive exactly the same role-tagged HSAR candidates and isolated
crop observations.  ``full_psp`` imports the released PSP optimizer; the other
three variants remove one stated modelling choice at a time.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


RELEASE_ROOT = Path(__file__).resolve().parents[2]
PSP_DIR = RELEASE_ROOT / "rtp" / "psp"
if str(PSP_DIR) not in sys.path:
    sys.path.insert(0, str(PSP_DIR))

from psp_selector import _bayes_factor, select_posterior_sufficient_pruning


EPS = 1e-12
TOLERANCE = 64.0 * math.ulp(1.0)
VARIANTS = ("all_hsar_crops", "uniform_cardinality_prior", "independent_roles", "full_psp")


def _logsumexp(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return -math.inf
    anchor = max(finite)
    return anchor + math.log(sum(math.exp(value - anchor) for value in finite))


def _log_elementary(log_factors: Sequence[float]) -> np.ndarray:
    values = np.full(len(log_factors) + 1, -np.inf, dtype=np.float64)
    values[0] = 0.0
    for position, factor in enumerate(log_factors):
        for cardinality in range(position + 1, 0, -1):
            values[cardinality] = np.logaddexp(values[cardinality], factor + values[cardinality - 1])
    return values


def _log_cardinality_prior(cardinality: int, count: int, prior: str) -> float:
    if not 1 <= cardinality <= count:
        return -math.inf
    if prior == "scale_free":
        normalizer = 1.0 - 1.0 / (count + 1.0)
        return -math.log(cardinality * (cardinality + 1.0) * normalizer)
    if prior == "uniform":
        return -math.log(float(count))
    raise ValueError(f"Unknown cardinality prior: {prior}")


@dataclass(frozen=True)
class RolePosterior:
    entries: tuple[int, ...]
    log_factors: tuple[float, ...]
    prior: str
    log_normalizer: float

    @classmethod
    def from_rows(cls, role: int, rows: Sequence[Mapping[str, object]], prior: str) -> "RolePosterior":
        selected = sorted(
            (row for row in rows if int(row["entity_pos"]) == role),
            key=lambda row: int(row["entry_idx"]),
        )
        if not selected:
            raise ValueError(f"Role {role} has no crop observations")
        entries = tuple(int(row["entry_idx"]) for row in selected)
        if len(entries) != len(set(entries)):
            raise ValueError(f"Role {role} has duplicate crop observations")
        factors = tuple(math.log(max(float(_bayes_factor(row)), EPS)) for row in selected)
        elementary = _log_elementary(factors)
        count = len(entries)
        normalizer = _logsumexp([
            _log_cardinality_prior(cardinality, count, prior)
            - math.log(math.comb(count, cardinality))
            + float(elementary[cardinality])
            for cardinality in range(1, count + 1)
        ])
        return cls(entries, factors, prior, normalizer)

    def ranked_entries(self) -> tuple[int, ...]:
        order = sorted(range(len(self.entries)), key=lambda pos: (-self.log_factors[pos], self.entries[pos]))
        return tuple(self.entries[pos] for pos in order)

    def coverage(self, selected_entries: Sequence[int]) -> float:
        chosen = {int(value) for value in selected_entries}
        factors = [factor for entry, factor in zip(self.entries, self.log_factors) if entry in chosen]
        if not factors:
            return 0.0
        count = len(self.entries)
        elementary = _log_elementary(factors)
        numerator = _logsumexp([
            _log_cardinality_prior(cardinality, count, self.prior)
            - math.log(math.comb(count, cardinality))
            + float(elementary[cardinality])
            for cardinality in range(1, len(factors) + 1)
        ])
        return float(np.clip(math.exp(numerator - self.log_normalizer), 0.0, 1.0))


def _validate(role_count: int, candidate_indices: Sequence[int], observations: Sequence[Mapping[str, object]]) -> tuple[list[int], list[Mapping[str, object]]]:
    candidates = sorted({int(value) for value in candidate_indices})
    rows = sorted(observations, key=lambda row: int(row["entry_idx"]))
    if role_count < 1 or not candidates:
        raise ValueError("PSP ablation requires at least one role and candidate")
    if not rows:
        return candidates, rows
    observed = [int(row["entry_idx"]) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != set(candidates):
        raise ValueError("Observations must cover each role-tagged candidate exactly once")
    return candidates, rows


def _curves(posteriors: Sequence[RolePosterior]) -> list[list[dict]]:
    output: list[list[dict]] = []
    for posterior in posteriors:
        points = []
        ranked = posterior.ranked_entries()
        for cardinality in range(1, len(ranked) + 1):
            entries = tuple(sorted(ranked[:cardinality]))
            coverage = posterior.coverage(entries)
            points.append({
                "cardinality": cardinality,
                "selected_indices": list(entries),
                "coverage": coverage,
                "log_coverage": math.log(max(coverage, 1e-300)),
            })
        output.append(points)
    return output


def _joint_minimum(curves: Sequence[Sequence[Mapping[str, object]]]) -> tuple[list[int], list[int], float]:
    dynamic: dict[int, tuple[float, tuple[int, ...], tuple[int, ...]]] = {0: (0.0, tuple(), tuple())}
    for curve in curves:
        updated: dict[int, tuple[float, tuple[int, ...], tuple[int, ...]]] = {}
        for total, (log_coverage, selected, allocation) in dynamic.items():
            for point in curve:
                cardinality = int(point["cardinality"])
                state = (
                    log_coverage + float(point["log_coverage"]),
                    tuple(sorted(selected + tuple(int(value) for value in point["selected_indices"]))),
                    allocation + (cardinality,),
                )
                next_total = total + cardinality
                incumbent = updated.get(next_total)
                if incumbent is None or state[0] > incumbent[0] + 1e-15 or (abs(state[0] - incumbent[0]) <= 1e-15 and state[1] < incumbent[1]):
                    updated[next_total] = state
        dynamic = updated
    feasible = [(total, state) for total, state in dynamic.items() if state[0] > math.log(0.5) + TOLERANCE]
    if not feasible:
        raise RuntimeError("The complete candidate packet must satisfy the joint posterior constraint")
    _total, (log_coverage, selected, allocation) = min(feasible, key=lambda item: (item[0], -item[1][0], item[1][1]))
    return list(selected), list(allocation), float(math.exp(log_coverage))


def select_variant(name: str, role_count: int, candidate_indices: Sequence[int], observations: Sequence[Mapping[str, object]]) -> tuple[list[int], dict]:
    candidates, rows = _validate(role_count, candidate_indices, observations)
    if name not in VARIANTS:
        raise ValueError(f"Unknown PSP ablation variant: {name}")
    if not rows:
        return candidates, {"variant": name, "abstained": True, "selected_indices": candidates, "selected_cardinality": len(candidates)}
    if name == "full_psp":
        selected, diagnostics = select_posterior_sufficient_pruning(role_count, candidates, rows)
        return selected, {**diagnostics, "variant": name}
    prior = "uniform" if name == "uniform_cardinality_prior" else "scale_free"
    posteriors = [RolePosterior.from_rows(role, rows, prior) for role in range(role_count)]
    if name == "all_hsar_crops":
        selected = candidates
        allocation = [sum(1 for row in rows if int(row["entity_pos"]) == role) for role in range(role_count)]
    else:
        curves = _curves(posteriors)
        if name == "uniform_cardinality_prior":
            selected, allocation, _joint = _joint_minimum(curves)
        else:
            allocation, selected = [], []
            for curve in curves:
                point = next((entry for entry in curve if float(entry["coverage"]) > 0.5 + TOLERANCE), None)
                if point is None:
                    raise RuntimeError("The complete role candidate set must pass a strict majority")
                allocation.append(int(point["cardinality"]))
                selected.extend(int(value) for value in point["selected_indices"])
            selected = sorted(selected)
    coverages = [posterior.coverage(selected) for posterior in posteriors]
    return selected, {
        "variant": name,
        "abstained": False,
        "selected_indices": selected,
        "selected_cardinality": len(selected),
        "role_cardinalities": allocation,
        "role_coverages": coverages,
        "joint_coverage": float(math.prod(coverages)),
    }

