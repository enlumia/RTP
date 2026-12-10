"""Exact Posterior-Sufficient Pruning (PSP).

Every HSAR predicate role owns one latent non-empty random finite witness
set. PSP returns the minimum-cardinality crop superset whose exact
factorized posterior probability of covering every role witness is strictly
greater than one half.  Role-internal top-k optimality and a role-allocation
dynamic program make the Bayes action exact rather than greedy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

try:
    from .finite_witness_posterior import LeafPosterior
except ImportError:
    from finite_witness_posterior import LeafPosterior


ALGORITHM_VERSION = "psp_v2_exact_factorized_finite_witness_pruning"
LOG_HALF = math.log(0.5)
EPS = 1e-12


def _bayes_factor(row: Mapping[str, object]) -> float:
    """Return the clipped evidence odds recorded for one candidate crop."""
    value = row.get("evidence_bayes_factor")
    if value is None:
        probability = float(row.get("valid_probability", 0.5))
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid PSP evidence probability: {probability}")
        value = probability / max(1.0 - probability, EPS)
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Invalid PSP evidence Bayes factor: {value}")
    return max(value, EPS)


def presence_observation_prompt(entity: object) -> str:
    """Canonical model-independent PSP observation for multi-role predicates."""
    return (
        "The supplied image is one candidate crop.\n"
        f"Target visual role: {entity}\n"
        "Return Y only if the target visual role is visibly present in this crop. "
        "Otherwise return N.\n"
        "Answer with exactly one symbol: Y or N."
    )


def option_null_observation_prompt(
    entity: object,
    question: object,
    symbols: Sequence[str],
) -> str:
    """Canonical answer-or-null PSP observation for unary predicates."""
    return (
        "The supplied image is one candidate crop for a target visual role.\n"
        f"Target visual role: {entity}\n"
        f"{question}\n"
        "Return X if the crop does not visibly contain the target role or does not provide "
        "enough visual evidence for the question. Otherwise return the answer option letter.\n"
        f"Answer with exactly one symbol from: {', '.join(symbols)}."
    )


def _role_curve(
    role_position: int,
    observations: Sequence[Mapping[str, object]],
) -> list[dict]:
    rows = sorted(
        (
            row for row in observations
            if int(row["entity_pos"]) == int(role_position)
        ),
        key=lambda row: int(row["entry_idx"]),
    )
    if not rows:
        raise ValueError(f"Predicate role {role_position} has no observations")
    leaf_id = f"role_{role_position}"
    typed_rows = [
        {**row, "leaf_bayes_factors": {leaf_id: _bayes_factor(row)}}
        for row in rows
    ]
    posterior = LeafPosterior.from_observations(typed_rows, leaf_id)
    # For each size, the highest-odds prefix maximizes this role's coverage.
    ranked = sorted(
        rows,
        key=lambda row: (-_bayes_factor(row), int(row["entry_idx"])),
    )
    curve = []
    for cardinality in range(1, len(ranked) + 1):
        selected = tuple(sorted(
            int(row["entry_idx"]) for row in ranked[:cardinality]
        ))
        coverage = posterior.coverage(selected)
        curve.append({
            "cardinality": int(cardinality),
            "selected_indices": selected,
            "coverage": float(coverage),
            "log_coverage": float(math.log(max(coverage, 1e-300))),
        })
    return curve


def select_posterior_sufficient_pruning(
    role_count: int,
    candidate_indices: Sequence[int],
    observations: Sequence[Mapping[str, object]],
) -> tuple[list[int], dict]:
    """Select the smallest packet with joint posterior coverage above 0.5.

    Candidate IDs are global entry_idx values; each observation also names its
    role in entity_pos. Return the selected IDs and per-role diagnostics.
    An empty observation list is the caller's all-singleton shortcut.
    """
    candidates = sorted(set(int(value) for value in candidate_indices))
    if role_count < 1 or not candidates:
        raise ValueError("PSP requires roles and HSAR candidate crops")
    rows = sorted(observations, key=lambda row: int(row["entry_idx"]))
    if not rows:
        return candidates, {
            "algorithm_version": ALGORITHM_VERSION,
            "abstained": True,
            "reason": "unobserved_singleton_shortcut",
            "selected_indices": candidates,
        }
    observed = [int(row["entry_idx"]) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != set(candidates):
        raise ValueError("PSP observations must cover every candidate exactly once")

    curves = [_role_curve(role, rows) for role in range(role_count)]
    # After each role, keep the best allocation for each total crop count.
    # Role independence makes log joint coverage additive.
    # State: total -> (log joint coverage, selected IDs, per-role counts).
    dynamic: dict[int, tuple[float, tuple[int, ...], tuple[int, ...]]] = {
        0: (0.0, tuple(), tuple())
    }
    for curve in curves:
        updated = {}
        for total, (log_coverage, selected, allocation) in dynamic.items():
            for point in curve:
                next_total = total + int(point["cardinality"])
                candidate = (
                    log_coverage + float(point["log_coverage"]),
                    tuple(sorted(selected + point["selected_indices"])),
                    allocation + (int(point["cardinality"]),),
                )
                incumbent = updated.get(next_total)
                if (
                    incumbent is None
                    or candidate[0] > incumbent[0] + 1e-15
                    or (
                        abs(candidate[0] - incumbent[0]) <= 1e-15
                        and candidate[1] < incumbent[1]
                    )
                ):
                    updated[next_total] = candidate
        dynamic = updated

    # The decision is strictly > 0.5; leave a margin for roundoff at the boundary.
    tolerance = 64.0 * math.ulp(1.0)
    feasible = [
        (total, value)
        for total, value in dynamic.items()
        if value[0] > LOG_HALF + tolerance
    ]
    if not feasible:
        raise RuntimeError("Full HSAR crop set must have unit posterior coverage")
    total, (log_coverage, selected, allocation) = min(
        feasible,
        key=lambda item: (
            item[0],
            -item[1][0],
            item[1][1],
        ),
    )
    role_coverages = [
        curves[role][allocation[role] - 1]["coverage"]
        for role in range(role_count)
    ]
    return list(selected), {
        "algorithm_version": ALGORITHM_VERSION,
        "mechanism": "posterior_sufficient_pruning",
        "posterior": "factorized_nonempty_random_finite_sets",
        "action": "exact_minimum_strict_majority_credible_superset",
        "abstained": False,
        "selected_indices": list(selected),
        "selected_cardinality": int(total),
        "role_cardinalities": list(allocation),
        "role_coverages": [float(value) for value in role_coverages],
        "joint_coverage": float(math.exp(log_coverage)),
        "role_curves": curves,
    }


__all__ = [
    "ALGORITHM_VERSION",
    "option_null_observation_prompt",
    "presence_observation_prompt",
    "select_posterior_sufficient_pruning",
]
