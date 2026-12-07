
#!/usr/bin/env python3
"""
KERR NEUTRON OBSERVATORY
Script 08 — Gravitational-wave-associated quantum coherence.

Purpose
-------
Separate:
1. Differential phase accumulation.
2. Ensemble averaging over phase realizations.
3. Environmental-state overlap after tracing unobserved degrees
   of freedom.

The script does not derive phase shifts from a gravitational-wave
metric. Those values must be supplied by a physically justified
upstream calculation.

Input:
    config/gw_decoherence_events.json

Output:
    results/gw_decoherence.json

Interpretation:
- A deterministic phase changes the phase of the off-diagonal
  density-matrix element, not its magnitude.
- Averaging over different phases can reduce ensemble coherence.
- An environmental overlap can reduce the reduced coherence
  after tracing over the environment.
- Ensemble averaging is not automatically proof of fundamental
  decoherence in an individual realization.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from pathlib import Path
from typing import Any


class DecoherenceInputError(ValueError):
    """Invalid input data."""


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecoherenceInputError(
            f"{name}: a finite number is required."
        )

    result = float(value)

    if not math.isfinite(result):
        raise DecoherenceInputError(
            f"{name}: value must be finite."
        )

    return result


def complex_pair(
    real_value: Any,
    imag_value: Any,
    name: str,
) -> complex:

    real = finite_number(real_value, f"{name}.real")
    imag = finite_number(imag_value, f"{name}.imag")

    return complex(real, imag)


def validate_overlap(value: complex, name: str) -> complex:
    magnitude = abs(value)

    if magnitude > 1.0 + 1e-10:
        raise DecoherenceInputError(
            f"{name}: overlap magnitude cannot exceed 1."
        )

    if magnitude > 1.0:
        value /= magnitude

    return value


def weighted_complex_mean(
    values: list[complex],
    weights: list[float],
) -> complex:

    total_weight = math.fsum(weights)

    if total_weight <= 0:
        raise DecoherenceInputError(
            "The sum of realization weights must be positive."
        )

    return sum(
        weight * value
        for weight, value in zip(weights, values)
    ) / total_weight


def serialize_complex(value: complex) -> dict[str, float]:
    return {
        "real": float(value.real),
        "imag": float(value.imag),
        "magnitude": float(abs(value)),
        "phase_rad": float(math.atan2(value.imag, value.real)),
    }


def load_realizations(data: dict[str, Any]) -> list[dict[str, Any]]:

    if not isinstance(data, dict):
        raise DecoherenceInputError(
            "Input root must be a JSON object."
        )

    realizations = data.get("realizations")

    if not isinstance(realizations, list) or not realizations:
        raise DecoherenceInputError(
            "'realizations' must be a non-empty JSON array."
        )

    parsed = []
    identifiers = set()

    for index, item in enumerate(realizations):

        if not isinstance(item, dict):
            raise DecoherenceInputError(
                f"Realization {index} must be an object."
            )

        required = (
            "realization_id",
            "weight",
            "differential_phase_rad",
        )

        missing = [
            key for key in required
            if key not in item
        ]

        if missing:
            raise DecoherenceInputError(
                f"Realization {index} missing fields: {missing}"
            )

        identifier = item["realization_id"]

        if not isinstance(identifier, str) or not identifier.strip():
            raise DecoherenceInputError(
                f"Realization {index}: invalid realization_id."
            )

        if identifier in identifiers:
            raise DecoherenceInputError(
                f"Duplicate realization_id: {identifier}"
            )

        identifiers.add(identifier)

        weight = finite_number(
            item["weight"],
            f"{identifier}.weight",
        )

        if weight < 0:
            raise DecoherenceInputError(
                f"{identifier}: weight cannot be negative."
            )

        phase = finite_number(
            item["differential_phase_rad"],
            f"{identifier}.differential_phase_rad",
        )

        # If no environmental overlap is provided, the environment
        # is treated as unchanged in this calculation.
        overlap = complex_pair(
            item.get("environment_overlap_real", 1.0),
            item.get("environment_overlap_imag", 0.0),
            f"{identifier}.environment_overlap",
        )

        overlap = validate_overlap(
            overlap,
            f"{identifier}.environment_overlap",
        )

        parsed.append({
            "realization_id": identifier,
            "weight": weight,
            "phase_rad": phase,
            "environment_overlap": overlap,
        })

    if math.fsum(item["weight"] for item in parsed) <= 0:
        raise DecoherenceInputError(
            "At least one realization must have positive weight."
        )

    return parsed


def analyze(data: dict[str, Any]) -> dict[str, Any]:

    realizations = load_realizations(data)

    weights = [
        item["weight"]
        for item in realizations
    ]

    phases = [
        complex(
            math.cos(item["phase_rad"]),
            math.sin(item["phase_rad"]),
        )
        for item in realizations
    ]

    overlaps = [
        item["environment_overlap"]
        for item in realizations
    ]

    # Phase-only ensemble average.
    phase_factor = weighted_complex_mean(
        phases,
        weights,
    )

    # Environmental overlap averaged independently.
    environment_factor = weighted_complex_mean(
        overlaps,
        weights,
    )

    # Joint average. This preserves possible correlations between
    # the phase and environmental overlap across realizations.
    joint_values = [
        phase * overlap
        for phase, overlap in zip(phases, overlaps)
    ]

    joint_factor = weighted_complex_mean(
        joint_values,
        weights,
    )

    total_weight = math.fsum(weights)

    normalized_weights = [
        weight / total_weight
        for weight in weights
    ]

    mean_phase = math.atan2(
        math.fsum(
            w * math.sin(item["phase_rad"])
            for w, item in zip(normalized_weights, realizations)
        ),
        math.fsum(
            w * math.cos(item["phase_rad"])
            for w, item in zip(normalized_weights, realizations)
        ),
    )

    return {
        "model": "KERR_NEUTRON_OBSERVATORY",
        "script": "08_gravitational_wave_decoherence.py",
        "status": "INPUT_DEPENDENT_ANALYSIS",
        "realization_count": len(realizations),
        "total_weight": total_weight,

        "phase_analysis": {
            "mean_phase_rad_circular": mean_phase,
            "ensemble_factor": serialize_complex(
                phase_factor
            ),
            "ensemble_coherence_magnitude": abs(
                phase_factor
            ),
            "interpretation": (
                "A reduction below unity indicates phase dispersion "
                "in the supplied ensemble. A single deterministic "
                "phase has unit magnitude."
            ),
        },

        "environment_analysis": {
            "mean_overlap": serialize_complex(
                environment_factor
            ),
            "mean_overlap_magnitude": abs(
                environment_factor
            ),
            "interpretation": (
                "Environmental overlaps represent supplied "
                "inner products between environmental states. "
                "Their physical derivation is external to this script."
            ),
        },

        "joint_reduced_coherence": {
            "multiplier": serialize_complex(
                joint_factor
            ),
            "coherence_magnitude": abs(joint_factor),
            "interpretation": (
                "The joint multiplier is the weighted average of "
                "exp(i differential_phase) times the environmental "
                "overlap. It is the reduced off-diagonal coherence "
                "multiplier under the supplied ensemble model."
            ),
        },

        "realizations": [
            {
                "realization_id": item["realization_id"],
                "weight": item["weight"],
                "differential_phase_rad": item["phase_rad"],
                "environment_overlap": serialize_complex(
                    item["environment_overlap"]
                ),
            }
            for item in realizations
        ],

        "limitations": [
            "No gravitational-wave metric is integrated here.",
            "No differential proper time is calculated here.",
            "No probe trajectory is calculated here.",
            "The phase values must be derived upstream.",
            "Environmental overlaps must be physically justified.",
            "The ensemble distribution must be justified independently.",
            "Ensemble averaging alone does not establish fundamental "
            "decoherence in a single realization.",
            "No detector or measurement back-action is modeled.",
        ],
    }


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Analyze phase dispersion and environmental "
            "coherence loss."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("config/gw_decoherence_events.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/gw_decoherence.json"),
    )

    args = parser.parse_args()

    if not args.input.is_file():
        print(
            f"ERROR: input file not found: {args.input}",
            file=sys.stderr,
        )
        return 2

    try:
        with args.input.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        report = analyze(data)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(
                report,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        print(f"Report written to: {args.output}")
        print("Status: INPUT_DEPENDENT_ANALYSIS")

        print(
            "Phase ensemble coherence: "
            f"{report['phase_analysis']['ensemble_coherence_magnitude']:.9g}"
        )

        print(
            "Joint reduced coherence: "
            f"{report['joint_reduced_coherence']['coherence_magnitude']:.9g}"
        )

        return 0

    except (
        OSError,
        json.JSONDecodeError,
        DecoherenceInputError,
    ) as exc:

        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
