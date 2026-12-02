
"""
Causal consistency diagnostics for sampled trajectories.

This module checks whether successive trajectory samples respect
a maximum signal propagation speed in flat spacetime.

Conventions
-----------
- Coordinate ordering: (t, x_1, ..., x_n).
- Time is expressed in units compatible with spatial coordinates.
- The metric convention is Minkowski: ds² = -c²dt² + dx².
- A segment is causally admissible when its spatial displacement
  does not exceed c * dt, within explicit numerical tolerances.

Scope
-----
This is a flat-spacetime trajectory diagnostic. It does not evaluate
causal structure in a Kerr or other curved spacetime metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class CausalStatus(str, Enum):
    CONSISTENT = "consistent"
    VIOLATION = "violation"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True)
class CausalTolerance:
    """Absolute and relative tolerances for causal inequalities."""

    absolute: float = 1e-10
    relative: float = 1e-10

    def validate(self) -> None:
        for name, value in (
            ("absolute", self.absolute),
            ("relative", self.relative),
        ):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a real number.")

            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"{name} must be a real number.")

            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be finite and non-negative."
                )


@dataclass(frozen=True)
class CausalConsistencyResult:
    """Result of a sampled-trajectory causal consistency check."""

    status: CausalStatus
    sample_count: int
    segment_count: int
    maximum_speed: float | None
    maximum_speed_ratio: float | None
    violating_segments: tuple[int, ...]
    reasons: tuple[str, ...]

    @property
    def consistent(self) -> bool:
        return self.status is CausalStatus.CONSISTENT


def _stable_euclidean_norm(vector: np.ndarray) -> float:
    """Compute a Euclidean norm with scaling to reduce overflow."""

    values = np.asarray(vector, dtype=float).ravel()

    if values.size == 0:
        return 0.0

    scale = float(np.max(np.abs(values)))

    if scale == 0.0:
        return 0.0

    if not np.isfinite(scale):
        return float("inf")

    normalized = values / scale
    normalized_norm = float(
        np.sqrt(np.sum(normalized * normalized))
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = scale * normalized_norm

    return float(result)


def _validate_inputs(
    times: np.ndarray,
    positions: np.ndarray,
    speed_limit: float,
) -> tuple[np.ndarray, np.ndarray, float]:

    time_values = np.asarray(times, dtype=float)
    position_values = np.asarray(positions, dtype=float)

    if time_values.ndim != 1:
        raise ValueError("times must be a one-dimensional array.")

    if position_values.ndim != 2:
        raise ValueError(
            "positions must be a two-dimensional array "
            "with shape (samples, spatial_dimensions)."
        )

    if time_values.size < 2:
        raise ValueError("At least two time samples are required.")

    if position_values.shape[0] != time_values.size:
        raise ValueError(
            "times and positions must contain the same number of samples."
        )

    if position_values.shape[1] < 1:
        raise ValueError(
            "At least one spatial dimension is required."
        )

    if not np.all(np.isfinite(time_values)):
        raise ValueError("times must contain only finite values.")

    if not np.all(np.isfinite(position_values)):
        raise ValueError(
            "positions must contain only finite values."
        )

    if np.any(np.diff(time_values) <= 0):
        raise ValueError(
            "Time samples must be strictly increasing."
        )

    if isinstance(speed_limit, (bool, np.bool_)):
        raise TypeError("speed_limit must be a real number.")

    if not isinstance(
        speed_limit,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("speed_limit must be a real number.")

    speed_limit = float(speed_limit)

    if not np.isfinite(speed_limit) or speed_limit <= 0:
        raise ValueError(
            "speed_limit must be finite and strictly positive."
        )

    return time_values, position_values, speed_limit


def evaluate_causal_consistency(
    times: np.ndarray,
    positions: np.ndarray,
    speed_limit: float = 1.0,
    tolerance: CausalTolerance | None = None,
) -> CausalConsistencyResult:
    """
    Evaluate causal consistency along a sampled trajectory.

    Parameters
    ----------
    times:
        Strictly increasing coordinate times.

    positions:
        Spatial coordinates with shape
        (number_of_samples, spatial_dimensions).

    speed_limit:
        Maximum admissible propagation speed. Use 1.0 in
        geometrized units where c = 1.

    tolerance:
        Absolute and relative tolerances applied to each segment.

    Returns
    -------
    CausalConsistencyResult
        Consistency status and diagnostic measurements.

    Notes
    -----
    The speed ratio is:

        spatial_displacement / (speed_limit * elapsed_time)

    A ratio <= 1 is causally admissible before tolerance.
    """

    if tolerance is None:
        tolerance = CausalTolerance()

    if not isinstance(tolerance, CausalTolerance):
        raise TypeError(
            "tolerance must be a CausalTolerance instance."
        )

    tolerance.validate()

    time_values, position_values, speed_limit = _validate_inputs(
        times,
        positions,
        speed_limit,
    )

    violating_segments: list[int] = []
    segment_speeds: list[float] = []
    segment_ratios: list[float] = []
    reasons: list[str] = []

    for index in range(time_values.size - 1):
        dt = float(
            time_values[index + 1] - time_values[index]
        )

        with np.errstate(over="ignore", invalid="ignore"):
            displacement_vector = (
                position_values[index + 1]
                - position_values[index]
            )

        if not np.all(np.isfinite(displacement_vector)):
            return CausalConsistencyResult(
                status=CausalStatus.INDETERMINATE,
                sample_count=int(time_values.size),
                segment_count=int(time_values.size - 1),
                maximum_speed=None,
                maximum_speed_ratio=None,
                violating_segments=tuple(violating_segments),
                reasons=(
                    "A spatial displacement overflowed during "
                    "subtraction; the segment cannot be evaluated.",
                ),
            )

        displacement = _stable_euclidean_norm(
            displacement_vector
        )

        if not np.isfinite(displacement):
            return CausalConsistencyResult(
                status=CausalStatus.INDETERMINATE,
                sample_count=int(time_values.size),
                segment_count=int(time_values.size - 1),
                maximum_speed=None,
                maximum_speed_ratio=None,
                violating_segments=tuple(violating_segments),
                reasons=(
                    "A spatial displacement norm is not finite.",
                ),
            )

        with np.errstate(over="ignore", invalid="ignore"):
            maximum_displacement = speed_limit * dt

        if not np.isfinite(maximum_displacement):
            return CausalConsistencyResult(
                status=CausalStatus.INDETERMINATE,
                sample_count=int(time_values.size),
                segment_count=int(time_values.size - 1),
                maximum_speed=None,
                maximum_speed_ratio=None,
                violating_segments=tuple(violating_segments),
                reasons=(
                    "The admissible displacement bound is not finite.",
                ),
            )

        allowed_displacement = (
            maximum_displacement
            + tolerance.absolute
            + tolerance.relative * maximum_displacement
        )

        if not np.isfinite(allowed_displacement):
            return CausalConsistencyResult(
                status=CausalStatus.INDETERMINATE,
                sample_count=int(time_values.size),
                segment_count=int(time_values.size - 1),
                maximum_speed=None,
                maximum_speed_ratio=None,
                violating_segments=tuple(violating_segments),
                reasons=(
                    "The tolerance-adjusted displacement bound "
                    "is not finite.",
                ),
            )

        speed = displacement / dt

        if not np.isfinite(speed):
            return CausalConsistencyResult(
                status=CausalStatus.INDETERMINATE,
                sample_count=int(time_values.size),
                segment_count=int(time_values.size - 1),
                maximum_speed=None,
                maximum_speed_ratio=None,
                violating_segments=tuple(violating_segments),
                reasons=(
                    "A segment speed is not finite.",
                ),
            )

        ratio = (
            displacement / maximum_displacement
            if maximum_displacement > 0.0
            else (
                0.0 if displacement == 0.0
                else float("inf")
            )
        )

        segment_speeds.append(float(speed))
        segment_ratios.append(float(ratio))

        if displacement > allowed_displacement:
            violating_segments.append(index)

    if violating_segments:
        status = CausalStatus.VIOLATION
        reasons.append(
            "One or more trajectory segments exceed the "
            "causal propagation bound."
        )
    else:
        status = CausalStatus.CONSISTENT
        reasons.append(
            "All sampled segments satisfy the causal "
            "propagation bound within tolerance."
        )

    maximum_speed = (
        max(segment_speeds)
        if segment_speeds
        else None
    )

    maximum_speed_ratio = (
        max(segment_ratios)
        if segment_ratios
        else None
    )

    return CausalConsistencyResult(
        status=status,
        sample_count=int(time_values.size),
        segment_count=int(time_values.size - 1),
        maximum_speed=maximum_speed,
        maximum_speed_ratio=maximum_speed_ratio,
        violating_segments=tuple(violating_segments),
        reasons=tuple(reasons),
    )


def self_test() -> None:
    """Run basic causal consistency tests."""

    # Subluminal trajectory.
    consistent = evaluate_causal_consistency(
        times=np.array([0.0, 1.0, 2.0]),
        positions=np.array([
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
        ]),
        speed_limit=1.0,
    )

    assert consistent.status is CausalStatus.CONSISTENT
    assert consistent.maximum_speed is not None
    assert np.isclose(consistent.maximum_speed, 0.5)

    # Null trajectory: displacement equals c * dt.
    null_trajectory = evaluate_causal_consistency(
        times=np.array([0.0, 1.0]),
        positions=np.array([
            [0.0],
            [1.0],
        ]),
        speed_limit=1.0,
    )

    assert null_trajectory.status is CausalStatus.CONSISTENT
    assert np.isclose(null_trajectory.maximum_speed_ratio, 1.0)

    # Superluminal segment.
    violation = evaluate_causal_consistency(
        times=np.array([0.0, 1.0]),
        positions=np.array([
            [0.0],
            [1.5],
        ]),
        speed_limit=1.0,
    )

    assert violation.status is CausalStatus.VIOLATION
    assert violation.violating_segments == (0,)

    # Multiple spatial dimensions.
    multidimensional = evaluate_causal_consistency(
        times=np.array([0.0, 2.0]),
        positions=np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ]),
        speed_limit=1.0,
    )

    assert multidimensional.status is CausalStatus.CONSISTENT

    # Invalid time ordering.
    try:
        evaluate_causal_consistency(
            times=np.array([0.0, 1.0, 0.5]),
            positions=np.zeros((3, 2)),
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Non-increasing times should raise ValueError."
        )

    # Invalid spatial shape.
    try:
        evaluate_causal_consistency(
            times=np.array([0.0, 1.0]),
            positions=np.array([0.0, 1.0]),
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "One-dimensional positions should raise ValueError."
        )

    # Invalid speed limit.
    try:
        evaluate_causal_consistency(
            times=np.array([0.0, 1.0]),
            positions=np.zeros((2, 1)),
            speed_limit=0.0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "A zero speed limit should raise ValueError."
        )

    # Invalid tolerance.
    try:
        CausalTolerance(absolute=-1.0).validate()
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Negative absolute tolerance should raise ValueError."
        )


if __name__ == "__main__":
    self_test()
