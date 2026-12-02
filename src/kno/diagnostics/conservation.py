
"""
Conservation diagnostics for KERR_NEUTRON_OBSERVATORY.

This module evaluates the numerical conservation of user-specified
quantities along a simulation trajectory.

It supports:
- Absolute and relative conservation drift.
- Maximum and RMS deviation from an initial reference.
- Step-to-step variation.
- Optional tolerance-based validation.
- Explicit handling of non-finite and invalid data.

Important
---------
The module does not decide which physical quantities must be conserved.

That decision belongs to the physical model and its boundary conditions.
For example, energy may not be conserved for a subsystem exchanging energy
with its environment.

A numerical conservation test is not, by itself, proof of physical validity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Status definitions
# ---------------------------------------------------------------------------


class ConservationStatus(str, Enum):
    """Result of a conservation diagnostic."""

    CONSERVED_WITHIN_TOLERANCE = "conserved_within_tolerance"
    VIOLATION = "violation"
    INDETERMINATE = "indeterminate"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConservationTolerance:
    """
    Numerical tolerances for a conservation test.

    absolute:
        Maximum permitted absolute deviation from the reference value.

    relative:
        Maximum permitted relative deviation from the reference value.

    If the reference value is zero, relative deviation is undefined.
    In that case, only the absolute tolerance is used.
    """

    absolute: float = 1e-10
    relative: float = 1e-8

    def validate(self) -> None:
        """Validate tolerance values."""
        if not np.isfinite(self.absolute):
            raise ValueError("Absolute tolerance must be finite.")

        if not np.isfinite(self.relative):
            raise ValueError("Relative tolerance must be finite.")

        if self.absolute < 0.0:
            raise ValueError("Absolute tolerance must be non-negative.")

        if self.relative < 0.0:
            raise ValueError("Relative tolerance must be non-negative.")


@dataclass(frozen=True)
class ConservationResult:
    """Numerical conservation diagnostic for one physical quantity."""

    quantity_name: str
    status: ConservationStatus

    reference_value: float
    final_value: float

    maximum_absolute_drift: float
    rms_absolute_drift: float

    maximum_relative_drift: Optional[float]
    final_absolute_drift: float
    final_relative_drift: Optional[float]

    maximum_step_variation: float

    sample_count: int
    tolerance: ConservationTolerance

    explanation: str

    @property
    def passed(self) -> bool:
        """Return True only when the test is within tolerance."""
        return self.status == ConservationStatus.CONSERVED_WITHIN_TOLERANCE


@dataclass(frozen=True)
class ConservationReport:
    """Collection of conservation diagnostics."""

    results: tuple[ConservationResult, ...]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def violated(self) -> int:
        return sum(
            result.status == ConservationStatus.VIOLATION
            for result in self.results
        )

    @property
    def indeterminate(self) -> int:
        return sum(
            result.status == ConservationStatus.INDETERMINATE
            for result in self.results
        )

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed == self.total


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_quantity_name(name: str) -> str:
    """Validate and normalize a quantity name."""
    if not isinstance(name, str):
        raise TypeError("quantity_name must be a string.")

    normalized = name.strip()

    if not normalized:
        raise ValueError("quantity_name must not be empty.")

    return normalized


def _as_finite_series(
    values: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Convert a one-dimensional input into a finite float array."""
    try:
        series = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Values must be convertible to a numerical array."
        ) from exc

    if series.ndim != 1:
        raise ValueError("Values must be one-dimensional.")

    if series.size < 2:
        raise ValueError("At least two samples are required.")

    if not np.all(np.isfinite(series)):
        raise ValueError("Values must all be finite.")

    return series


def _validate_times(
    times: Optional[Sequence[float] | np.ndarray],
    sample_count: int,
) -> Optional[np.ndarray]:
    """Validate optional sample times."""
    if times is None:
        return None

    try:
        time_array = np.asarray(times, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Times must be convertible to a numerical array."
        ) from exc

    if time_array.ndim != 1:
        raise ValueError("Times must be one-dimensional.")

    if time_array.size != sample_count:
        raise ValueError(
            "Times and values must contain the same number of samples."
        )

    if not np.all(np.isfinite(time_array)):
        raise ValueError("Times must all be finite.")

    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError("Times must be strictly increasing.")

    return time_array


# ---------------------------------------------------------------------------
# Core diagnostic
# ---------------------------------------------------------------------------


def evaluate_conservation(
    quantity_name: str,
    values: Sequence[float] | np.ndarray,
    tolerance: Optional[ConservationTolerance] = None,
    times: Optional[Sequence[float] | np.ndarray] = None,
) -> ConservationResult:
    """
    Evaluate conservation along a numerical trajectory.

    The first sample is the reference value.

    Relative drift is defined as:

        |Q(t) - Q(0)| / |Q(0)|

    It is undefined when Q(0) = 0.

    Parameters
    ----------
    quantity_name:
        Name of the physical quantity.

    values:
        Samples of the quantity along the trajectory.

    tolerance:
        Absolute and relative tolerances.

    times:
        Optional strictly increasing sample times. When provided, the
        maximum step variation is still measured between adjacent samples;
        it is not interpreted as a time derivative.
    """
    name = _validate_quantity_name(quantity_name)
    series = _as_finite_series(values)

    selected_tolerance = (
        tolerance
        if tolerance is not None
        else ConservationTolerance()
    )

    if not isinstance(selected_tolerance, ConservationTolerance):
        raise TypeError(
            "tolerance must be a ConservationTolerance instance."
        )

    selected_tolerance.validate()

    _validate_times(times, series.size)

    reference = float(series[0])
    final = float(series[-1])

    absolute_drift = np.abs(series - reference)

    maximum_absolute = float(np.max(absolute_drift))
    rms_absolute = float(
        np.sqrt(np.mean(absolute_drift**2))
    )

    final_absolute = float(abs(final - reference))

    step_variation = np.abs(np.diff(series))
    maximum_step_variation = float(np.max(step_variation))

    if reference != 0.0:
        relative_drift = absolute_drift / abs(reference)

        maximum_relative: Optional[float] = float(
            np.max(relative_drift)
        )

        final_relative: Optional[float] = float(
            final_absolute / abs(reference)
        )

        absolute_ok = (
            maximum_absolute <= selected_tolerance.absolute
        )

        relative_ok = (
            maximum_relative <= selected_tolerance.relative
        )

        passed = absolute_ok or relative_ok

        if passed:
            status = ConservationStatus.CONSERVED_WITHIN_TOLERANCE
            explanation = (
                "La dérive satisfait au moins l'un des deux critères "
                "numériques : tolérance absolue ou relative."
            )
        else:
            status = ConservationStatus.VIOLATION
            explanation = (
                "La dérive dépasse simultanément les tolérances "
                "absolue et relative."
            )

    else:
        maximum_relative = None
        final_relative = None

        if maximum_absolute <= selected_tolerance.absolute:
            status = ConservationStatus.CONSERVED_WITHIN_TOLERANCE
            explanation = (
                "La référence initiale est nulle. "
                "La validation repose uniquement sur la tolérance absolue."
            )
        else:
            status = ConservationStatus.VIOLATION
            explanation = (
                "La référence initiale est nulle et la dérive dépasse "
                "la tolérance absolue."
            )

    return ConservationResult(
        quantity_name=name,
        status=status,
        reference_value=reference,
        final_value=final,
        maximum_absolute_drift=maximum_absolute,
        rms_absolute_drift=rms_absolute,
        maximum_relative_drift=maximum_relative,
        final_absolute_drift=final_absolute,
        final_relative_drift=final_relative,
        maximum_step_variation=maximum_step_variation,
        sample_count=int(series.size),
        tolerance=selected_tolerance,
        explanation=explanation,
    )


# ---------------------------------------------------------------------------
# Multiple quantities
# ---------------------------------------------------------------------------


def evaluate_conservation_report(
    quantities: dict[str, Sequence[float] | np.ndarray],
    tolerance: Optional[ConservationTolerance] = None,
) -> ConservationReport:
    """
    Evaluate several quantities independently.

    All quantities must have at least two finite samples. Their sample counts
    do not have to be identical because each series is evaluated separately.
    """
    if not isinstance(quantities, dict):
        raise TypeError("quantities must be a dictionary.")

    results: list[ConservationResult] = []

    for name, values in quantities.items():
        result = evaluate_conservation(
            quantity_name=name,
            values=values,
            tolerance=tolerance,
        )

        results.append(result)

    return ConservationReport(results=tuple(results))


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def conservation_residual(
    values: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Return the signed residual relative to the first sample.

        residual[i] = Q[i] - Q[0]
    """
    series = _as_finite_series(values)
    return series - series[0]


def relative_conservation_residual(
    values: Sequence[float] | np.ndarray,
) -> Optional[np.ndarray]:
    """
    Return the relative residual relative to the first sample.

    Return None when the initial reference is zero.
    """
    series = _as_finite_series(values)
    reference = float(series[0])

    if reference == 0.0:
        return None

    return (series - reference) / abs(reference)


def is_conserved(
    result: ConservationResult,
) -> bool:
    """Return whether a diagnostic passed its declared tolerance."""
    if not isinstance(result, ConservationResult):
        raise TypeError("result must be a ConservationResult.")

    return result.passed


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def _assert_close(
    actual: float,
    expected: float,
    tolerance: float = 1e-12,
) -> None:
    if not np.isclose(
        actual,
        expected,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise AssertionError(
            f"Expected {expected}, received {actual}."
        )


def _test_exact_conservation() -> None:
    values = np.array([10.0, 10.0, 10.0, 10.0])

    result = evaluate_conservation(
        "energy",
        values,
    )

    assert result.status == (
        ConservationStatus.CONSERVED_WITHIN_TOLERANCE
    )

    _assert_close(result.maximum_absolute_drift, 0.0)
    _assert_close(result.rms_absolute_drift, 0.0)


def _test_small_numerical_drift() -> None:
    values = np.array([
        10.0,
        10.0 + 1e-10,
        10.0 - 1e-10,
        10.0 + 2e-10,
    ])

    tolerance = ConservationTolerance(
        absolute=1e-8,
        relative=1e-8,
    )

    result = evaluate_conservation(
        "angular_momentum",
        values,
        tolerance,
    )

    assert result.passed


def _test_conservation_violation() -> None:
    values = np.array([10.0, 10.5, 11.0, 12.0])

    tolerance = ConservationTolerance(
        absolute=1e-6,
        relative=1e-6,
    )

    result = evaluate_conservation(
        "energy",
        values,
        tolerance,
    )

    assert result.status == ConservationStatus.VIOLATION
    _assert_close(result.maximum_absolute_drift, 2.0)
    _assert_close(result.final_relative_drift, 0.2)


def _test_zero_reference() -> None:
    values = np.array([0.0, 1e-12, -1e-12])

    tolerance = ConservationTolerance(
        absolute=1e-10,
        relative=1e-8,
    )

    result = evaluate_conservation(
        "constraint",
        values,
        tolerance,
    )

    assert result.maximum_relative_drift is None
    assert result.final_relative_drift is None
    assert result.passed


def _test_zero_reference_violation() -> None:
    values = np.array([0.0, 0.1, 0.2])

    result = evaluate_conservation(
        "constraint",
        values,
        ConservationTolerance(
            absolute=1e-6,
            relative=1e-8,
        ),
    )

    assert result.status == ConservationStatus.VIOLATION


def _test_residual_functions() -> None:
    values = np.array([4.0, 4.5, 3.5])

    residual = conservation_residual(values)
    relative = relative_conservation_residual(values)

    np.testing.assert_allclose(
        residual,
        np.array([0.0, 0.5, -0.5]),
    )

    np.testing.assert_allclose(
        relative,
        np.array([0.0, 0.125, -0.125]),
    )


def _test_report() -> None:
    report = evaluate_conservation_report(
        {
            "energy": [5.0, 5.0, 5.0],
            "angular_momentum": [2.0, 2.1, 2.2],
        },
        tolerance=ConservationTolerance(
            absolute=1e-8,
            relative=1e-8,
        ),
    )

    assert report.total == 2
    assert report.passed == 1
    assert report.violated == 1
    assert not report.all_passed


def _test_time_validation() -> None:
    try:
        evaluate_conservation(
            "energy",
            [1.0, 1.0, 1.0],
            times=[0.0, 2.0, 1.0],
        )
    except ValueError:
        return

    raise AssertionError("Non-increasing times were accepted.")


def _test_invalid_inputs() -> None:
    invalid_cases = [
        [],
        [1.0],
        [1.0, np.nan],
        [1.0, np.inf],
        [[1.0, 2.0], [3.0, 4.0]],
    ]

    for values in invalid_cases:
        try:
            evaluate_conservation("test", values)
        except ValueError:
            continue

        raise AssertionError(
            f"Invalid values were accepted: {values}"
        )


def run_self_tests() -> None:
    """Run all local conservation diagnostic tests."""
    _test_exact_conservation()
    _test_small_numerical_drift()
    _test_conservation_violation()
    _test_zero_reference()
    _test_zero_reference_violation()
    _test_residual_functions()
    _test_report()
    _test_time_validation()
    _test_invalid_inputs()


if __name__ == "__main__":
    run_self_tests()
    print("conservation.py: self-tests passed.")
```
