
"""
Convergence diagnostics for numerical simulations.

The module evaluates convergence across a sequence of numerical
resolutions. It supports scalar and vector observables and reports:

- successive-resolution differences;
- absolute and relative convergence errors;
- observed convergence order when estimable;
- convergence status under explicit tolerances.

The module does not establish physical validity. It only evaluates
numerical convergence of the supplied observables.

Conventions
-----------
- Resolutions must be strictly increasing.
- Observable arrays must have identical shapes.
- The last two resolutions are used for the final convergence test.
- The observed order is estimated only when at least three
  resolutions are available and the differences permit it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np


class ConvergenceStatus(str, Enum):
    CONVERGED = "converged"
    NOT_CONVERGED = "not_converged"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True)
class ConvergenceTolerance:
    """Numerical convergence thresholds."""

    absolute: float = 1e-8
    relative: float = 1e-6

    def validate(self) -> None:
        for name, value in (
            ("absolute", self.absolute),
            ("relative", self.relative),
        ):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a real number.")

            if not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"{name} must be a real number.")

            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be finite and non-negative."
                )


@dataclass(frozen=True)
class ConvergenceResult:
    """Result of a convergence evaluation."""

    status: ConvergenceStatus
    absolute_error: float | None
    relative_error: float | None
    observed_order: float | None
    resolution_count: int
    reasons: tuple[str, ...]

    @property
    def converged(self) -> bool:
        return self.status is ConvergenceStatus.CONVERGED


def _validate_resolutions(
    resolutions: Sequence[float],
) -> np.ndarray:
    values = np.asarray(resolutions, dtype=float)

    if values.ndim != 1:
        raise ValueError("Resolutions must be a one-dimensional sequence.")

    if values.size < 2:
        raise ValueError("At least two resolutions are required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Resolutions must contain only finite values.")

    if np.any(values <= 0):
        raise ValueError("Resolutions must be strictly positive.")

    if np.any(np.diff(values) <= 0):
        raise ValueError("Resolutions must be strictly increasing.")

    return values


def _validate_observables(
    observables: Sequence[np.ndarray],
) -> list[np.ndarray]:
    if len(observables) < 2:
        raise ValueError("At least two observable arrays are required.")

    arrays = [
        np.asarray(value, dtype=float)
        for value in observables
    ]

    reference_shape = arrays[0].shape

    for index, array in enumerate(arrays):
        if array.shape != reference_shape:
            raise ValueError(
                "All observable arrays must have identical shapes; "
                f"index {index} has shape {array.shape}, "
                f"expected {reference_shape}."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"Observable array {index} contains non-finite values."
            )

    return arrays


def _stable_norm(array: np.ndarray) -> float:
    """Compute a Euclidean norm with scaling to reduce overflow."""

    flat = np.ravel(array)

    if flat.size == 0:
        return 0.0

    scale = float(np.max(np.abs(flat)))

    if scale == 0.0:
        return 0.0

    if not np.isfinite(scale):
        return float("inf")

    normalized = flat / scale
    normalized_norm = float(np.sqrt(np.sum(normalized * normalized)))

    with np.errstate(over="ignore", invalid="ignore"):
        result = scale * normalized_norm

    return float(result)


def _stable_rms(array: np.ndarray) -> float:
    """Compute root-mean-square using a scaled representation."""

    flat = np.ravel(array)

    if flat.size == 0:
        return 0.0

    scale = float(np.max(np.abs(flat)))

    if scale == 0.0:
        return 0.0

    if not np.isfinite(scale):
        return float("inf")

    normalized = flat / scale
    normalized_rms = float(np.sqrt(np.mean(normalized * normalized)))

    with np.errstate(over="ignore", invalid="ignore"):
        result = scale * normalized_rms

    return float(result)


def _observed_order(
    resolutions: np.ndarray,
    differences: list[float],
) -> float | None:
    """
    Estimate the observed convergence order.

    For uniformly refined resolutions with ratio r, the estimate is:

        p = log(e1 / e2) / log(r)

    For non-uniform refinement, this implementation uses the ratio
    of the final two resolution increments. It is therefore an
    approximate diagnostic, not a general Richardson extrapolation.
    """

    if len(differences) < 2:
        return None

    e1 = differences[-2]
    e2 = differences[-1]

    if (
        not np.isfinite(e1)
        or not np.isfinite(e2)
        or e1 <= 0.0
        or e2 <= 0.0
    ):
        return None

    h1 = resolutions[-2]
    h2 = resolutions[-1]

    if h2 <= h1:
        return None

    ratio = h2 / h1

    if ratio <= 1.0:
        return None

    return float(np.log(e1 / e2) / np.log(ratio))


def evaluate_convergence(
    resolutions: Sequence[float],
    observables: Sequence[np.ndarray],
    tolerance: ConvergenceTolerance | None = None,
) -> ConvergenceResult:
    """
    Evaluate convergence across numerical resolutions.

    Parameters
    ----------
    resolutions:
        Strictly increasing positive resolution parameters.
        They may represent grid spacing, time step, or another
        refinement parameter. Smaller values conventionally indicate
        finer resolution; in that case, supply them in descending
        order only after transforming them into a refinement index.
        This function itself requires increasing values.

    observables:
        One observable array for each resolution, ordered consistently
        with the resolutions.

    tolerance:
        Absolute and relative convergence thresholds.

    Returns
    -------
    ConvergenceResult
        Final status, error estimates, and optional observed order.
    """

    if tolerance is None:
        tolerance = ConvergenceTolerance()

    if not isinstance(tolerance, ConvergenceTolerance):
        raise TypeError("tolerance must be a ConvergenceTolerance.")

    tolerance.validate()

    resolution_values = _validate_resolutions(resolutions)
    arrays = _validate_observables(observables)

    if len(resolution_values) != len(arrays):
        raise ValueError(
            "The number of resolutions must match the number "
            "of observable arrays."
        )

    differences: list[float] = []

    for previous, current in zip(arrays[:-1], arrays[1:]):
        with np.errstate(over="ignore", invalid="ignore"):
            difference = current - previous

        if not np.all(np.isfinite(difference)):
            return ConvergenceResult(
                status=ConvergenceStatus.INDETERMINATE,
                absolute_error=None,
                relative_error=None,
                observed_order=None,
                resolution_count=len(arrays),
                reasons=(
                    "Overflow or invalid values occurred while "
                    "computing successive differences.",
                ),
            )

        norm = _stable_rms(difference)

        if not np.isfinite(norm):
            return ConvergenceResult(
                status=ConvergenceStatus.INDETERMINATE,
                absolute_error=None,
                relative_error=None,
                observed_order=None,
                resolution_count=len(arrays),
                reasons=(
                    "The absolute convergence error is not finite.",
                ),
            )

        differences.append(norm)

    absolute_error = differences[-1]

    reference_norm = _stable_rms(arrays[-1])

    if not np.isfinite(reference_norm):
        return ConvergenceResult(
            status=ConvergenceStatus.INDETERMINATE,
            absolute_error=absolute_error,
            relative_error=None,
            observed_order=None,
            resolution_count=len(arrays),
            reasons=(
                "The reference observable norm is not finite.",
            ),
        )

    if reference_norm == 0.0:
        relative_error = (
            0.0 if absolute_error == 0.0 else None
        )
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            relative_error = absolute_error / reference_norm

        if not np.isfinite(relative_error):
            relative_error = None

    observed_order = _observed_order(
        resolution_values,
        differences,
    )

    reasons: list[str] = []

    absolute_ok = absolute_error <= tolerance.absolute

    relative_ok = (
        relative_error is not None
        and relative_error <= tolerance.relative
    )

    if absolute_ok and (
        relative_ok or relative_error is None
    ):
        status = ConvergenceStatus.CONVERGED
        reasons.append(
            "The absolute convergence error satisfies its tolerance."
        )

        if relative_error is not None:
            reasons.append(
                "The relative convergence error satisfies its tolerance."
            )

    elif relative_error is None:
        status = ConvergenceStatus.INDETERMINATE
        reasons.append(
            "Relative convergence cannot be evaluated because "
            "the reference observable norm is zero or the ratio "
            "is not finite."
        )

        if not absolute_ok:
            reasons.append(
                "The absolute convergence error exceeds its tolerance."
            )

    else:
        status = ConvergenceStatus.NOT_CONVERGED

        if not absolute_ok:
            reasons.append(
                "The absolute convergence error exceeds its tolerance."
            )

        if not relative_ok:
            reasons.append(
                "The relative convergence error exceeds its tolerance."
            )

    if observed_order is None:
        reasons.append(
            "The observed convergence order could not be estimated."
        )

    return ConvergenceResult(
        status=status,
        absolute_error=float(absolute_error),
        relative_error=(
            None if relative_error is None
            else float(relative_error)
        ),
        observed_order=observed_order,
        resolution_count=len(arrays),
        reasons=tuple(reasons),
    )


def self_test() -> None:
    """Run basic convergence diagnostic tests."""

    tolerance = ConvergenceTolerance(
        absolute=1e-3,
        relative=1e-3,
    )

    # Constant observable: exact convergence.
    exact = evaluate_convergence(
        resolutions=[1.0, 2.0, 4.0],
        observables=[
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
        ],
        tolerance=tolerance,
    )

    assert exact.status is ConvergenceStatus.CONVERGED
    assert exact.absolute_error == 0.0

    # Successive differences decrease.
    converging = evaluate_convergence(
        resolutions=[1.0, 2.0, 4.0],
        observables=[
            np.array([1.1]),
            np.array([1.01]),
            np.array([1.001]),
        ],
        tolerance=ConvergenceTolerance(
            absolute=1e-2,
            relative=1e-2,
        ),
    )

    assert converging.absolute_error is not None
    assert converging.absolute_error < 0.02

    # Constant non-zero reference with excessive final difference.
    not_converged = evaluate_convergence(
        resolutions=[1.0, 2.0],
        observables=[
            np.array([1.0]),
            np.array([2.0]),
        ],
        tolerance=tolerance,
    )

    assert not_converged.status is ConvergenceStatus.NOT_CONVERGED

    # Zero reference with non-zero difference:
    # relative error is undefined.
    zero_reference = evaluate_convergence(
        resolutions=[1.0, 2.0],
        observables=[
            np.array([1.0]),
            np.array([0.0]),
        ],
        tolerance=tolerance,
    )

    assert zero_reference.status is ConvergenceStatus.INDETERMINATE
    assert zero_reference.relative_error is None

    # Shape mismatch.
    try:
        evaluate_convergence(
            resolutions=[1.0, 2.0],
            observables=[
                np.array([1.0]),
                np.array([[1.0]]),
            ],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Shape mismatch should raise ValueError.")

    # Non-finite observable.
    try:
        evaluate_convergence(
            resolutions=[1.0, 2.0],
            observables=[
                np.array([1.0]),
                np.array([np.nan]),
            ],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("NaN observable should raise ValueError.")

    # Invalid tolerance.
    try:
        ConvergenceTolerance(absolute=-1.0).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Negative tolerance should raise ValueError.")


if __name__ == "__main__":
    self_test()
