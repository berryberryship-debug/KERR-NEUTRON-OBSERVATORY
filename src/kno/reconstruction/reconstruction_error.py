
"""
Reconstruction error metrics for KERR_NEUTRON_OBSERVATORY.

This module quantifies discrepancies between reference data and
reconstructed data.

It provides:

- residual vectors;
- mean absolute error;
- root mean square error;
- relative error;
- normalized reconstruction error;
- maximum absolute error;
- optional weighted least-squares error.

The metrics are numerical comparisons. They do not independently
measure physical uncertainty, model validity, or causal consistency.

Conventions
-----------
- Reference and reconstructed arrays must have identical shapes.
- Relative errors are undefined where reference values are zero.
- Weighted errors use non-negative weights.
- All input arrays must contain finite values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ReconstructionErrorException(ValueError):
    """Raised when reconstruction-error inputs are invalid."""


@dataclass(frozen=True, slots=True)
class ReconstructionErrorResult:
    """Collection of reconstruction-error measurements."""

    residuals: np.ndarray
    mean_absolute_error: float
    root_mean_square_error: float
    maximum_absolute_error: float
    relative_error: float | None
    normalized_error: float | None
    weighted_root_mean_square_error: float | None


def _as_finite_array(
    values: np.ndarray,
    name: str,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.size == 0:
        raise ReconstructionErrorException(
            f"{name} cannot be empty."
        )

    if not np.all(np.isfinite(array)):
        raise ReconstructionErrorException(
            f"{name} must contain only finite values."
        )

    return array


def residual_vector(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> np.ndarray:
    """Return reconstructed minus reference values."""

    expected = _as_finite_array(
        reference,
        "Reference data",
    )

    actual = _as_finite_array(
        reconstructed,
        "Reconstructed data",
    )

    if expected.shape != actual.shape:
        raise ReconstructionErrorException(
            "Reference and reconstructed arrays must have identical shapes."
        )

    return np.array(actual - expected, copy=True)


def mean_absolute_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """Calculate the mean absolute reconstruction error."""

    residuals = residual_vector(
        reference,
        reconstructed,
    )

    return float(np.mean(np.abs(residuals)))


def root_mean_square_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """Calculate the root mean square reconstruction error."""

    residuals = residual_vector(
        reference,
        reconstructed,
    )

    return float(
        np.sqrt(np.mean(residuals**2))
    )


def maximum_absolute_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """Return the largest absolute reconstruction residual."""

    residuals = residual_vector(
        reference,
        reconstructed,
    )

    return float(np.max(np.abs(residuals)))


def relative_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """
    Calculate relative L2 error.

    ||reconstructed - reference||_2 / ||reference||_2

    This quantity is undefined when the reference norm is zero.
    """

    expected = _as_finite_array(
        reference,
        "Reference data",
    )

    residuals = residual_vector(
        expected,
        reconstructed,
    )

    denominator = float(np.linalg.norm(expected))

    if denominator == 0.0:
        raise ReconstructionErrorException(
            "Relative error is undefined for a zero reference norm."
        )

    return float(
        np.linalg.norm(residuals) / denominator
    )


def normalized_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """
    Calculate RMSE normalized by the reference RMS.

    This quantity is undefined when the reference RMS is zero.
    """

    expected = _as_finite_array(
        reference,
        "Reference data",
    )

    actual = _as_finite_array(
        reconstructed,
        "Reconstructed data",
    )

    if expected.shape != actual.shape:
        raise ReconstructionErrorException(
            "Reference and reconstructed arrays must have identical shapes."
        )

    reference_rms = float(
        np.sqrt(np.mean(expected**2))
    )

    if reference_rms == 0.0:
        raise ReconstructionErrorException(
            "Normalized error is undefined for zero reference RMS."
        )

    rmse = float(
        np.sqrt(np.mean((actual - expected)**2))
    )

    return float(rmse / reference_rms)


def weighted_root_mean_square_error(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    weights: np.ndarray,
) -> float:
    """
    Calculate weighted RMSE.

    WRMSE = sqrt(sum(w_i * residual_i²) / sum(w_i))

    Weights must be non-negative and have a positive total.
    """

    expected = _as_finite_array(
        reference,
        "Reference data",
    )

    actual = _as_finite_array(
        reconstructed,
        "Reconstructed data",
    )

    weight_array = _as_finite_array(
        weights,
        "Weights",
    )

    if expected.shape != actual.shape:
        raise ReconstructionErrorException(
            "Reference and reconstructed arrays must have identical shapes."
        )

    if weight_array.shape != expected.shape:
        raise ReconstructionErrorException(
            "Weights must have the same shape as the data arrays."
        )

    if np.any(weight_array < 0.0):
        raise ReconstructionErrorException(
            "Weights cannot be negative."
        )

    total_weight = float(np.sum(weight_array))

    if total_weight <= 0.0:
        raise ReconstructionErrorException(
            "Weights must have a strictly positive sum."
        )

    residuals = actual - expected

    return float(
        np.sqrt(
            np.sum(weight_array * residuals**2)
            / total_weight
        )
    )


def evaluate_reconstruction(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> ReconstructionErrorResult:
    """
    Compute a complete reconstruction-error summary.

    Relative and normalized errors are returned as None when the
    reference norm is zero.
    """

    expected = _as_finite_array(
        reference,
        "Reference data",
    )

    actual = _as_finite_array(
        reconstructed,
        "Reconstructed data",
    )

    if expected.shape != actual.shape:
        raise ReconstructionErrorException(
            "Reference and reconstructed arrays must have identical shapes."
        )

    residuals = actual - expected

    mae = float(
        np.mean(np.abs(residuals))
    )

    rmse = float(
        np.sqrt(np.mean(residuals**2))
    )

    max_error = float(
        np.max(np.abs(residuals))
    )

    reference_norm = float(
        np.linalg.norm(expected)
    )

    reference_rms = float(
        np.sqrt(np.mean(expected**2))
    )

    if reference_norm == 0.0:
        relative = None
        normalized = None
    else:
        relative = float(
            np.linalg.norm(residuals) / reference_norm
        )

        normalized = float(
            rmse / reference_rms
        )

    if weights is None:
        weighted = None
    else:
        weighted = weighted_root_mean_square_error(
            expected,
            actual,
            weights,
        )

    return ReconstructionErrorResult(
        residuals=np.array(residuals, copy=True),
        mean_absolute_error=mae,
        root_mean_square_error=rmse,
        maximum_absolute_error=max_error,
        relative_error=relative,
        normalized_error=normalized,
        weighted_root_mean_square_error=weighted,
    )


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

    reference = np.array(
        [1.0, 2.0, 3.0, 4.0]
    )

    reconstructed = np.array(
        [1.1, 1.9, 3.2, 3.8]
    )

    residuals = residual_vector(
        reference,
        reconstructed,
    )

    assert np.allclose(
        residuals,
        [0.1, -0.1, 0.2, -0.2],
    )

    mae = mean_absolute_error(
        reference,
        reconstructed,
    )

    assert np.isclose(mae, 0.15)

    rmse = root_mean_square_error(
        reference,
        reconstructed,
    )

    assert np.isclose(rmse, np.sqrt(0.025))

    max_error = maximum_absolute_error(
        reference,
        reconstructed,
    )

    assert np.isclose(max_error, 0.2)

    rel = relative_error(
        reference,
        reconstructed,
    )

    assert np.isclose(
        rel,
        np.linalg.norm(residuals) / np.linalg.norm(reference),
    )

    norm = normalized_error(
        reference,
        reconstructed,
    )

    assert np.isclose(
        norm,
        rmse / np.sqrt(np.mean(reference**2)),
    )

    weights = np.array(
        [1.0, 1.0, 2.0, 2.0]
    )

    weighted = weighted_root_mean_square_error(
        reference,
        reconstructed,
        weights,
    )

    expected_weighted = np.sqrt(
        np.sum(weights * residuals**2)
        / np.sum(weights)
    )

    assert np.isclose(
        weighted,
        expected_weighted,
    )

    summary = evaluate_reconstruction(
        reference,
        reconstructed,
        weights=weights,
    )

    assert np.isclose(
        summary.root_mean_square_error,
        rmse,
    )

    assert np.isclose(
        summary.weighted_root_mean_square_error,
        weighted,
    )

    # Exact reconstruction must have zero error.
    exact = evaluate_reconstruction(
        reference,
        reference,
    )

    assert exact.mean_absolute_error == 0.0
    assert exact.root_mean_square_error == 0.0
    assert exact.maximum_absolute_error == 0.0

    # Zero reference: relative errors are undefined.
    zero_reference = evaluate_reconstruction(
        np.zeros(3),
        np.array([0.1, 0.2, 0.3]),
    )

    assert zero_reference.relative_error is None
    assert zero_reference.normalized_error is None

    invalid_calls = (
        lambda: residual_vector(
            np.array([1.0, 2.0]),
            np.array([1.0]),
        ),
        lambda: relative_error(
            np.zeros(3),
            np.ones(3),
        ),
        lambda: normalized_error(
            np.zeros(3),
            np.ones(3),
        ),
        lambda: weighted_root_mean_square_error(
            reference,
            reconstructed,
            np.array([1.0, -1.0, 1.0, 1.0]),
        ),
        lambda: weighted_root_mean_square_error(
            reference,
            reconstructed,
            np.zeros(4),
        ),
        lambda: evaluate_reconstruction(
            reference,
            reconstructed,
            weights=np.ones(3),
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except ReconstructionErrorException:
            pass
        else:
            raise AssertionError(
                "Invalid reconstruction-error input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("reconstruction_error.py: self-tests passed.")
