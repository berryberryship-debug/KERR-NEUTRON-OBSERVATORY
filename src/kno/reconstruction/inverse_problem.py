
"""
Inverse problem utilities for KERR_NEUTRON_OBSERVATORY.

This module provides a general numerical framework for estimating
model parameters from observations.

The forward model maps parameters to predicted observations:

    y_pred = F(theta)

The inverse problem seeks parameters minimizing:

    ||F(theta) - y_observed||^2

Optionally, a quadratic regularization term is included:

    objective = residual_cost + lambda * regularization_cost

This module does not define a specific Kerr, gravitational-wave,
quantum-channel, or binary-system forward model.

Scope
-----
- Generic least-squares parameter estimation.
- Optional parameter bounds.
- Optional quadratic regularization.
- Numerical Jacobian.
- Basic convergence and residual diagnostics.

Limitations
-----------
- Local optimization may converge to a local minimum.
- No guarantee of uniqueness or identifiability.
- No automatic Bayesian uncertainty estimation.
- No guarantee that the forward model is physically valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


class InverseProblemError(ValueError):
    """Raised when inverse-problem inputs are invalid."""


ForwardModel = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class InverseProblemResult:
    """Numerical result of an inverse-problem optimization."""

    parameters: np.ndarray
    predicted_observations: np.ndarray
    residuals: np.ndarray
    residual_norm: float
    objective_value: float
    iterations: int
    converged: bool
    message: str


def _as_finite_vector(
    values: np.ndarray,
    name: str,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.ndim != 1 or array.size == 0:
        raise InverseProblemError(
            f"{name} must be a non-empty one-dimensional array."
        )

    if not np.all(np.isfinite(array)):
        raise InverseProblemError(
            f"{name} must contain only finite values."
        )

    return np.array(array, copy=True)


def _evaluate_forward_model(
    forward_model: ForwardModel,
    parameters: np.ndarray,
    expected_size: int,
) -> np.ndarray:
    if not callable(forward_model):
        raise InverseProblemError(
            "Forward model must be callable."
        )

    try:
        prediction = np.asarray(
            forward_model(np.array(parameters, copy=True)),
            dtype=float,
        )
    except Exception as exc:
        raise InverseProblemError(
            f"Forward model evaluation failed: {exc}"
        ) from exc

    if prediction.shape != (expected_size,):
        raise InverseProblemError(
            "Forward model output must be a one-dimensional vector "
            "matching the observation size."
        )

    if not np.all(np.isfinite(prediction)):
        raise InverseProblemError(
            "Forward model returned non-finite values."
        )

    return prediction


def numerical_jacobian(
    forward_model: ForwardModel,
    parameters: np.ndarray,
    *,
    relative_step: float = 1e-6,
) -> np.ndarray:
    """
    Estimate the forward-model Jacobian using central differences.

    Returns an array with shape (observations, parameters).
    """

    theta = _as_finite_vector(
        parameters,
        "Parameters",
    )

    step_scale = float(relative_step)

    if not np.isfinite(step_scale) or step_scale <= 0.0:
        raise InverseProblemError(
            "Relative finite-difference step must be positive."
        )

    baseline = np.asarray(
        forward_model(np.array(theta, copy=True)),
        dtype=float,
    )

    if baseline.ndim != 1 or baseline.size == 0:
        raise InverseProblemError(
            "Forward model must return a non-empty vector."
        )

    if not np.all(np.isfinite(baseline)):
        raise InverseProblemError(
            "Forward model returned non-finite values."
        )

    jacobian = np.empty(
        (baseline.size, theta.size),
        dtype=float,
    )

    for index in range(theta.size):
        step = step_scale * max(
            1.0,
            abs(theta[index]),
        )

        theta_plus = theta.copy()
        theta_minus = theta.copy()

        theta_plus[index] += step
        theta_minus[index] -= step

        prediction_plus = _evaluate_forward_model(
            forward_model,
            theta_plus,
            baseline.size,
        )

        prediction_minus = _evaluate_forward_model(
            forward_model,
            theta_minus,
            baseline.size,
        )

        jacobian[:, index] = (
            prediction_plus - prediction_minus
        ) / (2.0 * step)

    return jacobian


def solve_inverse_problem(
    forward_model: ForwardModel,
    observations: np.ndarray,
    initial_parameters: np.ndarray,
    *,
    parameter_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    regularization_strength: float = 0.0,
    regularization_reference: np.ndarray | None = None,
    max_iterations: int = 500,
    tolerance: float = 1e-9,
    finite_difference_step: float = 1e-6,
) -> InverseProblemResult:
    """
    Estimate model parameters by regularized nonlinear least squares.

    The optimization uses a damped Gauss-Newton / Levenberg-Marquardt
    iteration with numerical central-difference derivatives.

    Parameters
    ----------
    forward_model:
        Callable mapping parameter vector to predicted observations.

    observations:
        Measured observation vector.

    initial_parameters:
        Initial parameter estimate.

    parameter_bounds:
        Optional pair (lower_bounds, upper_bounds).

    regularization_strength:
        Non-negative quadratic regularization coefficient.

    regularization_reference:
        Reference parameter vector. Defaults to the initial parameters.

    max_iterations:
        Maximum number of optimization iterations.

    tolerance:
        Convergence tolerance for relative parameter changes and
        objective improvement.

    finite_difference_step:
        Relative step for numerical Jacobian estimation.
    """

    y = _as_finite_vector(
        observations,
        "Observations",
    )

    theta = _as_finite_vector(
        initial_parameters,
        "Initial parameters",
    )

    if not callable(forward_model):
        raise InverseProblemError(
            "Forward model must be callable."
        )

    strength = float(regularization_strength)

    if not np.isfinite(strength) or strength < 0.0:
        raise InverseProblemError(
            "Regularization strength must be finite and non-negative."
        )

    tol = float(tolerance)

    if not np.isfinite(tol) or tol <= 0.0:
        raise InverseProblemError(
            "Tolerance must be finite and positive."
        )

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise InverseProblemError(
            "Maximum iterations must be a positive integer."
        )

    if regularization_reference is None:
        reference = theta.copy()
    else:
        reference = _as_finite_vector(
            regularization_reference,
            "Regularization reference",
        )

        if reference.shape != theta.shape:
            raise InverseProblemError(
                "Regularization reference must match parameter shape."
            )

    if parameter_bounds is None:
        lower = np.full(theta.size, -np.inf)
        upper = np.full(theta.size, np.inf)
    else:
        if len(parameter_bounds) != 2:
            raise InverseProblemError(
                "Parameter bounds must contain lower and upper arrays."
            )

        lower = np.asarray(
            parameter_bounds[0],
            dtype=float,
        )

        upper = np.asarray(
            parameter_bounds[1],
            dtype=float,
        )

        if lower.shape != theta.shape or upper.shape != theta.shape:
            raise InverseProblemError(
                "Bounds must match the parameter vector shape."
            )

        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise InverseProblemError(
                "Parameter bounds cannot contain NaN."
            )

        if np.any(lower >= upper):
            raise InverseProblemError(
                "Every lower bound must be smaller than its upper bound."
            )

    if np.any(theta < lower) or np.any(theta > upper):
        raise InverseProblemError(
            "Initial parameters must lie inside their bounds."
        )

    def objective(
        parameters: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        prediction = _evaluate_forward_model(
            forward_model,
            parameters,
            y.size,
        )

        residual = prediction - y

        residual_cost = float(
            np.dot(residual, residual)
        )

        displacement = parameters - reference

        regularization_cost = strength * float(
            np.dot(displacement, displacement)
        )

        return (
            residual_cost + regularization_cost,
            prediction,
            residual,
        )

    current_cost, prediction, residual = objective(theta)

    damping = 1e-3
    converged = False
    message = "Maximum iterations reached."
    iterations = 0

    for iteration in range(1, int(max_iterations) + 1):
        iterations = iteration

        jacobian = numerical_jacobian(
            forward_model,
            theta,
            relative_step=finite_difference_step,
        )

        normal_matrix = jacobian.T @ jacobian

        gradient = jacobian.T @ residual

        if strength > 0.0:
            normal_matrix += strength * np.eye(theta.size)
            gradient += strength * (theta - reference)

        diagonal_scale = np.maximum(
            np.diag(normal_matrix),
            1.0,
        )

        damped_matrix = (
            normal_matrix
            + damping * np.diag(diagonal_scale)
        )

        try:
            step = np.linalg.solve(
                damped_matrix,
                -gradient,
            )
        except np.linalg.LinAlgError:
            damping *= 10.0

            if damping > 1e16:
                message = "Damped normal equations remain singular."
                break

            continue

        candidate = np.clip(
            theta + step,
            lower,
            upper,
        )

        candidate_cost, candidate_prediction, candidate_residual = (
            objective(candidate)
        )

        if candidate_cost < current_cost:
            previous_cost = current_cost

            theta = candidate
            current_cost = candidate_cost
            prediction = candidate_prediction
            residual = candidate_residual

            damping = max(
                damping / 3.0,
                1e-12,
            )

            relative_step = (
                np.linalg.norm(step)
                / max(1.0, np.linalg.norm(theta))
            )

            relative_improvement = (
                previous_cost - current_cost
            ) / max(1.0, abs(previous_cost))

            if (
                relative_step <= tol
                or relative_improvement <= tol
            ):
                converged = True
                message = "Convergence tolerance reached."
                break

        else:
            damping *= 10.0

            if damping > 1e16:
                message = (
                    "No improving step found at the current precision."
                )
                break

    return InverseProblemResult(
        parameters=np.array(theta, copy=True),
        predicted_observations=np.array(prediction, copy=True),
        residuals=np.array(residual, copy=True),
        residual_norm=float(np.linalg.norm(residual)),
        objective_value=float(current_cost),
        iterations=iterations,
        converged=converged,
        message=message,
    )


def _run_self_tests() -> None:
    """Run basic analytical and numerical checks."""

    def linear_model(parameters: np.ndarray) -> np.ndarray:
        a, b = parameters

        x = np.array([0.0, 1.0, 2.0, 3.0])

        return a * x + b

    true_parameters = np.array([2.0, 1.0])

    observations = linear_model(true_parameters)

    jacobian = numerical_jacobian(
        linear_model,
        np.array([1.5, 0.5]),
    )

    assert jacobian.shape == (4, 2)
    assert np.allclose(
        jacobian,
        np.array(
            [
                [0.0, 1.0],
                [1.0, 1.0],
                [2.0, 1.0],
                [3.0, 1.0],
            ]
        ),
        atol=1e-6,
    )

    result = solve_inverse_problem(
        forward_model=linear_model,
        observations=observations,
        initial_parameters=np.array([0.5, 0.0]),
        max_iterations=500,
    )

    assert result.converged
    assert np.allclose(
        result.parameters,
        true_parameters,
        atol=1e-5,
    )

    assert result.residual_norm < 1e-5

    # Bounds must be respected.
    bounded_result = solve_inverse_problem(
        forward_model=linear_model,
        observations=observations,
        initial_parameters=np.array([1.0, 0.0]),
        parameter_bounds=(
            np.array([0.0, 0.0]),
            np.array([1.0, 2.0]),
        ),
        max_iterations=500,
    )

    assert np.all(
        bounded_result.parameters >= np.array([0.0, 0.0])
    )

    assert np.all(
        bounded_result.parameters <= np.array([1.0, 2.0])
    )

    # Regularization should remain finite and well-defined.
    regularized_result = solve_inverse_problem(
        forward_model=linear_model,
        observations=observations,
        initial_parameters=np.array([1.0, 0.0]),
        regularization_strength=0.01,
        max_iterations=500,
    )

    assert np.all(np.isfinite(regularized_result.parameters))
    assert np.isfinite(regularized_result.objective_value)

    invalid_calls = (
        lambda: numerical_jacobian(
            linear_model,
            np.array([1.0, 2.0]),
            relative_step=0.0,
        ),
        lambda: solve_inverse_problem(
            linear_model,
            observations,
            np.array([0.0, 0.0]),
            regularization_strength=-1.0,
        ),
        lambda: solve_inverse_problem(
            linear_model,
            observations,
            np.array([0.0, 0.0]),
            max_iterations=0,
        ),
        lambda: solve_inverse_problem(
            linear_model,
            observations,
            np.array([0.0, 0.0]),
            parameter_bounds=(
                np.array([2.0, 0.0]),
                np.array([1.0, 3.0]),
            ),
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except InverseProblemError:
            pass
        else:
            raise AssertionError(
                "Invalid inverse-problem input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("inverse_problem.py: self-tests passed.")
