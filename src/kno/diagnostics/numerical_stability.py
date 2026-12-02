
```python
"""
Numerical stability diagnostics for KERR_NEUTRON_OBSERVATORY.

This module provides numerical diagnostics for simulation trajectories
and numerical algorithms.

It evaluates:
- Non-finite values.
- Numerical range and amplitude.
- Step-to-step variation.
- Perturbation amplification.
- Sensitivity to initial conditions.
- Divergence between two numerical trajectories.

Important
---------
Numerical instability and physical instability are not equivalent.

A growing perturbation may represent:
- A numerical integration problem.
- A physically unstable trajectory.
- Sensitivity to initial conditions.
- A combination of these effects.

This module measures numerical behavior. Physical interpretation requires
the equations of motion, integration method and boundary conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Status definitions
# ---------------------------------------------------------------------------

class StabilityStatus(str, Enum):
    """Numerical stability classification."""

    STABLE_WITHIN_TOLERANCE = "stable_within_tolerance"
    UNSTABLE = "unstable"
    INDETERMINATE = "indeterminate"

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StabilityTolerance:
    """Numerical thresholds used by stability diagnostics."""

    maximum_absolute_value: float = 1e100
    maximum_step_variation: float = 1e50
    maximum_amplification: float = 1e6

    def validate(self) -> None:
        """Validate numerical thresholds."""
        values = {
            "maximum_absolute_value": self.maximum_absolute_value,
            "maximum_step_variation": self.maximum_step_variation,
            "maximum_amplification": self.maximum_amplification,
        }

        for name, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

            if value <= 0.0:
                raise ValueError(f"{name} must be positive.")

@dataclass(frozen=True)
class StabilityResult:
    """Numerical stability assessment for one trajectory."""

    status: StabilityStatus

    sample_count: int
    dimension: int

    minimum_value: float
    maximum_value: float
    maximum_absolute_value: float

    maximum_step_variation: float
    rms_step_variation: float

    finite: bool
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.status == StabilityStatus.STABLE_WITHIN_TOLERANCE

@dataclass(frozen=True)
class PerturbationResult:
    """Sensitivity analysis between reference and perturbed trajectories."""

    initial_separation: float
    final_separation: float
    maximum_separation: float

    amplification_factor: Optional[float]
    logarithmic_amplification: Optional[float]

    sample_count: int
    status: StabilityStatus

    explanation: str

@dataclass(frozen=True)
class StabilityReport:
    """Collection of numerical stability assessments."""

    trajectory: StabilityResult
    perturbation: Optional[PerturbationResult] = None

    @property
    def passed(self) -> bool:
        if not self.trajectory.passed:
            return False

        if self.perturbation is None:
            return True

        return (
            self.perturbation.status
            == StabilityStatus.STABLE_WITHIN_TOLERANCE
        )

# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _as_numeric_array(
    values: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Convert input to a non-empty numerical array."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Input must be convertible to a numerical array."
        ) from exc

    if array.ndim == 0:
        raise ValueError("Input must contain at least one dimension.")

    if array.size == 0:
        raise ValueError("Input array must not be empty.")

    return array

def _validate_trajectory(
    trajectory: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Validate a trajectory with samples along its first axis."""
    array = _as_numeric_array(trajectory)

    if array.ndim < 1:
        raise ValueError("Trajectory must have at least one dimension.")

    if array.shape[0] < 2:
        raise ValueError("At least two trajectory samples are required.")

    if array.ndim > 2:
        raise ValueError(
            "Trajectory must be one-dimensional or two-dimensional."
        )

    return array

def _validate_time_array(
    times: Optional[Sequence[float] | np.ndarray],
    sample_count: int,
) -> Optional[np.ndarray]:
    """Validate optional strictly increasing time samples."""
    if times is None:
        return None

    time_array = _as_numeric_array(times)

    if time_array.ndim != 1:
        raise ValueError("Times must be one-dimensional.")

    if time_array.size != sample_count:
        raise ValueError(
            "Times and trajectory must have the same sample count."
        )

    if not np.all(np.isfinite(time_array)):
        raise ValueError("Times must all be finite.")

    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError("Times must be strictly increasing.")

    return time_array

# ---------------------------------------------------------------------------
# Trajectory stability
# ---------------------------------------------------------------------------

def evaluate_trajectory_stability(
    trajectory: Sequence[float] | np.ndarray,
    tolerance: Optional[StabilityTolerance] = None,
    times: Optional[Sequence[float] | np.ndarray] = None,
) -> StabilityResult:
    """
    Evaluate numerical stability of a trajectory.

    The first array dimension represents time or sample index.

    For a two-dimensional array, the second dimension represents state
    components.

    Non-finite values result in an indeterminate assessment because
    meaningful finite diagnostics cannot be computed reliably.
    """
    array = _validate_trajectory(trajectory)

    selected_tolerance = (
        tolerance
        if tolerance is not None
        else StabilityTolerance()
    )

    if not isinstance(selected_tolerance, StabilityTolerance):
        raise TypeError(
            "tolerance must be a StabilityTolerance instance."
        )

    selected_tolerance.validate()

    _validate_time_array(times, array.shape[0])

    sample_count = int(array.shape[0])

    dimension = (
        1
        if array.ndim == 1
        else int(array.shape[1])
    )

    if not np.all(np.isfinite(array)):
        return StabilityResult(
            status=StabilityStatus.INDETERMINATE,
            sample_count=sample_count,
            dimension=dimension,
            minimum_value=float("nan"),
            maximum_value=float("nan"),
            maximum_absolute_value=float("inf"),
            maximum_step_variation=float("inf"),
            rms_step_variation=float("inf"),
            finite=False,
            reasons=(
                "La trajectoire contient des valeurs NaN ou infinies.",
            ),
        )

    minimum_value = float(np.min(array))
    maximum_value = float(np.max(array))
    maximum_absolute_value = float(np.max(np.abs(array)))

    differences = np.diff(array, axis=0)

    absolute_differences = np.abs(differences)

    maximum_step_variation = float(
        np.max(absolute_differences)
    )

    rms_step_variation = float(
        np.sqrt(np.mean(differences**2))
    )

    reasons: list[str] = []

    if (
        maximum_absolute_value
        > selected_tolerance.maximum_absolute_value
    ):
        reasons.append(
            "L'amplitude dépasse le seuil numérique déclaré."
        )

    if (
        maximum_step_variation
        > selected_tolerance.maximum_step_variation
    ):
        reasons.append(
            "La variation entre deux échantillons dépasse le seuil déclaré."
        )

    status = (
        StabilityStatus.UNSTABLE
        if reasons
        else StabilityStatus.STABLE_WITHIN_TOLERANCE
    )

    return StabilityResult(
        status=status,
        sample_count=sample_count,
        dimension=dimension,
        minimum_value=minimum_value,
        maximum_value=maximum_value,
        maximum_absolute_value=maximum_absolute_value,
        maximum_step_variation=maximum_step_variation,
        rms_step_variation=rms_step_variation,
        finite=True,
        reasons=tuple(reasons),
    )

# ---------------------------------------------------------------------------
# Perturbation sensitivity
# ---------------------------------------------------------------------------

def evaluate_perturbation_sensitivity(
    reference: Sequence[float] | np.ndarray,
    perturbed: Sequence[float] | np.ndarray,
    maximum_amplification: float = 1e6,
    zero_initial_policy: str = "indeterminate",
) -> PerturbationResult:
    """
    Compare two trajectories with identical shapes.

    The Euclidean distance between the state vectors is measured at each
    sample.

    Amplification factor:

        A = max_t ||x_perturbed(t) - x_reference(t)|| /
            ||x_perturbed(0) - x_reference(0)||

    If the initial separation is zero, the amplification ratio is undefined.
    """
    reference_array = _validate_trajectory(reference)
    perturbed_array = _validate_trajectory(perturbed)

    if reference_array.shape != perturbed_array.shape:
        raise ValueError(
            "Reference and perturbed trajectories must have identical shapes."
        )

    if not np.all(np.isfinite(reference_array)):
        raise ValueError("Reference trajectory must be finite.")

    if not np.all(np.isfinite(perturbed_array)):
        raise ValueError("Perturbed trajectory must be finite.")

    if not np.isfinite(maximum_amplification):
        raise ValueError("maximum_amplification must be finite.")

    if maximum_amplification <= 0.0:
        raise ValueError("maximum_amplification must be positive.")

    if zero_initial_policy not in ("indeterminate", "raise"):
        raise ValueError(
            "zero_initial_policy must be 'indeterminate' or 'raise'."
        )

    difference = perturbed_array - reference_array

    if difference.ndim == 1:
        separation = np.abs(difference)
    else:
        separation = np.linalg.norm(
            difference,
            axis=1,
        )

    initial_separation = float(separation[0])
    final_separation = float(separation[-1])
    maximum_separation = float(np.max(separation))

    if initial_separation == 0.0:
        if zero_initial_policy == "raise":
            raise ValueError(
                "Initial separation is zero; amplification is undefined."
            )

        return PerturbationResult(
            initial_separation=0.0,
            final_separation=final_separation,
            maximum_separation=maximum_separation,
            amplification_factor=None,
            logarithmic_amplification=None,
            sample_count=int(separation.size),
            status=StabilityStatus.INDETERMINATE,
            explanation=(
                "La séparation initiale est nulle. "
                "Le facteur d'amplification relatif est indéfini."
            ),
        )

    amplification = maximum_separation / initial_separation

    logarithmic_amplification = float(
        np.log(amplification)
    ) if amplification > 0.0 else float("-inf")

    if amplification > maximum_amplification:
        status = StabilityStatus.UNSTABLE
        explanation = (
            "L'amplification de la perturbation dépasse le seuil déclaré."
        )
    else:
        status = StabilityStatus.STABLE_WITHIN_TOLERANCE
        explanation = (
            "L'amplification de la perturbation reste sous le seuil déclaré."
        )

    return PerturbationResult(
        initial_separation=initial_separation,
        final_separation=final_separation,
        maximum_separation=maximum_separation,
        amplification_factor=float(amplification),
        logarithmic_amplification=logarithmic_amplification,
        sample_count=int(separation.size),
        status=status,
        explanation=explanation,
    )

# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------

def evaluate_stability_report(
    trajectory: Sequence[float] | np.ndarray,
    perturbed_trajectory: Optional[
        Sequence[float] | np.ndarray
    ] = None,
    tolerance: Optional[StabilityTolerance] = None,
    times: Optional[Sequence[float] | np.ndarray] = None,
) -> StabilityReport:
    """
    Evaluate trajectory stability and optional perturbation sensitivity.
    """
    trajectory_result = evaluate_trajectory_stability(
        trajectory=trajectory,
        tolerance=tolerance,
        times=times,
    )

    perturbation_result = None

    if perturbed_trajectory is not None:
        perturbation_result = evaluate_perturbation_sensitivity(
            reference=trajectory,
            perturbed=perturbed_trajectory,
            maximum_amplification=(
                tolerance.maximum_amplification
                if tolerance is not None
                else StabilityTolerance().maximum_amplification
            ),
        )

    return StabilityReport(
        trajectory=trajectory_result,
        perturbation=perturbation_result,
    )

# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def _test_constant_trajectory() -> None:
    trajectory = np.array([1.0, 1.0, 1.0, 1.0])

    result = evaluate_trajectory_stability(trajectory)

    assert result.status == StabilityStatus.STABLE_WITHIN_TOLERANCE
    assert result.finite

    _assert_close(result.maximum_step_variation, 0.0)

def _test_multidimensional_trajectory() -> None:
    trajectory = np.array([
        [1.0, 2.0],
        [1.1, 2.1],
        [1.2, 2.2],
    ])

    result = evaluate_trajectory_stability(trajectory)

    assert result.dimension == 2
    assert result.sample_count == 3
    assert result.finite

def _test_amplitude_threshold() -> None:
    trajectory = np.array([1.0, 2.0, 10.0])

    tolerance = StabilityTolerance(
        maximum_absolute_value=5.0,
        maximum_step_variation=100.0,
        maximum_amplification=1e6,
    )

    result = evaluate_trajectory_stability(
        trajectory,
        tolerance,
    )

    assert result.status == StabilityStatus.UNSTABLE

def _test_step_variation_threshold() -> None:
    trajectory = np.array([1.0, 2.0, 20.0])

    tolerance = StabilityTolerance(
        maximum_absolute_value=100.0,
        maximum_step_variation=5.0,
        maximum_amplification=1e6,
    )

    result = evaluate_trajectory_stability(
        trajectory,
        tolerance,
    )

    assert result.status == StabilityStatus.UNSTABLE

def _test_non_finite_trajectory() -> None:
    trajectory = np.array([1.0, np.nan, 2.0])

    result = evaluate_trajectory_stability(trajectory)

    assert result.status == StabilityStatus.INDETERMINATE
    assert not result.finite

def _test_perturbation_amplification() -> None:
    reference = np.array([
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
    ])

    perturbed = np.array([
        [0.01, 0.0],
        [1.1, 1.0],
        [2.0, 2.2],
    ])

    result = evaluate_perturbation_sensitivity(
        reference,
        perturbed,
        maximum_amplification=10.0,
    )

    assert result.amplification_factor is not None
    assert result.amplification_factor > 1.0

def _test_zero_initial_separation() -> None:
    reference = np.array([0.0, 1.0, 2.0])
    perturbed = np.array([0.0, 1.1, 2.1])

    result = evaluate_perturbation_sensitivity(
        reference,
        perturbed,
    )

    assert result.status == StabilityStatus.INDETERMINATE
    assert result.amplification_factor is None

def _test_combined_report() -> None:
    reference = np.array([1.0, 1.1, 1.2])
    perturbed = np.array([1.001, 1.101, 1.201])

    report = evaluate_stability_report(
        reference,
        perturbed,
    )

    assert report.trajectory.finite
    assert report.perturbation is not None

def _test_time_validation() -> None:
    try:
        evaluate_trajectory_stability(
            [1.0, 1.1, 1.2],
            times=[0.0, 2.0, 1.0],
        )
    except ValueError:
        return

    raise AssertionError("Non-increasing times were accepted.")

def _test_invalid_inputs() -> None:
    invalid_inputs = [
        [],
        [1.0],
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0, 7.0]],
    ]

    for values in invalid_inputs:
        try:
            evaluate_trajectory_stability(values)
        except ValueError:
            continue

        raise AssertionError(
            f"Invalid trajectory was accepted: {values}"
        )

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

def run_self_tests() -> None:
    """Run local numerical stability tests."""
    _test_constant_trajectory()
    _test_multidimensional_trajectory()
    _test_amplitude_threshold()
    _test_step_variation_threshold()
    _test_non_finite_trajectory()
    _test_perturbation_amplification()
    _test_zero_initial_separation()
    _test_combined_report()
    _test_time_validation()
    _test_invalid_inputs()

if __name__ == "__main__":
    run_self_tests()
    print("numerical_stability.py: self-tests passed.")
```
