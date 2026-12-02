
"""
Causal accessibility utilities for KERR_NEUTRON_OBSERVATORY.

This module evaluates whether a signal emitted at one event can
causally reach another event under a specified spacetime metric.

It distinguishes:

- causal character of a displacement in a local metric evaluation;
- timelike, null, and spacelike tangent vectors;
- causal ordering in flat spacetime;
- a simple coordinate-time accessibility condition.

The module does not solve null geodesics or determine global causal
connectivity in a curved spacetime.

Metric signature
----------------
(-, +, +, +)

Units
-----
Geometric units are assumed when spacetime coordinates are expressed
in geometrized units. The flat-spacetime helper uses consistent
coordinate units for time and distance, with c explicitly specified.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class CausalAccessibilityError(ValueError):
    """Raised when causal accessibility inputs are invalid."""


class CausalCharacter(Enum):
    """Causal character of a tangent or displacement."""

    TIMELIKE = "timelike"
    NULL = "null"
    SPACELIKE = "spacelike"


@dataclass(frozen=True, slots=True)
class CausalClassification:
    """Result of classifying a vector using a spacetime metric."""

    character: CausalCharacter
    norm_squared: float
    tolerance: float


@dataclass(frozen=True, slots=True)
class AccessibilityResult:
    """Result of a flat-spacetime signal accessibility calculation."""

    accessible: bool
    emission_time: float
    reception_time: float
    propagation_time: float
    spatial_distance: float
    light_travel_time: float
    margin: float


def _finite_scalar(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result):
        raise CausalAccessibilityError(
            f"{name} must be finite."
        )

    return result


def _positive_scalar(value: float, name: str) -> float:
    result = _finite_scalar(value, name)

    if result <= 0.0:
        raise CausalAccessibilityError(
            f"{name} must be strictly positive."
        )

    return result


def _nonnegative_scalar(value: float, name: str) -> float:
    result = _finite_scalar(value, name)

    if result < 0.0:
        raise CausalAccessibilityError(
            f"{name} must be non-negative."
        )

    return result


def _as_vector(
    values: np.ndarray,
    name: str,
    *,
    dimension: int = 4,
) -> np.ndarray:
    vector = np.asarray(values, dtype=float)

    if vector.shape != (dimension,):
        raise CausalAccessibilityError(
            f"{name} must have shape ({dimension},)."
        )

    if not np.all(np.isfinite(vector)):
        raise CausalAccessibilityError(
            f"{name} must contain only finite values."
        )

    return vector


def _as_metric(metric: np.ndarray) -> np.ndarray:
    g = np.asarray(metric, dtype=float)

    if g.shape != (4, 4):
        raise CausalAccessibilityError(
            "Metric must have shape (4, 4)."
        )

    if not np.all(np.isfinite(g)):
        raise CausalAccessibilityError(
            "Metric must contain only finite values."
        )

    if not np.allclose(g, g.T, rtol=1e-10, atol=1e-12):
        raise CausalAccessibilityError(
            "Metric must be symmetric."
        )

    eigenvalues = np.linalg.eigvalsh(g)

    if not (
        np.count_nonzero(eigenvalues < 0.0) == 1
        and np.count_nonzero(eigenvalues > 0.0) == 3
    ):
        raise CausalAccessibilityError(
            "Metric must have Lorentzian signature (-, +, +, +)."
        )

    return g


def classify_causal_character(
    vector: np.ndarray,
    metric: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> CausalClassification:
    """
    Classify a four-vector using g_mu_nu v^mu v^nu.

    With signature (-, +, +, +):
      norm_squared < 0 : timelike
      norm_squared = 0 : null
      norm_squared > 0 : spacelike

    The tolerance is applied relative to the scale of the metric
    contraction to reduce sensitivity to numerical round-off.
    """

    v = _as_vector(vector, "Vector")
    g = _as_metric(metric)

    tol = _positive_scalar(tolerance, "Tolerance")

    norm_squared = float(v @ g @ v)

    scale = max(
        1.0,
        float(np.linalg.norm(g, ord=2) * np.dot(v, v)),
    )

    threshold = tol * scale

    if abs(norm_squared) <= threshold:
        character = CausalCharacter.NULL
    elif norm_squared < 0.0:
        character = CausalCharacter.TIMELIKE
    else:
        character = CausalCharacter.SPACELIKE

    return CausalClassification(
        character=character,
        norm_squared=norm_squared,
        tolerance=threshold,
    )


def flat_spacetime_interval(
    delta_time: float,
    spatial_displacement: np.ndarray,
    *,
    speed_of_light: float = 1.0,
) -> float:
    """
    Calculate the Minkowski interval squared.

    ds^2 = -(c * delta_time)^2 + |delta_x|^2

    A negative result is timelike, zero is null, and positive is
    spacelike, subject to numerical tolerance.
    """

    dt = _finite_scalar(delta_time, "Time displacement")
    c = _positive_scalar(speed_of_light, "Speed of light")

    dx = np.asarray(spatial_displacement, dtype=float)

    if dx.ndim != 1 or dx.size != 3:
        raise CausalAccessibilityError(
            "Spatial displacement must be a three-dimensional vector."
        )

    if not np.all(np.isfinite(dx)):
        raise CausalAccessibilityError(
            "Spatial displacement must contain only finite values."
        )

    return float(-(c * dt) ** 2 + np.dot(dx, dx))


def flat_spacetime_accessibility(
    emission_time: float,
    reception_time: float,
    source_position: np.ndarray,
    receiver_position: np.ndarray,
    *,
    speed_of_light: float = 1.0,
    tolerance: float = 1e-10,
) -> AccessibilityResult:
    """
    Test whether a light signal can travel between two events in flat space.

    The receiver event is causally reachable from the source event when:

        reception_time - emission_time >= distance / c

    This assumes stationary source and receiver positions during
    propagation. It does not model moving endpoints.
    """

    t_emit = _finite_scalar(emission_time, "Emission time")
    t_receive = _finite_scalar(reception_time, "Reception time")

    c = _positive_scalar(speed_of_light, "Speed of light")
    tol = _positive_scalar(tolerance, "Tolerance")

    source = np.asarray(source_position, dtype=float)
    receiver = np.asarray(receiver_position, dtype=float)

    if source.shape != (3,) or receiver.shape != (3,):
        raise CausalAccessibilityError(
            "Source and receiver positions must have shape (3,)."
        )

    if not (
        np.all(np.isfinite(source))
        and np.all(np.isfinite(receiver))
    ):
        raise CausalAccessibilityError(
            "Positions must contain only finite values."
        )

    propagation_time = t_receive - t_emit
    distance = float(np.linalg.norm(receiver - source))
    light_time = distance / c

    margin = propagation_time - light_time

    accessible = margin >= -tol * max(
        1.0,
        abs(propagation_time),
        abs(light_time),
    )

    return AccessibilityResult(
        accessible=bool(accessible),
        emission_time=t_emit,
        reception_time=t_receive,
        propagation_time=float(propagation_time),
        spatial_distance=distance,
        light_travel_time=float(light_time),
        margin=float(margin),
    )


def causal_ordering(
    first_time: float,
    second_time: float,
) -> int:
    """
    Compare two coordinate times.

    Returns:
      -1 if the first event has an earlier coordinate time;
       0 if the times are equal;
       1 if the first event has a later coordinate time.

    This is only a coordinate-time comparison. It does not establish
    causal connectivity between spatially separated events.
    """

    first = _finite_scalar(first_time, "First time")
    second = _finite_scalar(second_time, "Second time")

    if first < second:
        return -1

    if first > second:
        return 1

    return 0


def _run_self_tests() -> None:
    """Run analytical consistency checks."""

    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])

    timelike = classify_causal_character(
        np.array([2.0, 1.0, 0.0, 0.0]),
        minkowski,
    )

    assert timelike.character is CausalCharacter.TIMELIKE
    assert np.isclose(timelike.norm_squared, -3.0)

    null = classify_causal_character(
        np.array([1.0, 1.0, 0.0, 0.0]),
        minkowski,
    )

    assert null.character is CausalCharacter.NULL
    assert np.isclose(null.norm_squared, 0.0)

    spacelike = classify_causal_character(
        np.array([1.0, 2.0, 0.0, 0.0]),
        minkowski,
    )

    assert spacelike.character is CausalCharacter.SPACELIKE
    assert np.isclose(spacelike.norm_squared, 3.0)

    # One metre of separation, c = 1 m/s, one second of travel.
    interval = flat_spacetime_interval(
        delta_time=1.0,
        spatial_displacement=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert np.isclose(interval, 0.0)

    reachable = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=2.0,
        source_position=np.array([0.0, 0.0, 0.0]),
        receiver_position=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert reachable.accessible
    assert np.isclose(reachable.margin, 1.0)

    unreachable = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=0.5,
        source_position=np.array([0.0, 0.0, 0.0]),
        receiver_position=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert not unreachable.accessible
    assert np.isclose(unreachable.margin, -0.5)

    assert causal_ordering(1.0, 2.0) == -1
    assert causal_ordering(2.0, 1.0) == 1
    assert causal_ordering(1.0, 1.0) == 0

    invalid_calls = (
        lambda: classify_causal_character(
            np.ones(3),
            minkowski,
        ),
        lambda: classify_causal_character(
            np.ones(4),
            np.eye(4),
        ),
        lambda: flat_spacetime_interval(
            1.0,
            np.array([1.0, 0.0]),
        ),
        lambda: flat_spacetime_accessibility(
            0.0,
            1.0,
            np.zeros(3),
            np.ones(3),
            speed_of_light=0.0,
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except CausalAccessibilityError:
            pass
        else:
            raise AssertionError(
                "Invalid causal-accessibility input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("causal_accessibility.py: self-tests passed.")
