
"""
Signal propagation delay between an emitter and a receiver.

This module provides baseline calculations for signal travel time in
flat spacetime and coordinate travel time along a supplied sampled path.

It distinguishes:
- Euclidean light-travel time;
- coordinate-time integration along a sampled trajectory;
- proper-time conversion for a specified observer.

Conventions
-----------
- SI units for flat-spacetime calculations.
- Geometric units G = c = 1 for metric-based calculations.
- Metric signature (-,+,+,+).
- Coordinate order: (t, x1, x2, x3).

Scope and limitations
---------------------
This module does not solve null geodesics, calculate Shapiro delay,
model gravitational lensing, or propagate signals through Kerr spacetime.
For curved-spacetime applications, the sampled path and metric must be
provided by an appropriate propagation solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


RealArray = npt.NDArray[np.float64]
MetricFunction = object


SPEED_OF_LIGHT = 299_792_458.0


class SignalDelayError(ValueError):
    """Raised when signal path or timing data are invalid."""


@dataclass(frozen=True, slots=True)
class SignalDelayResult:
    """Summary of a signal travel-time calculation."""

    coordinate_delay: float
    proper_delay: float | None
    path_length: float | None
    units: str

    @property
    def has_proper_delay(self) -> bool:
        return self.proper_delay is not None


def _positive_finite(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result) or result <= 0.0:
        raise SignalDelayError(
            f"{name} must be finite and strictly positive."
        )

    return result


def _finite_vector(
    value: npt.ArrayLike,
    *,
    name: str,
    size: int,
) -> RealArray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SignalDelayError(
            f"{name} must be a real numerical vector."
        ) from exc

    if vector.shape != (size,):
        raise SignalDelayError(
            f"{name} must have shape ({size},)."
        )

    if not np.all(np.isfinite(vector)):
        raise SignalDelayError(
            f"{name} contains non-finite values."
        )

    return np.array(vector, dtype=np.float64, copy=True)


def flat_spacetime_delay(
    emitter_position: npt.ArrayLike,
    receiver_position: npt.ArrayLike,
    *,
    signal_speed: float = SPEED_OF_LIGHT,
) -> SignalDelayResult:
    """
    Compute Euclidean propagation delay in flat spacetime.

    Positions are three-dimensional Cartesian coordinates in metres.
    The signal speed is expressed in metres per second.
    """

    emitter = _finite_vector(
        emitter_position,
        name="Emitter position",
        size=3,
    )

    receiver = _finite_vector(
        receiver_position,
        name="Receiver position",
        size=3,
    )

    speed = _positive_finite(signal_speed, "Signal speed")

    distance = float(np.linalg.norm(receiver - emitter))
    delay = distance / speed

    return SignalDelayResult(
        coordinate_delay=delay,
        proper_delay=None,
        path_length=distance,
        units="seconds",
    )


def _validate_metric(
    metric: npt.ArrayLike,
    *,
    tolerance: float,
) -> RealArray:
    try:
        g = np.asarray(metric, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SignalDelayError(
            "Metric must be a real numerical matrix."
        ) from exc

    if g.shape != (4, 4) or not np.all(np.isfinite(g)):
        raise SignalDelayError(
            "Metric must be a finite 4x4 matrix."
        )

    if not np.allclose(g, g.T, atol=tolerance, rtol=0.0):
        raise SignalDelayError(
            "Metric must be symmetric."
        )

    eigenvalues = np.linalg.eigvalsh(g)

    if (
        np.count_nonzero(eigenvalues < -tolerance) != 1
        or np.count_nonzero(eigenvalues > tolerance) != 3
    ):
        raise SignalDelayError(
            "Metric must have Lorentzian signature (-,+,+,+)."
        )

    return np.array(g, dtype=np.float64, copy=True)


def coordinate_delay_from_path(
    coordinates: npt.ArrayLike,
) -> SignalDelayResult:
    """
    Extract coordinate-time delay from a sampled four-dimensional path.

    Coordinates must have shape (n, 4), with at least two samples.
    The first coordinate is interpreted as coordinate time.

    The path must be ordered in increasing coordinate time.
    """

    try:
        path = np.asarray(coordinates, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SignalDelayError(
            "Coordinates must be a real numerical array."
        ) from exc

    if path.ndim != 2 or path.shape[1] != 4 or path.shape[0] < 2:
        raise SignalDelayError(
            "Coordinates must have shape (n, 4), with n >= 2."
        )

    if not np.all(np.isfinite(path)):
        raise SignalDelayError(
            "Coordinate path contains non-finite values."
        )

    time = path[:, 0]
    increments = np.diff(time)

    if np.any(increments <= 0.0):
        raise SignalDelayError(
            "Coordinate time must increase strictly along the path."
        )

    delay = float(time[-1] - time[0])

    spatial_steps = np.diff(path[:, 1:], axis=0)
    path_length = float(
        np.sum(np.linalg.norm(spatial_steps, axis=1))
    )

    return SignalDelayResult(
        coordinate_delay=delay,
        proper_delay=None,
        path_length=path_length,
        units="coordinate units",
    )


def proper_time_along_observer_path(
    coordinates: npt.ArrayLike,
    four_velocities: npt.ArrayLike,
    metric_function,
    *,
    tolerance: float = 1e-10,
) -> float:
    """
    Integrate proper time along a sampled timelike observer trajectory.

    Parameters
    ----------
    coordinates:
        Array of shape (n, 4).
    four_velocities:
        Array of shape (n, 4), containing dx^mu/dlambda.
        The parameter lambda must be the coordinate-time parameter
        for this implementation to integrate dτ/dt.
    metric_function:
        Callable returning the metric g_mu_nu at a coordinate position.

    Returns
    -------
    float
        Proper-time interval in the same geometric units as coordinate time.

    Notes
    -----
    The implementation assumes the supplied tangent vectors are
    parameterized by coordinate time, so dx^0/dt = 1.
    """

    tol = float(tolerance)

    if not np.isfinite(tol) or tol <= 0.0:
        raise SignalDelayError(
            "Tolerance must be finite and strictly positive."
        )

    try:
        path = np.asarray(coordinates, dtype=np.float64)
        velocities = np.asarray(four_velocities, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SignalDelayError(
            "Coordinates and velocities must be numerical arrays."
        ) from exc

    if (
        path.ndim != 2
        or path.shape[1] != 4
        or path.shape[0] < 2
    ):
        raise SignalDelayError(
            "Coordinates must have shape (n, 4), with n >= 2."
        )

    if velocities.shape != path.shape:
        raise SignalDelayError(
            "Four-velocity array must have the same shape as coordinates."
        )

    if not np.all(np.isfinite(path)) or not np.all(np.isfinite(velocities)):
        raise SignalDelayError(
            "Coordinates and velocities must be finite."
        )

    time = path[:, 0]

    if np.any(np.diff(time) <= 0.0):
        raise SignalDelayError(
            "Coordinate time must increase strictly."
        )

    if not np.allclose(
        velocities[:, 0],
        1.0,
        atol=100.0 * tol,
        rtol=0.0,
    ):
        raise SignalDelayError(
            "For dτ/dt integration, the time component of each tangent "
            "must satisfy dx^0/dt = 1."
        )

    rates = np.empty(path.shape[0], dtype=np.float64)

    for index, (position, velocity) in enumerate(zip(path, velocities)):
        metric = _validate_metric(
            metric_function(position),
            tolerance=tol,
        )

        norm = float(velocity @ metric @ velocity)

        if norm >= 0.0:
            raise SignalDelayError(
                f"Trajectory tangent at sample {index} is not timelike."
            )

        rates[index] = np.sqrt(-norm)

    proper_time = float(
        np.trapezoid(rates, x=time)
    )

    return proper_time


def curved_path_delay(
    coordinates: npt.ArrayLike,
    *,
    metric_function=None,
    four_velocities: npt.ArrayLike | None = None,
    tolerance: float = 1e-10,
) -> SignalDelayResult:
    """
    Build a delay result from a sampled path.

    If metric_function and four_velocities are supplied, the proper-time
    interval is computed along the corresponding timelike observer path.

    The coordinate delay is always extracted from the sampled path.
    """

    result = coordinate_delay_from_path(coordinates)

    if (metric_function is None) != (four_velocities is None):
        raise SignalDelayError(
            "metric_function and four_velocities must be supplied together."
        )

    if metric_function is None:
        return result

    proper = proper_time_along_observer_path(
        coordinates,
        four_velocities,
        metric_function,
        tolerance=tolerance,
    )

    return SignalDelayResult(
        coordinate_delay=result.coordinate_delay,
        proper_delay=proper,
        path_length=result.path_length,
        units="geometric units",
    )


def _run_self_tests() -> None:
    """Run analytical consistency checks."""

    # Flat-space propagation over one light-second.
    result = flat_spacetime_delay(
        [0.0, 0.0, 0.0],
        [SPEED_OF_LIGHT, 0.0, 0.0],
    )

    assert np.isclose(
        result.coordinate_delay,
        1.0,
        atol=1e-12,
    )

    assert np.isclose(
        result.path_length,
        SPEED_OF_LIGHT,
        rtol=1e-12,
    )

    # Coordinate delay from a sampled path.
    path = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0],
        ]
    )

    sampled = coordinate_delay_from_path(path)

    assert np.isclose(sampled.coordinate_delay, 2.0)
    assert np.isclose(sampled.path_length, 2.0)

    # Minkowski observer at rest: proper time equals coordinate time.
    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])

    rest_path = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
        ]
    )

    rest_velocity = np.tile(
        np.array([1.0, 0.0, 0.0, 0.0]),
        (3, 1),
    )

    proper = proper_time_along_observer_path(
        rest_path,
        rest_velocity,
        lambda _: minkowski,
    )

    assert np.isclose(proper, 2.0, atol=1e-12)

    # Minkowski observer moving at constant speed.
    beta = 0.6
    gamma = 1.0 / np.sqrt(1.0 - beta**2)

    moving_path = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, beta, 0.0, 0.0],
            [2.0, 2.0 * beta, 0.0, 0.0],
        ]
    )

    moving_velocity = np.tile(
        np.array([1.0, beta, 0.0, 0.0]),
        (3, 1),
    )

    moving_proper = proper_time_along_observer_path(
        moving_path,
        moving_velocity,
        lambda _: minkowski,
    )

    assert np.isclose(
        moving_proper,
        2.0 / gamma,
        atol=1e-12,
    )

    # Invalid non-monotonic coordinate time must be rejected.
    try:
        coordinate_delay_from_path(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
    except SignalDelayError:
        pass
    else:
        raise AssertionError(
            "Non-monotonic coordinate time was accepted."
        )

    # Null tangent cannot be used as a timelike observer trajectory.
    try:
        proper_time_along_observer_path(
            path[:2],
            np.array(
                [
                    [1.0, 1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0, 0.0],
                ]
            ),
            lambda _: minkowski,
        )
    except SignalDelayError:
        pass
    else:
        raise AssertionError(
            "Null trajectory was accepted as a timelike observer path."
        )


if __name__ == "__main__":
    _run_self_tests()
    print("signal_delay.py: self-tests passed.")
