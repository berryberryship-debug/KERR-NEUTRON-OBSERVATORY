
"""
Relativistic frequency shift between an emitter and a receiver.

The module computes the frequency ratio from the contraction of the
photon four-momentum with the emitter and receiver four-velocities.

For metric signature (-,+,+,+), the frequency measured by an observer
with four-velocity u and photon four-momentum k is proportional to

    omega = -g_mu_nu u^mu k^nu

Therefore,

    g_receiver_emitter = omega_receiver / omega_emitter

    1 + z = omega_emitter / omega_receiver

where z is the conventional redshift parameter.

Scope
-----
This module evaluates local frequency measurements from supplied
four-vectors and a supplied metric. It does not calculate photon
trajectories, solve the null geodesic equation, or determine the
emitter and receiver four-velocities.

It can therefore be used with trajectories and photon momenta computed
by other modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


RealArray = npt.NDArray[np.float64]


class RedshiftError(ValueError):
    """Raised when metric or four-vector data are physically invalid."""


@dataclass(frozen=True, slots=True)
class FrequencyShift:
    """Frequency measurements and their dimensionless ratios."""

    emitted_frequency: float
    received_frequency: float
    frequency_ratio: float
    redshift: float
    blueshift: bool

    @property
    def logarithmic_shift(self) -> float:
        """Return ln(received frequency / emitted frequency)."""

        return float(np.log(self.frequency_ratio))


def _validate_tolerance(tolerance: float) -> float:
    value = float(tolerance)

    if not np.isfinite(value) or value <= 0.0:
        raise RedshiftError(
            "Tolerance must be finite and strictly positive."
        )

    return value


def _as_real_vector(
    vector: npt.ArrayLike,
    *,
    name: str,
) -> RealArray:
    try:
        result = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RedshiftError(
            f"{name} must be a real numerical vector."
        ) from exc

    if result.ndim != 1 or result.shape != (4,):
        raise RedshiftError(
            f"{name} must contain exactly four components."
        )

    if not np.all(np.isfinite(result)):
        raise RedshiftError(
            f"{name} contains non-finite values."
        )

    return np.array(result, dtype=np.float64, copy=True)


def _validate_metric(
    metric: npt.ArrayLike,
    *,
    tolerance: float,
) -> RealArray:
    try:
        g = np.asarray(metric, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RedshiftError(
            "Metric must be a real numerical matrix."
        ) from exc

    if g.shape != (4, 4):
        raise RedshiftError(
            "Metric must have shape (4, 4)."
        )

    if not np.all(np.isfinite(g)):
        raise RedshiftError(
            "Metric contains non-finite values."
        )

    if not np.allclose(g, g.T, atol=tolerance, rtol=0.0):
        raise RedshiftError(
            "Metric must be symmetric."
        )

    eigenvalues = np.linalg.eigvalsh(g)

    negative = int(np.count_nonzero(eigenvalues < -tolerance))
    positive = int(np.count_nonzero(eigenvalues > tolerance))

    if negative != 1 or positive != 3:
        raise RedshiftError(
            "Metric must have Lorentzian signature (-,+,+,+)."
        )

    return np.array(g, dtype=np.float64, copy=True)


def measured_frequency(
    metric: npt.ArrayLike,
    observer_four_velocity: npt.ArrayLike,
    photon_four_momentum: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
    validate_timelike: bool = True,
    validate_null: bool = True,
) -> float:
    """
    Compute the photon frequency measured by an observer.

    Frequency is calculated in geometric units from

        omega = -g_mu_nu u^mu k^nu.

    The result is proportional to physical frequency. A common conversion
    factor cancels in frequency ratios when the same units are used at
    emission and reception.
    """

    tol = _validate_tolerance(tolerance)

    g = _validate_metric(metric, tolerance=tol)

    u = _as_real_vector(
        observer_four_velocity,
        name="Observer four-velocity",
    )

    k = _as_real_vector(
        photon_four_momentum,
        name="Photon four-momentum",
    )

    u_norm = float(u @ g @ u)
    k_norm = float(k @ g @ k)

    if validate_timelike and not np.isclose(
        u_norm,
        -1.0,
        atol=100.0 * tol,
        rtol=0.0,
    ):
        raise RedshiftError(
            "Observer four-velocity must be normalized to u.u = -1."
        )

    if validate_null and not np.isclose(
        k_norm,
        0.0,
        atol=100.0 * tol,
        rtol=0.0,
    ):
        raise RedshiftError(
            "Photon four-momentum must be null: k.k = 0."
        )

    frequency = -float(u @ g @ k)

    if not np.isfinite(frequency) or frequency <= 0.0:
        raise RedshiftError(
            "Measured photon frequency must be finite and positive."
        )

    return frequency


def frequency_shift(
    emission_metric: npt.ArrayLike,
    reception_metric: npt.ArrayLike,
    emitter_four_velocity: npt.ArrayLike,
    receiver_four_velocity: npt.ArrayLike,
    photon_momentum_emission: npt.ArrayLike,
    photon_momentum_reception: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> FrequencyShift:
    """
    Compute the frequency shift between emission and reception events.

    The photon momentum and metric are evaluated separately at the two
    events. This permits coordinate representations that vary along the
    propagation path, provided all vectors and metrics use compatible
    coordinate conventions at their respective events.
    """

    omega_emission = measured_frequency(
        emission_metric,
        emitter_four_velocity,
        photon_momentum_emission,
        tolerance=tolerance,
    )

    omega_reception = measured_frequency(
        reception_metric,
        receiver_four_velocity,
        photon_momentum_reception,
        tolerance=tolerance,
    )

    ratio = omega_reception / omega_emission

    redshift = (omega_emission / omega_reception) - 1.0

    return FrequencyShift(
        emitted_frequency=float(omega_emission),
        received_frequency=float(omega_reception),
        frequency_ratio=float(ratio),
        redshift=float(redshift),
        blueshift=bool(ratio > 1.0),
    )


def gravitational_redshift_static_schwarzschild(
    mass: float,
    emission_radius: float,
    reception_radius: float,
) -> float:
    """
    Return the received/emitted frequency ratio for static observers
    in Schwarzschild spacetime.

    The expression is valid outside the Schwarzschild horizon:

        omega_r / omega_e =
        sqrt[(1 - 2M/r_e) / (1 - 2M/r_r)].

    Geometric units G = c = 1 are assumed.
    """

    m = float(mass)
    r_e = float(emission_radius)
    r_r = float(reception_radius)

    if not np.all(np.isfinite([m, r_e, r_r])):
        raise RedshiftError("Mass and radii must be finite.")

    if m <= 0.0:
        raise RedshiftError("Mass must be strictly positive.")

    if r_e <= 2.0 * m or r_r <= 2.0 * m:
        raise RedshiftError(
            "Static Schwarzschild observers must lie outside r = 2M."
        )

    numerator = 1.0 - 2.0 * m / r_e
    denominator = 1.0 - 2.0 * m / r_r

    return float(np.sqrt(numerator / denominator))


def _run_self_tests() -> None:
    """Run analytical consistency tests."""

    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])

    # Static observer in Minkowski spacetime.
    observer = np.array([1.0, 0.0, 0.0, 0.0])

    # Future-directed radial null photon, with positive measured energy.
    photon = np.array([1.0, 1.0, 0.0, 0.0])

    omega = measured_frequency(
        minkowski,
        observer,
        photon,
    )

    assert np.isclose(omega, 1.0, atol=1e-12)

    # Identical emission and reception measurements produce no shift.
    result = frequency_shift(
        minkowski,
        minkowski,
        observer,
        observer,
        photon,
        photon,
    )

    assert np.isclose(result.frequency_ratio, 1.0, atol=1e-12)
    assert np.isclose(result.redshift, 0.0, atol=1e-12)
    assert not result.blueshift

    # Static Schwarzschild gravitational redshift.
    ratio = gravitational_redshift_static_schwarzschild(
        mass=1.0,
        emission_radius=10.0,
        reception_radius=20.0,
    )

    expected = np.sqrt((1.0 - 2.0 / 10.0) / (1.0 - 2.0 / 20.0))

    assert np.isclose(ratio, expected, atol=1e-12)
    assert ratio < 1.0

    # Moving observer: measured frequency must remain positive.
    beta = 0.5
    gamma = 1.0 / np.sqrt(1.0 - beta**2)

    moving_observer = np.array([gamma, gamma * beta, 0.0, 0.0])

    moving_frequency = measured_frequency(
        minkowski,
        moving_observer,
        photon,
    )

    assert moving_frequency > 0.0

    # Invalid timelike normalization must be rejected.
    try:
        measured_frequency(
            minkowski,
            [2.0, 0.0, 0.0, 0.0],
            photon,
        )
    except RedshiftError:
        pass
    else:
        raise AssertionError(
            "Invalid observer normalization was accepted."
        )

    # Invalid non-null photon momentum must be rejected.
    try:
        measured_frequency(
            minkowski,
            observer,
            [1.0, 0.0, 0.0, 0.0],
        )
    except RedshiftError:
        pass
    else:
        raise AssertionError(
            "Non-null photon momentum was accepted."
        )


if __name__ == "__main__":
    _run_self_tests()
    print("redshift.py: self-tests passed.")
