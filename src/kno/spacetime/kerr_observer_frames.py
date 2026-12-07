
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kno.spacetime.kerr_metric import KerrMetric


class ObserverFrameError(ValueError):
    """Invalid or physically inadmissible observer frame."""


@dataclass(frozen=True)
class KerrObserver:
    """
    Circular observer in Boyer-Lindquist coordinates.

    Four-velocity ordering:
        (t, r, theta, phi)

    The observer has constant r and theta and angular
    velocity Omega = d(phi)/d(t).
    """

    four_velocity: tuple[float, float, float, float]
    angular_velocity: float
    normalization: float
    observer_type: str

    def as_array(self) -> np.ndarray:
        return np.asarray(self.four_velocity, dtype=float)


def _validate_metric(metric: np.ndarray) -> np.ndarray:
    g = np.asarray(metric, dtype=float)

    if g.shape != (4, 4):
        raise ObserverFrameError(
            "Metric must have shape (4, 4)."
        )

    if not np.all(np.isfinite(g)):
        raise ObserverFrameError(
            "Metric contains non-finite values."
        )

    if not np.allclose(g, g.T, rtol=1e-10, atol=1e-12):
        raise ObserverFrameError(
            "Metric must be symmetric."
        )

    return g


def _validate_coordinates(
    r: float,
    theta: float,
) -> None:
    if not math.isfinite(r) or r <= 0.0:
        raise ObserverFrameError(
            "r must be finite and strictly positive."
        )

    if not math.isfinite(theta):
        raise ObserverFrameError(
            "theta must be finite."
        )

    if not 0.0 <= theta <= math.pi:
        raise ObserverFrameError(
            "theta must belong to [0, pi]."
        )


def _construct_circular_observer(
    g: np.ndarray,
    omega: float,
    observer_type: str,
) -> KerrObserver:
    """
    Construct u^mu = u^t (1, 0, 0, Omega).

    Normalization:
        g_mu_nu u^mu u^nu = -1
    """
    if not math.isfinite(omega):
        raise ObserverFrameError(
            "Angular velocity must be finite."
        )

    g = _validate_metric(g)

    norm_squared = -(
        g[0, 0]
        + 2.0 * omega * g[0, 3]
        + omega**2 * g[3, 3]
    )

    if not math.isfinite(norm_squared) or norm_squared <= 0.0:
        raise ObserverFrameError(
            "The proposed circular worldline is not timelike."
        )

    u_t = 1.0 / math.sqrt(norm_squared)

    four_velocity = (
        u_t,
        0.0,
        0.0,
        omega * u_t,
    )

    u = np.asarray(four_velocity, dtype=float)

    measured_norm = float(
        np.einsum(
            "i,ij,j->",
            u,
            g,
            u,
        )
    )

    if not math.isclose(
        measured_norm,
        -1.0,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ObserverFrameError(
            f"Four-velocity normalization failed: {measured_norm}"
        )

    return KerrObserver(
        four_velocity=four_velocity,
        angular_velocity=omega,
        normalization=u_t,
        observer_type=observer_type,
    )


def static_observer(
    metric: KerrMetric,
    r: float,
    theta: float,
) -> KerrObserver:
    """
    Static observer:
        u^mu = u^t (1, 0, 0, 0).

    Only admissible where g_tt < 0.
    """
    _validate_coordinates(r, theta)

    g = _validate_metric(
        metric.covariant(r, theta)
    )

    if g[0, 0] >= 0.0:
        raise ObserverFrameError(
            "Static observers are inadmissible at or inside "
            "the stationary-limit surface."
        )

    return _construct_circular_observer(
        g,
        omega=0.0,
        observer_type="static",
    )


def circular_observer(
    metric: KerrMetric,
    r: float,
    theta: float,
    omega: float,
) -> KerrObserver:
    """
    Circular observer with prescribed angular velocity.

    The worldline is accepted only if it is timelike.
    No geodesic condition is imposed.
    """
    _validate_coordinates(r, theta)

    g = _validate_metric(
        metric.covariant(r, theta)
    )

    return _construct_circular_observer(
        g,
        omega=omega,
        observer_type="circular",
    )


def zamo_observer(
    metric: KerrMetric,
    r: float,
    theta: float,
) -> KerrObserver:
    """
    Zero-angular-momentum observer.

    Omega_ZAMO = -g_tphi / g_phiphi.

    The ZAMO is locally nonrotating with respect to
    the asymptotically defined angular coordinate.
    """
    _validate_coordinates(r, theta)

    g = _validate_metric(
        metric.covariant(r, theta)
    )

    g_phiphi = g[3, 3]

    if abs(g_phiphi) < 1e-14:
        raise ObserverFrameError(
            "ZAMO angular velocity is undefined at this coordinate point."
        )

    omega = -g[0, 3] / g_phiphi

    return _construct_circular_observer(
        g,
        omega=float(omega),
        observer_type="zamo",
    )


def scalar_product(
    metric: KerrMetric,
    r: float,
    theta: float,
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    g = _validate_metric(
        metric.covariant(r, theta)
    )

    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.shape != (4,) or b.shape != (4,):
        raise ObserverFrameError(
            "Vectors must have four components."
        )

    return float(
        np.einsum(
            "i,ij,j->",
            a,
            g,
            b,
        )
    )


def verify_observer(
    metric: KerrMetric,
    r: float,
    theta: float,
    observer: KerrObserver,
    tolerance: float = 1e-10,
) -> bool:
    u = observer.as_array()

    norm = scalar_product(
        metric,
        r,
        theta,
        u,
        u,
    )

    return math.isclose(
        norm,
        -1.0,
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def print_observer(
    metric: KerrMetric,
    r: float,
    theta: float,
    observer: KerrObserver,
) -> None:
    u = observer.as_array()

    norm = scalar_product(
        metric,
        r,
        theta,
        u,
        u,
    )

    print(f"Observer type       : {observer.observer_type}")
    print(
        f"Angular velocity    : "
        f"{observer.angular_velocity:+.12e}"
    )
    print(
        f"Normalization u^t   : "
        f"{observer.normalization:+.12e}"
    )
    print(
        "Four-velocity       : "
        + np.array2string(u, precision=12)
    )
    print(f"u.u                 : {norm:+.12e}")


def _self_test() -> None:
    from kno.spacetime.kerr_metric import KerrParameters

    params = KerrParameters(
        M=1.0,
        a=0.5,
    )

    metric = KerrMetric(params)

    # Outside the ergosphere: static observer is admissible.
    r = 5.0
    theta = math.pi / 2.0

    static = static_observer(
        metric,
        r,
        theta,
    )

    assert verify_observer(
        metric,
        r,
        theta,
        static,
    )

    # ZAMO normalization.
    zamo = zamo_observer(
        metric,
        r,
        theta,
    )

    assert verify_observer(
        metric,
        r,
        theta,
        zamo,
    )

    # ZAMO has zero covariant azimuthal momentum:
    # u_phi = g_phi_mu u^mu = 0.
    g = metric.covariant(r, theta)
    u = zamo.as_array()

    u_phi = float(
        np.einsum(
            "i,i->",
            g[3, :],
            u,
        )
    )

    assert abs(u_phi) < 1e-10

    # Inside the equatorial ergosphere:
    # static observer is forbidden, ZAMO remains admissible.
    r_inside_ergosphere = 1.8

    try:
        static_observer(
            metric,
            r_inside_ergosphere,
            theta,
        )
    except ObserverFrameError:
        pass
    else:
        raise AssertionError(
            "Static observer should be rejected inside ergosphere."
        )

    zamo_inside = zamo_observer(
        metric,
        r_inside_ergosphere,
        theta,
    )

    assert verify_observer(
        metric,
        r_inside_ergosphere,
        theta,
        zamo_inside,
    )

    # An inadmissible circular angular velocity must be rejected.
    try:
        circular_observer(
            metric,
            r,
            theta,
            omega=100.0,
        )
    except ObserverFrameError:
        pass
    else:
        raise AssertionError(
            "Non-timelike circular observer should be rejected."
        )

    print("kerr_observer_frames.py : self-test OK")


if __name__ == "__main__":
    _self_test()
