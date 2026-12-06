"""
Local specular reflection of a null photon in Kerr spacetime.

Scope
-----
- Local reflection operator at one spacetime event.
- Geometric validation of the mirror frame and normal.
- Verification of null character, mirror-frame frequency conservation,
  and reversal of the normal momentum component.
- Kerr Boyer-Lindquist radial outward unit normal.

Not implemented
---------------
- Incoming or outgoing geodesic integration.
- Mirror trajectory integration.
- Complete emission-reflection-reception experiment.

Convention
----------
Metric signature: (-, +, +, +)
All vectors are contravariant coordinate components.
The metric is covariant and evaluated at the reflection event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


class ReflectionError(ValueError):
    """Raised when reflection data violate the required geometry."""


@dataclass(frozen=True)
class ReflectionResult:
    """Result and diagnostics of one local specular reflection."""

    photon_in: np.ndarray
    photon_out: np.ndarray
    frequency_in: float
    frequency_out: float
    null_residual_in: float
    null_residual_out: float
    normal_component_in: float
    normal_component_out: float


def _validate_vector(name: str, vector: np.ndarray) -> np.ndarray:
    """Return a finite four-vector."""
    value = np.asarray(vector, dtype=float)

    if value.shape != (4,):
        raise ReflectionError(f"{name} must have shape (4,).")

    if not np.all(np.isfinite(value)):
        raise ReflectionError(f"{name} contains non-finite values.")

    return value


def _validate_metric(metric_tensor: np.ndarray) -> np.ndarray:
    """Return a finite, symmetric 4x4 covariant metric."""
    g = np.asarray(metric_tensor, dtype=float)

    if g.shape != (4, 4):
        raise ReflectionError("Metric tensor must have shape (4, 4).")

    if not np.all(np.isfinite(g)):
        raise ReflectionError("Metric tensor contains non-finite values.")

    if not np.allclose(g, g.T, rtol=0.0, atol=1e-12):
        raise ReflectionError("Metric tensor must be symmetric.")

    return g


def scalar_product(
    metric_tensor: np.ndarray,
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    """Compute g_mu_nu a^mu b^nu."""
    g = _validate_metric(metric_tensor)
    a = _validate_vector("vector_a", vector_a)
    b = _validate_vector("vector_b", vector_b)

    return float(a @ g @ b)


def kerr_radial_outward_unit_normal(
    r: float,
    theta: float,
    params,
) -> np.ndarray:
    """
    Outward unit normal to a Boyer-Lindquist r = constant surface.

    Coordinate order: (t, r, theta, phi).

    Valid outside the outer horizon, where Delta > 0.
    This normal is not by itself a mirror four-velocity.
    The supplied mirror four-velocity must satisfy u.n = 0.
    """
    from kno.spacetime.kerr_metric import outer_horizon_radius

    if not np.isfinite(r) or not np.isfinite(theta):
        raise ReflectionError("r and theta must be finite.")

    horizon = outer_horizon_radius(params)

    if r <= horizon:
        raise ReflectionError(
            "The Boyer-Lindquist radial unit normal requires r > r_plus."
        )

    mass = float(params.M)
    spin = float(params.a)

    sigma = r * r + spin * spin * np.cos(theta) ** 2
    delta = r * r - 2.0 * mass * r + spin * spin

    if sigma <= 0.0 or delta <= 0.0:
        raise ReflectionError("Invalid Kerr radial-normal domain.")

    normal = np.array(
        [0.0, np.sqrt(delta / sigma), 0.0, 0.0],
        dtype=float,
    )

    return normal


def specular_reflection(
    metric_tensor: np.ndarray,
    photon_momentum: np.ndarray,
    mirror_four_velocity: np.ndarray,
    mirror_normal: np.ndarray,
    tolerance: float = 1e-10,
) -> ReflectionResult:
    """
    Apply ideal local specular reflection to a null photon.

    Formula:
        k_out^mu = k_in^mu - 2 (k_in^nu n_nu) n^mu

    Required conditions:
        g(u,u) = -1
        g(n,n) = +1
        g(u,n) = 0
        g(k,k) = 0

    The photon frequency measured by the mirror is:
        omega = -g(u,k)

    The mirror is assumed ideal and lossless in its own rest frame.
    """
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ReflectionError("tolerance must be finite and positive.")

    g = _validate_metric(metric_tensor)
    k_in = _validate_vector("photon_momentum", photon_momentum)
    u = _validate_vector("mirror_four_velocity", mirror_four_velocity)
    n = _validate_vector("mirror_normal", mirror_normal)

    u_squared = float(u @ g @ u)
    n_squared = float(n @ g @ n)
    u_dot_n = float(u @ g @ n)
    k_squared = float(k_in @ g @ k_in)

    if not np.isclose(u_squared, -1.0, rtol=0.0, atol=tolerance):
        raise ReflectionError(
            f"Mirror four-velocity is not unit timelike: g(u,u)={u_squared}."
        )

    if not np.isclose(n_squared, 1.0, rtol=0.0, atol=tolerance):
        raise ReflectionError(
            f"Mirror normal is not unit spacelike: g(n,n)={n_squared}."
        )

    if not np.isclose(u_dot_n, 0.0, rtol=0.0, atol=tolerance):
        raise ReflectionError(
            f"Mirror normal is not orthogonal to its velocity: g(u,n)={u_dot_n}."
        )

    if not np.isclose(k_squared, 0.0, rtol=0.0, atol=tolerance):
        raise ReflectionError(
            f"Incident photon is not null: g(k,k)={k_squared}."
        )

    frequency_in = -float(u @ g @ k_in)

    if not np.isfinite(frequency_in) or frequency_in <= 0.0:
        raise ReflectionError(
            "Incident photon must have positive finite mirror-frame frequency."
        )

    # Covariant normal n_mu = g_mu_nu n^nu.
    n_covariant = g @ n

    # Normal component k^mu n_mu.
    normal_in = float(k_in @ n_covariant)

    # Local specular reflection.
    k_out = k_in - 2.0 * normal_in * n

    frequency_out = -float(u @ g @ k_out)
    null_out = float(k_out @ g @ k_out)
    normal_out = float(k_out @ n_covariant)

    scale = max(1.0, abs(frequency_in), np.linalg.norm(k_in) ** 2)

    if abs(null_out) > tolerance * scale:
        raise ReflectionError(
            f"Null condition not preserved: residual={null_out}."
        )

    if not np.isclose(
        frequency_out,
        frequency_in,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise ReflectionError(
            "Mirror-frame photon frequency was not conserved."
        )

    if not np.isclose(
        normal_out,
        -normal_in,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise ReflectionError(
            "Normal momentum component was not reversed."
        )

    return ReflectionResult(
        photon_in=k_in.copy(),
        photon_out=k_out.copy(),
        frequency_in=frequency_in,
        frequency_out=frequency_out,
        null_residual_in=k_squared,
        null_residual_out=null_out,
        normal_component_in=normal_in,
        normal_component_out=normal_out,
    )


# ---------------------------------------------------------------------
# Analytical unit tests in Minkowski spacetime.
# These tests validate the local operator, not Kerr geodesic propagation.
# ---------------------------------------------------------------------

def test_reflection_preserves_null_character():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])

    u = np.array([1.0, 0.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0, 0.0])

    # Null photon: -1^2 + 0.6^2 + 0.8^2 = 0.
    k = np.array([1.0, -0.6, 0.8, 0.0])

    result = specular_reflection(g, k, u, n)

    assert abs(result.null_residual_in) < 1e-12
    assert abs(result.null_residual_out) < 1e-12


def test_reflection_conserves_mirror_frequency():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])

    u = np.array([1.0, 0.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0, 0.0])
    k = np.array([1.0, -0.6, 0.8, 0.0])

    result = specular_reflection(g, k, u, n)

    assert np.isclose(
        result.frequency_in,
        result.frequency_out,
        rtol=1e-12,
        atol=1e-12,
    )


def test_reflection_reverses_normal_component():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])

    u = np.array([1.0, 0.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0, 0.0])
    k = np.array([1.0, -0.6, 0.8, 0.0])

    result = specular_reflection(g, k, u, n)

    assert np.isclose(result.normal_component_in, -0.6)
    assert np.isclose(result.normal_component_out, 0.6)


def test_tangential_component_is_preserved():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])

    u = np.array([1.0, 0.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0, 0.0])
    k = np.array([1.0, -0.6, 0.8, 0.0])

    result = specular_reflection(g, k, u, n)

    assert np.isclose(result.photon_out[0], result.photon_in[0])
    assert np.isclose(result.photon_out[2], result.photon_in[2])
    assert np.isclose(result.photon_out[3], result.photon_in[3])


def test_invalid_non_null_photon_is_rejected():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])

    u = np.array([1.0, 0.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0, 0.0])
    k = np.array([1.0, 0.0, 0.0, 0.0])

    try:
        specular_reflection(g, k, u, n)
    except ReflectionError:
        return

    raise AssertionError("A non-null photon should have been rejected.")




def test_reflection_in_kerr_metric():
    from kno.spacetime.kerr_metric import KerrParameters, metric

    params = KerrParameters(M=1.0, a=0.5)
    r = 10.0
    theta = np.pi / 2.0

    g = metric(r, theta, params)
    n = kerr_radial_outward_unit_normal(r, theta, params)

    if g[0, 0] >= 0.0:
        raise AssertionError("Static observer is not admissible.")

    u = np.array([1.0 / np.sqrt(-g[0, 0]), 0.0, 0.0, 0.0])
    k = u - n

    result = specular_reflection(g, k, u, n)

    assert abs(result.null_residual_out) < 1e-10
    assert np.isclose(result.frequency_in, 1.0, atol=1e-10)
    assert np.isclose(result.frequency_out, 1.0, atol=1e-10)
    assert np.isclose(
        result.normal_component_out,
        -result.normal_component_in,
        atol=1e-10,
    )



def test_reflection_with_rotating_mirror():
    from kno.spacetime.kerr_metric import KerrParameters, metric

    params = KerrParameters(M=1.0, a=0.5)
    r = 10.0
    theta = np.pi / 2.0
    omega = 0.01

    g = metric(r, theta, params)
    n = kerr_radial_outward_unit_normal(r, theta, params)

    norm_factor = (
        g[0, 0]
        + 2.0 * omega * g[0, 3]
        + omega**2 * g[3, 3]
    )

    if norm_factor >= 0.0:
        raise AssertionError("La trajectoire du miroir n'est pas de genre temps.")

    u_t = 1.0 / np.sqrt(-norm_factor)
    u = np.array([u_t, 0.0, 0.0, omega * u_t])

    assert np.isclose(u @ g @ u, -1.0, atol=1e-10)
    assert np.isclose(u @ g @ n, 0.0, atol=1e-10)

    k = u - n
    result = specular_reflection(g, k, u, n)

    assert abs(result.null_residual_out) < 1e-10
    assert np.isclose(result.frequency_in, 1.0, atol=1e-10)
    assert np.isclose(result.frequency_out, 1.0, atol=1e-10)
    assert np.isclose(
        result.normal_component_out,
        -result.normal_component_in,
        atol=1e-10,
    )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
