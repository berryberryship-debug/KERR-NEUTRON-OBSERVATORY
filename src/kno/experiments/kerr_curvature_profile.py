
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KerrProfileParameters:
    M: float = 1.0
    a: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.M) or self.M <= 0.0:
            raise ValueError("M must be finite and strictly positive.")

        if not math.isfinite(self.a):
            raise ValueError("a must be finite.")

        if abs(self.a) > self.M:
            raise ValueError("Kerr condition |a| <= M is required.")

    @property
    def r_plus(self) -> float:
        return self.M + math.sqrt(self.M**2 - self.a**2)

    @property
    def r_minus(self) -> float:
        return self.M - math.sqrt(self.M**2 - self.a**2)


def sigma(r: float, theta: float, a: float) -> float:
    return r**2 + a**2 * math.cos(theta)**2


def kerr_kretschmann(
    r: float,
    theta: float,
    params: KerrProfileParameters,
) -> float:
    """
    Exact Kerr Kretschmann scalar.

    K = 48 M² Re[(r - i a cos(theta))^(-6)].

    The invariant is signed in Lorentzian spacetime;
    it is not constrained to be non-negative.
    """
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError("r must be finite and strictly positive.")

    if not math.isfinite(theta):
        raise ValueError("theta must be finite.")

    z = complex(r, -params.a * math.cos(theta))

    return float(
        np.real(48.0 * params.M**2 / z**6)
    )


def kerr_weyl_magnitude_squared(
    r: float,
    theta: float,
    params: KerrProfileParameters,
) -> float:
    """
    In vacuum Kerr, C_abcd C^abcd = R_abcd R^abcd.

    This function is therefore equal to the Kretschmann
    scalar, not its absolute value.
    """
    return kerr_kretschmann(r, theta, params)


def sample_profile(
    params: KerrProfileParameters,
    radii: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    radii = np.asarray(radii, dtype=float)
    angles = np.asarray(angles, dtype=float)

    if radii.ndim != 1 or angles.ndim != 1:
        raise ValueError("radii and angles must be one-dimensional.")

    if radii.size == 0 or angles.size == 0:
        raise ValueError("Sampling arrays cannot be empty.")

    if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError("All radii must be finite and positive.")

    if not np.all(np.isfinite(angles)):
        raise ValueError("All angles must be finite.")

    result = np.empty(
        (radii.size, angles.size),
        dtype=float,
    )

    for i, r in enumerate(radii):
        for j, theta in enumerate(angles):
            result[i, j] = kerr_kretschmann(
                float(r),
                float(theta),
                params,
            )

    return result


def find_sign_changes(
    radii: np.ndarray,
    values: np.ndarray,
) -> list[tuple[float, float]]:
    """
    Detect sampled sign changes along a radial profile.

    Returns intervals (r_left, r_right).
    This is a bracket detector, not a root solver.
    """
    radii = np.asarray(radii, dtype=float)
    values = np.asarray(values, dtype=float)

    if radii.ndim != 1 or values.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if radii.size != values.size:
        raise ValueError("radii and values must have equal lengths.")

    if radii.size < 2:
        return []

    if not np.all(np.isfinite(radii)):
        raise ValueError("radii contain non-finite values.")

    if not np.all(np.isfinite(values)):
        raise ValueError("values contain non-finite values.")

    changes: list[tuple[float, float]] = []

    for i in range(radii.size - 1):
        if values[i] == 0.0 or values[i + 1] == 0.0:
            continue

        if np.signbit(values[i]) != np.signbit(values[i + 1]):
            changes.append(
                (float(radii[i]), float(radii[i + 1]))
            )

    return changes


def radial_asymptotic_check(
    radii: np.ndarray,
    params: KerrProfileParameters,
    theta: float,
) -> list[tuple[float, float, float]]:
    """
    Compare K(r, theta) with the leading asymptotic term
    48 M² / r^6.

    The leading term is independent of spin and angle.
    """
    output = []

    for r in np.asarray(radii, dtype=float):
        if not math.isfinite(float(r)) or r <= 0.0:
            raise ValueError("All radii must be positive.")

        numerical = kerr_kretschmann(
            float(r),
            theta,
            params,
        )

        leading = 48.0 * params.M**2 / float(r)**6

        relative_difference = (
            abs(numerical - leading) / abs(leading)
            if leading != 0.0
            else float("nan")
        )

        output.append(
            (
                float(r),
                numerical,
                relative_difference,
            )
        )

    return output


def print_profile(
    params: KerrProfileParameters,
    radii: np.ndarray,
    angles: np.ndarray,
) -> None:
    values = sample_profile(params, radii, angles)

    print("=" * 88)
    print("KERR ANALYTICAL CURVATURE PROFILE")
    print(f"M       = {params.M:.8g}")
    print(f"a       = {params.a:.8g}")
    print(f"a/M     = {params.a / params.M:.8g}")
    print(f"r_plus  = {params.r_plus:.12g}")
    print(f"r_minus = {params.r_minus:.12g}")
    print("=" * 88)

    for j, theta in enumerate(angles):
        column = values[:, j]

        print()
        print(f"theta = {theta:.10f}")
        print("r                  Kretschmann")

        for r, value in zip(radii, column):
            print(f"{r:18.10e} {value:+20.12e}")

        changes = find_sign_changes(radii, column)

        if changes:
            print("Sign-change brackets:")
            for left, right in changes:
                print(f"  [{left:.10e}, {right:.10e}]")
        else:
            print("No sampled sign change.")

    print()
    print("ASymptotic radial check at the equator")
    print("r                  K_numeric           relative_difference")

    for r, value, error in radial_asymptotic_check(
        radii,
        params,
        math.pi / 2.0,
    ):
        print(
            f"{r:18.10e} "
            f"{value:+20.12e} "
            f"{error:20.12e}"
        )


def _self_test() -> None:
    params = KerrProfileParameters(M=1.0, a=0.5)

    # Schwarzschild limit.
    schwarzschild = KerrProfileParameters(M=1.0, a=0.0)
    r = 5.0

    expected = 48.0 / r**6

    observed = kerr_kretschmann(
        r,
        0.7,
        schwarzschild,
    )

    assert math.isclose(
        observed,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Equatorial Kerr limit.
    equatorial = kerr_kretschmann(
        r,
        math.pi / 2.0,
        params,
    )

    assert math.isclose(
        equatorial,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Symmetry under theta -> pi - theta.
    theta = 0.43

    upper = kerr_kretschmann(
        r,
        theta,
        params,
    )

    lower = kerr_kretschmann(
        r,
        math.pi - theta,
        params,
    )

    assert math.isclose(
        upper,
        lower,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Symmetry under a -> -a.
    negative_spin = KerrProfileParameters(
        M=1.0,
        a=-0.5,
    )

    negative_value = kerr_kretschmann(
        r,
        theta,
        negative_spin,
    )

    assert math.isclose(
        upper,
        negative_value,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Exact equatorial asymptotic expression.
    for radius in (5.0, 10.0, 20.0):
        value = kerr_kretschmann(
            radius,
            math.pi / 2.0,
            params,
        )

        reference = 48.0 / radius**6

        assert math.isclose(
            value,
            reference,
            rel_tol=1e-12,
            abs_tol=1e-14,
        )

    # Confirm that the sign is not artificially constrained.
    # This sample is deliberately selected inside the Kerr
    # geometry where the invariant can become negative.
    negative_sample = kerr_kretschmann(
        0.5,
        0.0,
        params,
    )

    assert negative_sample < 0.0

    print("kerr_curvature_profile.py : self-test OK")


if __name__ == "__main__":
    _self_test()

    parameters = KerrProfileParameters(
        M=1.0,
        a=0.5,
    )

    radii = np.geomspace(
        parameters.r_plus * 1.001,
        100.0,
        12,
    )

    angles = np.array(
        [
            0.0,
            math.pi / 4.0,
            math.pi / 2.0,
        ],
        dtype=float,
    )

    print_profile(
        parameters,
        radii,
        angles,
    )
