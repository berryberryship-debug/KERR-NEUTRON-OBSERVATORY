
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kno.spacetime.kerr_metric import KerrMetric, KerrParameters
from kno.spacetime.riemann_tensor import (
    riemann_tensor,
    ricci_tensor_from_riemann,
)


@dataclass(frozen=True)
class ConvergencePoint:
    r: float
    theta: float


def analytic_kretschmann(
    M: float,
    a: float,
    r: float,
    theta: float,
) -> float:
    """
    Analytical Kerr Kretschmann scalar.

    K = 48 M² Re[(r - i a cos(theta))^(-6)].

    Uses complex arithmetic to avoid explicit expansion
    of alternating polynomial terms.
    """
    if M <= 0.0:
        raise ValueError("M must be strictly positive.")
    if abs(a) > M:
        raise ValueError("Kerr parameter must satisfy |a| <= M.")
    if r <= 0.0:
        raise ValueError("r must be strictly positive.")

    z = complex(r, -a * math.cos(theta))
    return float(np.real(48.0 * M**2 / z**6))


def evaluate_invariants(
    metric: KerrMetric,
    point: np.ndarray,
    metric_step: float,
    christoffel_step: float,
) -> dict[str, float]:
    """
    Evaluate numerical curvature invariants.

    Riemann convention:
        R^rho_{ sigma mu nu }

    The Ricci scalar is contracted explicitly with g^(-1).
    """
    point = np.asarray(point, dtype=float)

    if point.shape != (4,):
        raise ValueError("point must be a four-dimensional vector.")

    if metric_step <= 0.0 or christoffel_step <= 0.0:
        raise ValueError("Finite-difference steps must be positive.")

    _, r, theta, _ = point

    g = np.asarray(metric.covariant(r, theta), dtype=float)

    if g.shape != (4, 4):
        raise ValueError("Metric must have shape (4, 4).")

    if not np.all(np.isfinite(g)):
        raise ValueError("Metric contains non-finite values.")

    g_inv = np.linalg.inv(g)

    def metric_function(x: np.ndarray) -> np.ndarray:
        return np.asarray(
            metric.covariant(float(x[1]), float(x[2])),
            dtype=float,
        )

    Rm = np.asarray(
        riemann_tensor(
            metric_function,
            point,
            metric_step=metric_step,
            christoffel_step=christoffel_step,
        ),
        dtype=float,
    )

    if Rm.shape != (4, 4, 4, 4):
        raise ValueError(
            f"Unexpected Riemann tensor shape: {Rm.shape}"
        )

    if not np.all(np.isfinite(Rm)):
        raise ValueError("Riemann tensor contains non-finite values.")

    # Ricci contraction:
    # R_sigma_nu = R^rho_{ sigma rho nu }
    ricci = np.asarray(
        ricci_tensor_from_riemann(Rm),
        dtype=float,
    )

    # Explicit scalar contraction:
    # R = g^(sigma nu) R_sigma_nu
    ricci_scalar = float(
        np.einsum(
            "ij,ij->",
            g_inv,
            ricci,
            optimize=True,
        )
    )

    # Ricci invariant:
    # R_mn R^mn = R_ij g^ik g^jl R_kl
    ricci_squared = float(
        np.einsum(
            "ij,ik,jl,kl->",
            ricci,
            g_inv,
            g_inv,
            ricci,
            optimize=True,
        )
    )

    # Lower the first Riemann index:
    # R_abcd = g_ae R^e_bcd
    R_cov = np.einsum(
        "ae,ebcd->abcd",
        g,
        Rm,
        optimize=True,
    )

    # Kretschmann:
    # R_abcd R^abcd
    kretschmann = float(
        np.einsum(
            "abcd,ae,bf,cg,dh,efgh->",
            R_cov,
            g_inv,
            g_inv,
            g_inv,
            g_inv,
            R_cov,
            optimize=True,
        )
    )

    return {
        "ricci_norm": float(np.linalg.norm(ricci)),
        "ricci_scalar": ricci_scalar,
        "ricci_squared": ricci_squared,
        "kretschmann": kretschmann,
    }


def run_convergence(
    M: float = 1.0,
    a: float = 0.5,
    points: tuple[ConvergencePoint, ...] | None = None,
    metric_steps: tuple[float, ...] = (
        3e-4,
        1e-4,
        3e-5,
    ),
    christoffel_steps: tuple[float, ...] = (
        1e-3,
        3e-4,
        1e-4,
    ),
) -> None:
    if points is None:
        points = (
            ConvergencePoint(5.0, math.pi / 4.0),
            ConvergencePoint(5.0, math.pi / 2.0),
            ConvergencePoint(10.0, math.pi / 4.0),
            ConvergencePoint(10.0, math.pi / 2.0),
        )

    params = KerrParameters(M=M, a=a)
    metric = KerrMetric(params)

    print("=" * 100)
    print("KERR CURVATURE CONVERGENCE AUDIT")
    print(f"M={M:.6g}  a={a:.6g}  a/M={a/M:.6g}")
    print("Riemann convention: R^rho_{ sigma mu nu }")
    print("Ricci scalar: explicit contraction with inverse metric")
    print("=" * 100)

    for sample in points:
        r = sample.r
        theta = sample.theta

        point = np.array(
            [0.0, r, theta, 0.0],
            dtype=float,
        )

        reference_K = analytic_kretschmann(
            M,
            a,
            r,
            theta,
        )

        print()
        print(
            f"POINT r={r:.8g}, theta={theta:.8g}, "
            f"K_analytic={reference_K:+.12e}"
        )
        print(
            "metric_step       gamma_step       "
            "Ricci_norm        Ricci_scalar      "
            "Ricci_squared     K_numeric        K_rel_error"
        )

        for h in metric_steps:
            for gh in christoffel_steps:
                try:
                    result = evaluate_invariants(
                        metric=metric,
                        point=point,
                        metric_step=h,
                        christoffel_step=gh,
                    )

                    if abs(reference_K) > 1e-30:
                        relative_error = abs(
                            result["kretschmann"] - reference_K
                        ) / abs(reference_K)
                    else:
                        relative_error = float("nan")

                    print(
                        f"{h:14.3e} "
                        f"{gh:14.3e} "
                        f"{result['ricci_norm']:+14.6e} "
                        f"{result['ricci_scalar']:+14.6e} "
                        f"{result['ricci_squared']:+14.6e} "
                        f"{result['kretschmann']:+14.6e} "
                        f"{relative_error:14.6e}"
                    )

                except Exception as exc:
                    print(
                        f"{h:14.3e} "
                        f"{gh:14.3e} "
                        f"FAILED: {type(exc).__name__}: {exc}"
                    )


def _self_test() -> None:
    # Schwarzschild limit: a = 0
    M = 1.0
    r = 5.0

    expected = 48.0 * M**2 / r**6

    observed = analytic_kretschmann(
        M=M,
        a=0.0,
        r=r,
        theta=0.73,
    )

    assert math.isclose(
        observed,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Equatorial Kerr limit: cos(pi/2) = 0
    a = 0.7

    observed_equatorial = analytic_kretschmann(
        M=M,
        a=a,
        r=r,
        theta=math.pi / 2.0,
    )

    assert math.isclose(
        observed_equatorial,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Check equivalence with the expanded polynomial.
    theta = math.pi / 4.0
    u = a * math.cos(theta)

    polynomial = (
        r**6
        - 15.0 * r**4 * u**2
        + 15.0 * r**2 * u**4
        - u**6
    )

    sigma = r**2 + u**2

    expanded = 48.0 * M**2 * polynomial / sigma**6

    complex_value = analytic_kretschmann(
        M=M,
        a=a,
        r=r,
        theta=theta,
    )

    assert math.isclose(
        complex_value,
        expanded,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    # Check the exact factorization with coefficient 12.
    factorized = (
        (r**2 - u**2)
        * ((r**2 - u**2)**2 - 12.0 * r**2 * u**2)
    )

    assert math.isclose(
        factorized,
        polynomial,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    print("curvature_convergence.py : self-test OK")


if __name__ == "__main__":
    _self_test()
    run_convergence()
