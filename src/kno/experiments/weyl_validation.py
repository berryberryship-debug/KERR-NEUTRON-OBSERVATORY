
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
weyl_validation.py

Validation analytique du calcul du tenseur de Weyl
dans une géométrie de Kerr.

Objectifs
---------
1. Comparer C_abcd C^abcd numérique et analytique.
2. Vérifier la limite de Schwarzschild (a = 0).
3. Mesurer les résidus de symétrie du tenseur de Weyl.
4. Quantifier les erreurs relatives numériques.

La validation repose sur l'identité du vide de Kerr :
    R_ab = 0
    C_abcd = R_abcd

Invariant analytique :
    C² = 48 M² Re[(r - i a cos(theta))^-6]

Aucune interprétation physique supplémentaire n'est
déduite de ce seul audit numérique.
"""

from __future__ import annotations

import math
import numpy as np

from kno.spacetime.kerr_metric import (
    KerrParameters,
    KerrMetric,
)

from kno.spacetime.covariant_derivative import (
    make_kerr_metric_function,
)

from kno.spacetime.riemann_tensor import (
    riemann_tensor,
)

from kno.spacetime.weyl_tensor import (
    weyl_tensor_from_riemann,
    weyl_squared,
    weyl_diagnostics,
)


class WeylValidationError(RuntimeError):
    """Erreur durant la validation analytique de Weyl."""


def analytic_kerr_weyl_squared(
    M: float,
    a: float,
    r: float,
    theta: float,
) -> float:
    """
    Invariant analytique de Weyl pour Kerr.

    C² = 48 M² Re[(r - i a cos(theta))^-6]

    Forme réelle développée :
    48 M² (r⁶ - 15 a² r⁴ c²
           + 15 a⁴ r² c⁴ - a⁶ c⁶)
    / (r² + a² c²)^6
    """

    values = (M, a, r, theta)

    if not all(math.isfinite(float(v)) for v in values):
        raise WeylValidationError(
            "Les paramètres doivent être finis."
        )

    if M <= 0.0:
        raise WeylValidationError("M doit être positif.")

    if abs(a) > M:
        raise WeylValidationError("|a| ne peut pas dépasser M.")

    if r <= 0.0:
        raise WeylValidationError("r doit être positif.")

    c = math.cos(theta)
    sigma = r * r + a * a * c * c

    numerator = (
        r**6
        - 15.0 * a**2 * r**4 * c**2
        + 15.0 * a**4 * r**2 * c**4
        - a**6 * c**6
    )

    return 48.0 * M**2 * numerator / sigma**6


def schwarzschild_weyl_squared(
    M: float,
    r: float,
) -> float:
    """Invariant analytique C² = 48 M²/r⁶ pour Schwarzschild."""

    if not math.isfinite(M) or not math.isfinite(r):
        raise WeylValidationError("M et r doivent être finis.")

    if M <= 0.0 or r <= 0.0:
        raise WeylValidationError("M et r doivent être positifs.")

    return 48.0 * M**2 / r**6


def validate_kerr_point(
    M: float,
    a: float,
    r: float,
    theta: float,
    phi: float = 0.4,
    metric_step: float = 3e-5,
    christoffel_step: float = 1e-4,
) -> dict[str, float]:
    """
    Effectue la comparaison numérique/analytique en un point.

    Retourne les invariants et les résidus géométriques.
    """

    params = KerrParameters(M=M, a=a)
    metric = KerrMetric(params)

    horizon = M + math.sqrt(M**2 - a**2)

    if r <= horizon:
        raise WeylValidationError(
            "Le point doit être extérieur à l'horizon."
        )

    if not 0.0 < theta < math.pi:
        raise WeylValidationError(
            "theta doit appartenir à ]0, pi[."
        )

    g = metric.covariant(r, theta)
    g_inv = np.linalg.inv(g)

    point = np.array([0.0, r, theta, phi], dtype=float)

    metric_function = make_kerr_metric_function(metric)

    Rm = riemann_tensor(
        metric_function,
        point,
        metric_step=metric_step,
        christoffel_step=christoffel_step,
    )

    C = weyl_tensor_from_riemann(Rm, g)

    numerical = weyl_squared(C, g_inv)

    analytic = analytic_kerr_weyl_squared(
        M=M,
        a=a,
        r=r,
        theta=theta,
    )

    relative_error = abs(numerical - analytic) / max(
        abs(analytic),
        1e-30,
    )

    diagnostics = weyl_diagnostics(C, g_inv)

    return {
        "numerical_C2": float(numerical),
        "analytic_C2": float(analytic),
        "relative_error": float(relative_error),
        "antisymmetry_first": diagnostics[
            "antisymmetry_first_relative"
        ],
        "antisymmetry_last": diagnostics[
            "antisymmetry_last_relative"
        ],
        "pair_exchange": diagnostics[
            "pair_exchange_relative"
        ],
        "trace": diagnostics["trace_relative"],
    }


def run_validation() -> list[dict[str, float]]:
    """Exécute la campagne de validation de référence."""

    M = 1.0

    cases = [
        (0.0, 5.0, math.pi / 4),
        (0.0, 10.0, math.pi / 2),
        (0.5, 5.0, math.pi / 4),
        (0.5, 5.0, math.pi / 2),
        (0.5, 10.0, math.pi / 4),
        (0.5, 10.0, math.pi / 2),
        (0.9, 5.0, math.pi / 4),
        (0.9, 10.0, math.pi / 2),
    ]

    results = []

    print("=" * 78)
    print("KERR_WEYL_ANALYTIC_VALIDATION")
    print("=" * 78)

    for a, r, theta in cases:
        result = validate_kerr_point(
            M=M,
            a=a,
            r=r,
            theta=theta,
        )

        results.append(result)

        print()
        print(
            f"M={M:.2f} a={a:.2f} "
            f"r={r:.2f} theta={theta:.8f}"
        )

        for key, value in result.items():
            print(f"{key:24s} = {value:+.12e}")

        if a == 0.0:
            reference = schwarzschild_weyl_squared(M, r)

            error = abs(
                result["numerical_C2"] - reference
            ) / abs(reference)

            print(
                f"{'schwarzschild_error':24s} = {error:.12e}"
            )

    errors = [item["relative_error"] for item in results]

    print()
    print("=" * 78)
    print(f"POINTS_TESTED             = {len(results)}")
    print(f"MAX_RELATIVE_ERROR        = {max(errors):.12e}")
    print(f"MEAN_RELATIVE_ERROR       = {np.mean(errors):.12e}")
    print("VALIDATION_COMPLETE")
    print("=" * 78)

    return results


def _self_test() -> None:
    """Vérifie les expressions analytiques de référence."""

    M = 1.0
    r = 5.0

    schwarzschild = schwarzschild_weyl_squared(M, r)
    kerr_zero_spin = analytic_kerr_weyl_squared(
        M=M,
        a=0.0,
        r=r,
        theta=math.pi / 3,
    )

    if not math.isclose(
        schwarzschild,
        kerr_zero_spin,
        rel_tol=1e-12,
        abs_tol=1e-14,
    ):
        raise AssertionError(
            "La limite de Schwarzschild n'est pas satisfaite."
        )

    equatorial = analytic_kerr_weyl_squared(
        M=M,
        a=0.5,
        r=r,
        theta=math.pi / 2,
    )

    expected = 48.0 * M**2 / r**6

    if not math.isclose(
        equatorial,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    ):
        raise AssertionError(
            "La limite équatoriale n'est pas satisfaite."
        )

    print("weyl_validation.py : self-test OK")


if __name__ == "__main__":
    _self_test()
    run_validation()
