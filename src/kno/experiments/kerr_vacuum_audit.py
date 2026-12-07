
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_vacuum_audit.py

Audit numérique de la géométrie de Kerr.

Contrôles :
1. Résidu du tenseur de Ricci.
2. Scalaire de Ricci.
3. Contraction R_mu_nu R^mu_nu.
4. Invariant de Kretschmann.
5. Comparaison avec l'expression analytique de Kerr.
6. Vérification de la limite de Schwarzschild.

Convention :
    Signature métrique (-,+,+,+).

    R^a_bcd =
        d_c Gamma^a_db - d_d Gamma^a_cb
        + Gamma^a_ce Gamma^e_db
        - Gamma^a_de Gamma^e_cb

Les calculs numériques reposent sur des dérivées finies.
Les résidus doivent être interprétés en fonction de leur
convergence avec les pas numériques.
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
    ricci_tensor_from_riemann,
    ricci_scalar_from_riemann,
)


class KerrVacuumAuditError(RuntimeError):
    """Erreur pendant l'audit de la géométrie de Kerr."""


def analytic_kerr_kretschmann(
    M: float,
    a: float,
    r: float,
    theta: float,
) -> float:
    """
    Invariant analytique de Kretschmann pour Kerr.

    K = R_abcd R^abcd

    Pour Kerr dans le vide :
        K = C_abcd C^abcd

    Expression :
        48 M² (r⁶ - 15 a²r⁴c²
        + 15 a⁴r²c⁴ - a⁶c⁶) / Sigma⁶

    avec :
        Sigma = r² + a² cos²(theta)
    """

    values = (M, a, r, theta)

    if not all(math.isfinite(float(v)) for v in values):
        raise KerrVacuumAuditError(
            "Les paramètres doivent être finis."
        )

    if M <= 0.0:
        raise KerrVacuumAuditError("M doit être positif.")

    if abs(a) > M:
        raise KerrVacuumAuditError("|a| doit être inférieur ou égal à M.")

    if r <= 0.0:
        raise KerrVacuumAuditError("r doit être positif.")

    c = math.cos(theta)
    sigma = r**2 + a**2 * c**2

    numerator = (
        r**6
        - 15.0 * a**2 * r**4 * c**2
        + 15.0 * a**4 * r**2 * c**4
        - a**6 * c**6
    )

    return 48.0 * M**2 * numerator / sigma**6


def schwarzschild_kretschmann(
    M: float,
    r: float,
) -> float:
    """Limite de Schwarzschild : K = 48 M²/r⁶."""

    if M <= 0.0 or r <= 0.0:
        raise KerrVacuumAuditError(
            "M et r doivent être strictement positifs."
        )

    return 48.0 * M**2 / r**6


def evaluate_kerr_vacuum_point(
    M: float,
    a: float,
    r: float,
    theta: float,
    phi: float = 0.4,
    metric_step: float = 3e-5,
    christoffel_step: float = 1e-4,
) -> dict[str, float]:
    """
    Évalue les invariants et résidus en un point extérieur
    à l'horizon de Kerr.
    """

    if not all(
        math.isfinite(float(v))
        for v in (
            M, a, r, theta, phi,
            metric_step, christoffel_step,
        )
    ):
        raise KerrVacuumAuditError(
            "Les paramètres numériques doivent être finis."
        )

    if M <= 0.0 or abs(a) > M:
        raise KerrVacuumAuditError("Paramètres Kerr invalides.")

    if metric_step <= 0.0 or christoffel_step <= 0.0:
        raise KerrVacuumAuditError(
            "Les pas numériques doivent être positifs."
        )

    horizon = M + math.sqrt(M**2 - a**2)

    if r <= horizon:
        raise KerrVacuumAuditError(
            "Le point doit être extérieur à l'horizon."
        )

    if not 0.0 < theta < math.pi:
        raise KerrVacuumAuditError(
            "theta doit appartenir à ]0, pi[."
        )

    params = KerrParameters(M=M, a=a)
    metric = KerrMetric(params)

    g = metric.covariant(r, theta)
    g_inv = np.linalg.inv(g)

    point = np.array(
        [0.0, r, theta, phi],
        dtype=float,
    )

    metric_function = make_kerr_metric_function(metric)

    Rm = riemann_tensor(
        metric_function,
        point,
        metric_step=metric_step,
        christoffel_step=christoffel_step,
    )

    ricci = ricci_tensor_from_riemann(Rm)
    scalar_ricci = ricci_scalar_from_riemann(Rm)

    # Contraction R_mu_nu R^mu_nu.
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

    # Abaissement du premier indice :
    # R_abcd = g_ae R^e_bcd.
    R_cov = np.einsum(
        "ae,ebcd->abcd",
        g,
        Rm,
        optimize=True,
    )

    # Contraction complète :
    # K = R_abcd R^abcd.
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

    analytic = analytic_kerr_kretschmann(
        M=M,
        a=a,
        r=r,
        theta=theta,
    )

    relative_error = abs(
        kretschmann - analytic
    ) / max(abs(analytic), 1e-30)

    return {
        "ricci_tensor_norm": float(np.linalg.norm(ricci)),
        "ricci_scalar": float(scalar_ricci),
        "ricci_squared": ricci_squared,
        "kretschmann_numeric": kretschmann,
        "kretschmann_analytic": analytic,
        "kretschmann_relative_error": relative_error,
    }


def run_audit() -> list[dict[str, float]]:
    """Exécute l'audit sur plusieurs spins et positions."""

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

    print("=" * 80)
    print("KERR_VACUUM_AUDIT")
    print("=" * 80)

    for a, r, theta in cases:
        result = evaluate_kerr_vacuum_point(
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
            print(f"{key:32s} = {value:+.12e}")

        if a == 0.0:
            reference = schwarzschild_kretschmann(M, r)

            print(
                f"{'schwarzschild_reference':32s} "
                f"= {reference:+.12e}"
            )

    errors = [
        item["kretschmann_relative_error"]
        for item in results
    ]

    ricci_norms = [
        item["ricci_tensor_norm"]
        for item in results
    ]

    print()
    print("=" * 80)
    print(f"POINTS_TESTED              = {len(results)}")
    print(f"MAX_KRETSCHMANN_ERROR      = {max(errors):.12e}")
    print(f"MEAN_KRETSCHMANN_ERROR     = {np.mean(errors):.12e}")
    print(f"MAX_RICCI_TENSOR_NORM      = {max(ricci_norms):.12e}")
    print("AUDIT_COMPLETE")
    print("=" * 80)

    return results


def _self_test() -> None:
    """Tests analytiques des expressions de référence."""

    M = 1.0
    r = 5.0

    reference = schwarzschild_kretschmann(M, r)

    kerr_zero_spin = analytic_kerr_kretschmann(
        M=M,
        a=0.0,
        r=r,
        theta=math.pi / 4,
    )

    if not math.isclose(
        reference,
        kerr_zero_spin,
        rel_tol=1e-12,
        abs_tol=1e-14,
    ):
        raise AssertionError(
            "La limite de Schwarzschild n'est pas satisfaite."
        )

    equatorial = analytic_kerr_kretschmann(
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

    print("kerr_vacuum_audit.py : self-test OK")


if __name__ == "__main__":
    _self_test()
    run_audit()
