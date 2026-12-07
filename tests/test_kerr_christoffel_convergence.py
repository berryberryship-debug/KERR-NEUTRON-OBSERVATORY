
"""Comparaison de convergence des symboles de Christoffel de Kerr.

La référence est reconstruite à partir des dérivées analytiques
de la métrique covariante de Kerr.

Les résultats numériques sont comparés pour plusieurs valeurs de eps.
Ce module mesure les erreurs ; il ne présuppose pas le meilleur pas.
"""

import numpy as np
import pytest

from kno.spacetime.kerr_metric import KerrParameters, metric
from kno.spacetime.kerr_christoffel import numerical_christoffel


EPS_VALUES = (1e-4, 1e-5, 1e-6, 1e-7)

PARAMS = KerrParameters(M=1.0, a=0.5)

POINTS = (
    (2.2, np.pi / 3.0),
    (3.0, np.pi / 3.0),
    (10.0, np.pi / 3.0),
    (25.0, np.pi / 2.5),
)


def analytic_metric_derivatives(r, theta, params):
    """Calcule analytiquement les dérivées radiale et angulaire de g."""
    M = params.M
    a = params.a

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    sin2 = sin_theta**2
    sin4 = sin2**2

    sigma = r**2 + a**2 * cos_theta**2
    delta = r**2 - 2.0 * M * r + a**2

    sigma_r = 2.0 * r
    sigma_theta = -2.0 * a**2 * cos_theta * sin_theta
    delta_r = 2.0 * (r - M)

    A = 2.0 * M * r / sigma

    A_r = (
        2.0 * M / sigma
        - 2.0 * M * r * sigma_r / sigma**2
    )

    A_theta = (
        -2.0 * M * r * sigma_theta / sigma**2
    )

    dg = np.zeros((4, 4, 4), dtype=np.float64)

    # Dérivées radiales.
    dg_r = dg[1]
    dg_theta = dg[2]

    dg_r[0, 0] = A_r
    dg_theta[0, 0] = A_theta

    dg_r[1, 1] = (
        sigma_r * delta - sigma * delta_r
    ) / delta**2

    dg_theta[1, 1] = sigma_theta / delta

    dg_r[2, 2] = sigma_r
    dg_theta[2, 2] = sigma_theta

    dg_r[0, 3] = -a * sin2 * A_r
    dg_r[3, 0] = dg_r[0, 3]

    dg_theta[0, 3] = -a * (
        2.0 * sin_theta * cos_theta * A
        + sin2 * A_theta
    )
    dg_theta[3, 0] = dg_theta[0, 3]

    dg_r[3, 3] = (
        2.0 * r * sin2
        + a**2 * sin4 * A_r
    )

    dg_theta[3, 3] = (
        2.0 * (r**2 + a**2) * sin_theta * cos_theta
        + a**2 * (
            4.0 * sin_theta**3 * cos_theta * A
            + sin4 * A_theta
        )
    )

    return dg


def analytic_christoffel(r, theta, params):
    """Construit Gamma à partir des dérivées analytiques de la métrique."""
    g = metric(r, theta, params)
    g_inv = np.linalg.inv(g)

    dg = analytic_metric_derivatives(r, theta, params)

    Gamma = np.zeros((4, 4, 4), dtype=np.float64)

    for lam in range(4):
        for mu in range(4):
            for nu in range(mu, 4):
                value = 0.0

                for sigma in range(4):
                    value += g_inv[lam, sigma] * (
                        dg[mu, sigma, nu]
                        + dg[nu, sigma, mu]
                        - dg[sigma, mu, nu]
                    )

                value *= 0.5

                Gamma[lam, mu, nu] = value
                Gamma[lam, nu, mu] = value

    return Gamma


def relative_error(numerical, reference):
    """Erreur relative en norme de Frobenius."""
    denominator = np.linalg.norm(reference)

    if denominator == 0.0:
        return np.linalg.norm(numerical - reference)

    return np.linalg.norm(numerical - reference) / denominator


@pytest.mark.parametrize("r, theta", POINTS)
def test_christoffel_convergence_report(r, theta):
    """Compare plusieurs pas à la référence analytique."""

    reference = analytic_christoffel(r, theta, PARAMS)

    assert reference.shape == (4, 4, 4)
    assert np.all(np.isfinite(reference))

    print()
    print(f"Position : r={r:.6g}, theta={theta:.6g}")
    print("eps              erreur relative")

    errors = []

    for eps in EPS_VALUES:
        numerical = numerical_christoffel(
            r,
            theta,
            PARAMS,
            eps=eps,
        )

        assert numerical.shape == (4, 4, 4)
        assert np.all(np.isfinite(numerical))

        error = relative_error(numerical, reference)
        errors.append(error)

        print(f"{eps:<16.3e} {error:.12e}")

    assert np.all(np.isfinite(errors))


def test_analytic_reference_is_symmetric():
    """Vérifie la symétrie des deux indices inférieurs."""
    for r, theta in POINTS:
        Gamma = analytic_christoffel(r, theta, PARAMS)

        assert np.allclose(
            Gamma,
            np.swapaxes(Gamma, 1, 2),
            rtol=0.0,
            atol=1e-14,
        )
