#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_christoffel.py
===================

KERR_NEUTRON_OBSERVATORY
Module : symboles de Christoffel de la métrique de Kerr.

Responsabilité
--------------
Calculer numériquement les symboles de Christoffel

    Γ^λ_{μν}

de la métrique de Kerr en coordonnées de Boyer-Lindquist,
à partir de l'interface officielle de ``spacetime.kerr``.

Convention
----------
    signature      : (-, +, +, +)
    coordonnées    : x^μ = (t, r, θ, φ)
    unités         : G = c = 1
    convention     : Gamma[lam, mu, nu] = Γ^lam_{mu nu}

Méthode
-------
Les dérivées partielles de la métrique covariante sont obtenues
par différences finies centrées :

    ∂_q g_{μν}
        ≈ [g_{μν}(q + eps) - g_{μν}(q - eps)] / (2 eps)

puis

    Γ^λ_{μν}
      = 1/2 g^{λσ}
        (∂_μ g_{σν}
         + ∂_ν g_{σμ}
         - ∂_σ g_{μν})

La métrique de Kerr est stationnaire et axisymétrique :
les dérivées selon t et φ sont donc nulles.

Limitation
----------
Le calcul est numérique. ``eps`` doit donc être choisi dans une
zone où l'erreur de troncature et l'erreur d'arrondi restent
compatibles. La valeur par défaut est adaptée à l'échelle usuelle
du projet mais ne constitue pas une garantie universelle de
convergence.

Les coordonnées proches de l'horizon doivent être utilisées avec
prudence : ce module ne régularise pas les singularités de
coordonnées de Boyer-Lindquist.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from kno.spacetime.kerr import (
    KerrParameters,
    inverse_metric,
    metric,
)


FloatArray = NDArray[np.float64]


class ChristoffelError(ValueError):
    """Erreur lors du calcul des symboles de Christoffel."""


def _validate_params(params: KerrParameters) -> None:
    """Vérifie le type du paramètre de Kerr."""
    if not isinstance(params, KerrParameters):
        raise ChristoffelError(
            "params doit être une instance de KerrParameters, "
            f"reçu {type(params).__name__}."
        )


def _validate_coordinates(r: float, theta: float) -> tuple[float, float]:
    """Valide et normalise les coordonnées r et θ."""
    if not isinstance(r, (int, float, np.integer, np.floating)):
        raise ChristoffelError(
            f"r doit être numérique, reçu {type(r).__name__}."
        )

    if not isinstance(theta, (int, float, np.integer, np.floating)):
        raise ChristoffelError(
            f"theta doit être numérique, reçu {type(theta).__name__}."
        )

    r = float(r)
    theta = float(theta)

    if not np.isfinite(r):
        raise ChristoffelError(f"r doit être fini, reçu {r}.")

    if r <= 0.0:
        raise ChristoffelError(
            f"r doit être strictement positif, reçu {r}."
        )

    if not np.isfinite(theta):
        raise ChristoffelError(f"theta doit être fini, reçu {theta}.")

    if not (0.0 <= theta <= np.pi):
        raise ChristoffelError(
            f"theta doit appartenir à [0, π], reçu {theta}."
        )

    return r, theta


def _validate_eps(eps: float) -> float:
    """
    Valide le pas de différence finie.

    Les bornes empêchent les choix manifestement incompatibles
    avec un calcul numérique en double précision.
    """
    if not isinstance(eps, (int, float, np.integer, np.floating)):
        raise ChristoffelError(
            f"eps doit être numérique, reçu {type(eps).__name__}."
        )

    eps = float(eps)

    if not np.isfinite(eps):
        raise ChristoffelError(f"eps doit être fini, reçu {eps}.")

    if eps <= 0.0:
        raise ChristoffelError(
            f"eps doit être strictement positif, reçu {eps}."
        )

    if eps < 1e-12:
        raise ChristoffelError(
            f"eps={eps:g} est trop petit pour ce calcul en double précision."
        )

    if eps > 1e-3:
        raise ChristoffelError(
            f"eps={eps:g} est trop grand ; utiliser typiquement "
            "1e-8 ≤ eps ≤ 1e-5."
        )

    return eps


def _metric_at(
    r: float,
    theta: float,
    params: KerrParameters,
) -> FloatArray:
    """Évalue la métrique et vérifie sa validité numérique."""
    try:
        g = np.asarray(metric(r, theta, params), dtype=float)
    except Exception as exc:
        raise ChristoffelError(
            f"Impossible d'évaluer la métrique en "
            f"(r={r:.16g}, theta={theta:.16g}) : {exc}"
        ) from exc

    if g.shape != (4, 4):
        raise ChristoffelError(
            f"La métrique doit avoir la forme (4,4), reçu {g.shape}."
        )

    if not np.all(np.isfinite(g)):
        raise ChristoffelError(
            f"Métrique non finie en (r={r:.16g}, theta={theta:.16g})."
        )

    return g


def _inverse_metric_at(
    r: float,
    theta: float,
    params: KerrParameters,
) -> FloatArray:
    """Évalue l'inverse de la métrique et vérifie sa validité."""
    try:
        g_inv = np.asarray(
            inverse_metric(r, theta, params),
            dtype=float,
        )
    except Exception as exc:
        raise ChristoffelError(
            f"Impossible d'évaluer l'inverse de la métrique en "
            f"(r={r:.16g}, theta={theta:.16g}) : {exc}"
        ) from exc

    if g_inv.shape != (4, 4):
        raise ChristoffelError(
            f"L'inverse de la métrique doit avoir la forme (4,4), "
            f"reçu {g_inv.shape}."
        )

    if not np.all(np.isfinite(g_inv)):
        raise ChristoffelError(
            "Inverse de la métrique non fini."
        )

    return g_inv


def numerical_christoffel(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    eps: float = 1e-7,
    t: float = 0.0,
    phi: float = 0.0,
) -> FloatArray:
    """
    Calcule numériquement les symboles de Christoffel Γ^λ_{μν}.

    Parameters
    ----------
    r, theta :
        Coordonnées de Boyer-Lindquist.
    params :
        Paramètres de Kerr.
    eps :
        Pas de différence finie pour les coordonnées r et θ.
    t, phi :
        Coordonnées temporelle et azimutale du point.
        Elles n'interviennent pas dans la métrique stationnaire
        et axisymétrique, mais sont conservées dans l'interface
        pour représenter explicitement le point complet.

    Returns
    -------
    Gamma :
        Tableau ``(4, 4, 4)`` tel que

            Gamma[lam, mu, nu] = Γ^lam_{mu nu}

    Raises
    ------
    ChristoffelError
        Si les paramètres, coordonnées ou évaluations numériques
        sont invalides.
    """
    _validate_params(params)
    r, theta = _validate_coordinates(r, theta)
    eps = _validate_eps(eps)

    t = float(t)
    phi = float(phi)

    if not np.isfinite(t):
        raise ChristoffelError(f"t doit être fini, reçu {t}.")

    if not np.isfinite(phi):
        raise ChristoffelError(f"phi doit être fini, reçu {phi}.")

    g = _metric_at(r, theta, params)
    g_inv = _inverse_metric_at(r, theta, params)

    # Vérification élémentaire de l'inversion.
    identity = g_inv @ g
    if not np.allclose(identity, np.eye(4), rtol=1e-9, atol=1e-10):
        raise ChristoffelError(
            "L'inverse de la métrique ne satisfait pas "
            "numériquement g^(-1) g = I."
        )

    # dg[q, mu, nu] = ∂_q g_{mu nu}
    dg = np.zeros((4, 4, 4), dtype=float)

    # La métrique de Kerr ne dépend ni de t ni de phi.
    # Seules r (indice 1) et theta (indice 2) nécessitent
    # une différence finie.
    for q in (1, 2):
        x_plus = [r, theta]
        x_minus = [r, theta]

        if q == 1:
            r_plus = r + eps
            r_minus = r - eps

            if r_minus <= 0.0:
                raise ChristoffelError(
                    f"eps={eps:g} fait sortir le point r-eps "
                    f"du domaine r>0."
                )

            g_plus = _metric_at(r_plus, theta, params)
            g_minus = _metric_at(r_minus, theta, params)

        else:
            theta_plus = theta + eps
            theta_minus = theta - eps

            # Les pôles θ=0 et θ=π nécessitent une attention
            # particulière : la différence centrée sort du domaine
            # conventionnel [0, π].
            if not (0.0 < theta < np.pi):
                raise ChristoffelError(
                    "Le calcul par différence centrée nécessite "
                    "0 < theta < π."
                )

            g_plus = _metric_at(r, theta_plus, params)
            g_minus = _metric_at(r, theta_minus, params)

        dg[q] = (g_plus - g_minus) / (2.0 * eps)

    Gamma = np.zeros((4, 4, 4), dtype=float)

    # Γ^λ_{μν}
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

    if not np.all(np.isfinite(Gamma)):
        raise ChristoffelError(
            "Les symboles de Christoffel contiennent des valeurs non finies."
        )

    return Gamma


def christoffel_at_point(
    position: FloatArray,
    params: KerrParameters,
    *,
    eps: float = 1e-7,
) -> FloatArray:
    """
    Calcule les Christoffel à partir d'un vecteur

        position = (t, r, theta, phi).
    """
    position = np.asarray(position, dtype=float)

    if position.shape != (4,):
        raise ChristoffelError(
            f"position doit avoir la forme (4,), reçu {position.shape}."
        )

    if not np.all(np.isfinite(position)):
        raise ChristoffelError(
            "position contient au moins une valeur non finie."
        )

    return numerical_christoffel(
        r=float(position[1]),
        theta=float(position[2]),
        params=params,
        eps=eps,
        t=float(position[0]),
        phi=float(position[3]),
    )


def verify_christoffel_symmetry(
    Gamma: FloatArray,
    *,
    atol: float = 1e-10,
) -> bool:
    """
    Vérifie la symétrie

        Γ^λ_{μν} = Γ^λ_{νμ}.
    """
    Gamma = np.asarray(Gamma, dtype=float)

    if Gamma.shape != (4, 4, 4):
        raise ChristoffelError(
            f"Gamma doit avoir la forme (4,4,4), reçu {Gamma.shape}."
        )

    if not np.isfinite(atol) or atol < 0.0:
        raise ChristoffelError(
            f"atol doit être fini et >= 0, reçu {atol}."
        )

    return bool(
        np.allclose(
            Gamma,
            np.swapaxes(Gamma, 1, 2),
            rtol=0.0,
            atol=atol,
        )
    )


def _self_test() -> None:
    """
    Tests minimaux du module.

    Le cas a=0 doit retrouver Schwarzschild.
    À r=10M et θ=π/2 :

        Γ^r_tt = M (r - 2M) / r^3

    dans les conventions utilisées ici.
    """
    params = KerrParameters(M=1.0, a=0.0)

    r = 10.0
    theta = np.pi / 2.0

    Gamma = numerical_christoffel(
        r,
        theta,
        params,
        eps=1e-7,
    )

    assert Gamma.shape == (4, 4, 4)
    assert np.all(np.isfinite(Gamma))

    assert verify_christoffel_symmetry(
        Gamma,
        atol=1e-10,
    )

    expected_gamma_r_tt = (
        params.M * (r - 2.0 * params.M) / r**3
    )

    assert np.isclose(
        Gamma[1, 0, 0],
        expected_gamma_r_tt,
        rtol=1e-5,
        atol=1e-8,
    ), (
        f"Γ^r_tt incorrect : obtenu {Gamma[1, 0, 0]:.16e}, "
        f"attendu {expected_gamma_r_tt:.16e}"
    )

    # Vérification de l'interface position complète.
    position = np.array(
        [0.0, r, theta, 0.0],
        dtype=float,
    )

    Gamma_from_position = christoffel_at_point(
        position,
        params,
        eps=1e-7,
    )

    assert np.allclose(
        Gamma,
        Gamma_from_position,
        rtol=0.0,
        atol=1e-12,
    )

    # Domaine radial invalide.
    for bad_r, bad_theta in (
        (-1.0, np.pi / 2.0),
        (0.0, np.pi / 2.0),
    ):
        try:
            numerical_christoffel(
                bad_r,
                bad_theta,
                params,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un r invalide aurait dû lever ChristoffelError."
            )

    # Domaine angulaire invalide.
    for bad_theta in (-0.1, np.pi + 0.1):
        try:
            numerical_christoffel(
                10.0,
                bad_theta,
                params,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un theta invalide aurait dû lever ChristoffelError."
            )

    # Les pôles ne sont pas acceptés par la différence centrée.
    for pole in (0.0, np.pi):
        try:
            numerical_christoffel(
                10.0,
                pole,
                params,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un pôle aurait dû lever ChristoffelError."
            )

    # eps invalide.
    for bad_eps in (0.0, -1e-7, 1e-13, 1e-2):
        try:
            numerical_christoffel(
                10.0,
                np.pi / 2.0,
                params,
                eps=bad_eps,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                f"eps={bad_eps} aurait dû lever ChristoffelError."
            )

    print("kerr_christoffel.py : self-test OK")


if __name__ == "__main__":
    _self_test()
