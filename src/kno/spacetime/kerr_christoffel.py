
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_christoffel.py
===================

KERR_NEUTRON_OBSERVATORY
Module : symboles de Christoffel de la métrique de Kerr.

Responsabilité
--------------
Calcul numérique des symboles de Christoffel Γ^λ_{μν}
en coordonnées de Boyer-Lindquist.

Convention
----------
Signature : (-, +, +, +)
Coordonnées : x^μ = (t, r, θ, φ)
Unités : G = c = 1
Stockage : Gamma[lam, mu, nu] = Γ^lam_{mu nu}

Dépendance officielle
---------------------
kno.spacetime.kerr_metric

Méthode
-------
Les dérivées de la métrique covariante sont calculées
par différences finies centrées selon r et θ.

La métrique étant stationnaire et axisymétrique :
∂t g = ∂φ g = 0.

Limitation
----------
Le calcul reste numérique. Le choix de eps doit être
adapté à l'échelle du problème.

Les coordonnées de Boyer-Lindquist ne sont pas régularisées
à l'horizon. Le stencil radial doit rester strictement
à l'extérieur de l'horizon externe.

Les pôles θ=0 et θ=π sont exclus du calcul.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from kno.spacetime.kerr_metric import (
    KerrParameters,
    inverse_metric,
    metric,
    outer_horizon_radius,
)

FloatArray = NDArray[np.float64]


class ChristoffelError(ValueError):
    """Erreur lors du calcul des symboles de Christoffel."""


def _validate_params(params: KerrParameters) -> None:
    if not isinstance(params, KerrParameters):
        raise ChristoffelError(
            "params doit être une instance de KerrParameters, "
            f"reçu {type(params).__name__}."
        )


def _validate_scalar(value: float, name: str) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ChristoffelError(
            f"{name} doit être numérique, reçu {type(value).__name__}."
        )

    value = float(value)

    if not np.isfinite(value):
        raise ChristoffelError(
            f"{name} doit être fini, reçu {value}."
        )

    return value


def _validate_coordinates(
    r: float,
    theta: float,
) -> tuple[float, float]:
    r = _validate_scalar(r, "r")
    theta = _validate_scalar(theta, "theta")

    if r <= 0.0:
        raise ChristoffelError(
            f"r doit être strictement positif, reçu {r}."
        )

    if not 0.0 <= theta <= np.pi:
        raise ChristoffelError(
            f"theta doit appartenir à [0, π], reçu {theta}."
        )

    return r, theta


def _validate_eps(eps: float) -> float:
    eps = _validate_scalar(eps, "eps")

    if eps <= 0.0:
        raise ChristoffelError(
            f"eps doit être strictement positif, reçu {eps}."
        )

    if eps < 1e-12:
        raise ChristoffelError(
            f"eps={eps:g} est trop petit pour ce calcul."
        )

    if eps > 1e-3:
        raise ChristoffelError(
            f"eps={eps:g} est trop grand ; "
            "utiliser typiquement 1e-8 à 1e-5."
        )

    return eps


def _metric_at(
    r: float,
    theta: float,
    params: KerrParameters,
) -> FloatArray:
    try:
        g = np.asarray(
            metric(r, theta, params),
            dtype=np.float64,
        )
    except Exception as exc:
        raise ChristoffelError(
            f"Échec de l'évaluation de la métrique "
            f"en (r={r:.16g}, theta={theta:.16g}) : {exc}"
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
    try:
        g_inv = np.asarray(
            inverse_metric(r, theta, params),
            dtype=np.float64,
        )
    except Exception as exc:
        raise ChristoffelError(
            f"Échec de l'évaluation de l'inverse de la métrique "
            f"en (r={r:.16g}, theta={theta:.16g}) : {exc}"
        ) from exc

    if g_inv.shape != (4, 4):
        raise ChristoffelError(
            "L'inverse de la métrique doit avoir la forme (4,4), "
            f"reçu {g_inv.shape}."
        )

    if not np.all(np.isfinite(g_inv)):
        raise ChristoffelError(
            "L'inverse de la métrique contient des valeurs non finies."
        )

    return g_inv


def _validate_inverse(
    g: FloatArray,
    g_inv: FloatArray,
) -> None:
    identity = np.eye(4, dtype=np.float64)

    left = g_inv @ g
    right = g @ g_inv

    if not (
        np.allclose(left, identity, rtol=1e-9, atol=1e-10)
        and np.allclose(right, identity, rtol=1e-9, atol=1e-10)
    ):
        raise ChristoffelError(
            "L'inverse de la métrique ne satisfait pas "
            "simultanément g^(-1)g = I et gg^(-1) = I."
        )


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
    Calcule numériquement Γ^λ_{μν}.

    Retour
    ------
    Tableau de forme (4,4,4) :
        Gamma[lam, mu, nu] = Γ^lam_{mu nu}
    """
    _validate_params(params)

    r, theta = _validate_coordinates(r, theta)
    eps = _validate_eps(eps)

    t = _validate_scalar(t, "t")
    phi = _validate_scalar(phi, "phi")

    if not 0.0 < theta < np.pi:
        raise ChristoffelError(
            "La différence centrée nécessite 0 < theta < π."
        )

    # Le stencil radial doit rester strictement
    # à l'extérieur de l'horizon externe.
    r_plus = outer_horizon_radius(params)

    if r - eps <= r_plus:
        raise ChristoffelError(
            "Le stencil radial traverse ou atteint l'horizon externe : "
            f"r-eps={r-eps:.16g}, r_plus={r_plus:.16g}. "
            "Le calcul exige r-eps > r_plus."
        )

    # Le stencil angulaire doit rester dans le domaine ouvert.
    if theta - eps <= 0.0 or theta + eps >= np.pi:
        raise ChristoffelError(
            "Le stencil angulaire sort du domaine ouvert (0, π) : "
            "il faut theta-eps > 0 et theta+eps < π."
        )

    g = _metric_at(r, theta, params)
    g_inv = _inverse_metric_at(r, theta, params)

    _validate_inverse(g, g_inv)

    # dg[q, mu, nu] = ∂_q g_{mu nu}
    dg = np.zeros((4, 4, 4), dtype=np.float64)

    # Dérivée radiale.
    g_r_plus = _metric_at(r + eps, theta, params)
    g_r_minus = _metric_at(r - eps, theta, params)

    dg[1] = (g_r_plus - g_r_minus) / (2.0 * eps)

    # Dérivée angulaire.
    g_theta_plus = _metric_at(r, theta + eps, params)
    g_theta_minus = _metric_at(r, theta - eps, params)

    dg[2] = (g_theta_plus - g_theta_minus) / (2.0 * eps)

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

    if not np.all(np.isfinite(Gamma)):
        raise ChristoffelError(
            "Les symboles de Christoffel contiennent "
            "des valeurs non finies."
        )

    return Gamma


def christoffel_at_point(
    position: FloatArray,
    params: KerrParameters,
    *,
    eps: float = 1e-7,
) -> FloatArray:
    """
    Calcule les Christoffel à partir de :
        position = (t, r, theta, phi).
    """
    _validate_params(params)

    try:
        position = np.asarray(
            position,
            dtype=np.float64,
        )
    except (TypeError, ValueError) as exc:
        raise ChristoffelError(
            "position doit être un vecteur numérique."
        ) from exc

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
    Vérifie Γ^λ_{μν} = Γ^λ_{νμ}.
    """
    try:
        Gamma = np.asarray(
            Gamma,
            dtype=np.float64,
        )
    except (TypeError, ValueError) as exc:
        raise ChristoffelError(
            "Gamma doit être un tableau numérique."
        ) from exc

    if Gamma.shape != (4, 4, 4):
        raise ChristoffelError(
            f"Gamma doit avoir la forme (4,4,4), reçu {Gamma.shape}."
        )

    atol = _validate_scalar(atol, "atol")

    if atol < 0.0:
        raise ChristoffelError(
            f"atol doit être >= 0, reçu {atol}."
        )

    if not np.all(np.isfinite(Gamma)):
        return False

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
    Vérifications minimales.

    Pour a=0, la métrique de Kerr devient Schwarzschild.

    À r=10M et theta=π/2 :

        Γ^r_tt = M(r - 2M) / r^3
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
    assert verify_christoffel_symmetry(Gamma)

    expected = params.M * (r - 2.0 * params.M) / r**3

    assert np.isclose(
        Gamma[1, 0, 0],
        expected,
        rtol=1e-5,
        atol=1e-8,
    ), (
        f"Γ^r_tt incorrect : obtenu {Gamma[1, 0, 0]:.16e}, "
        f"attendu {expected:.16e}"
    )

    position = np.array(
        [0.0, r, theta, 0.0],
        dtype=np.float64,
    )

    Gamma_position = christoffel_at_point(
        position,
        params,
        eps=1e-7,
    )

    assert np.allclose(
        Gamma,
        Gamma_position,
        rtol=0.0,
        atol=1e-12,
    )

    for bad_r in (-1.0, 0.0):
        try:
            numerical_christoffel(
                bad_r,
                theta,
                params,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un rayon invalide a été accepté."
            )

    for bad_theta in (
        -0.1,
        np.pi + 0.1,
        0.0,
        np.pi,
    ):
        try:
            numerical_christoffel(
                r,
                bad_theta,
                params,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un angle invalide a été accepté."
            )

    for bad_eps in (
        0.0,
        -1e-7,
        1e-13,
        1e-2,
    ):
        try:
            numerical_christoffel(
                r,
                theta,
                params,
                eps=bad_eps,
            )
        except ChristoffelError:
            pass
        else:
            raise AssertionError(
                "Un pas eps invalide a été accepté."
            )

    Gamma_nan = np.zeros(
        (4, 4, 4),
        dtype=np.float64,
    )
    Gamma_nan[0, 0, 0] = np.nan

    assert not verify_christoffel_symmetry(Gamma_nan)

    # Vérification explicite du rejet d'un stencil
    # qui atteindrait ou traverserait l'horizon.
    r_plus = outer_horizon_radius(params)

    try:
        numerical_christoffel(
            r_plus + 0.5e-7,
            theta,
            params,
            eps=1e-7,
        )
    except ChristoffelError:
        pass
    else:
        raise AssertionError(
            "Un stencil traversant l'horizon a été accepté."
        )

    print("kerr_christoffel.py : self-test OK")


if __name__ == "__main__":
    _self_test()
