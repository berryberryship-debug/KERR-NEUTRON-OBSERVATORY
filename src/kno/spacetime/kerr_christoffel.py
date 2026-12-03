#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_christoffel.py
===================

KERR_NEUTRON_OBSERVATORY
Module : symboles de Christoffel de la métrique de Kerr

Responsabilité
--------------
Fournir les symboles de Christoffel Γ^μ_αβ de la métrique de Kerr
en coordonnées de Boyer-Lindquist, à partir de l'interface officielle
définie dans spacetime.kerr.

Convention
----------
    signature          : (-, +, +, +)
    coordonnées        : x^μ = (t, r, θ, φ)
    unités             : G = c = 1
    forme du tenseur   : Gamma[mu, alpha, beta] = Γ^μ_αβ

Méthode
-------
Différences finies centrées appliquées à la métrique covariante,
suivies de la formule classique :

    Γ^λ_μν = ½ g^λσ ( ∂_μ g_σν + ∂_ν g_σμ − ∂_σ g_μν )

La symétrie Γ^λ_μν = Γ^λ_νμ est imposée numériquement.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from kno.spacetime.kerr import (
    KerrParameters,
    metric,
    inverse_metric,
    outer_horizon_radius,
)


FloatArray = NDArray[np.float64]


class ChristoffelError(ValueError):
    """Erreur lors du calcul des symboles de Christoffel."""


def _validate_coordinates(r: float, theta: float) -> None:
    if not isinstance(r, (int, float, np.floating)):
        raise ChristoffelError(f"r doit être un nombre, reçu {type(r).__name__}.")
    if not isinstance(theta, (int, float, np.floating)):
        raise ChristoffelError(f"theta doit être un nombre, reçu {type(theta).__name__}.")

    r = float(r)
    theta = float(theta)

    if not np.isfinite(r):
        raise ChristoffelError(f"r doit être fini (reçu {r}).")
    if r <= 0.0:
        raise ChristoffelError(f"r doit être strictement positif (reçu {r}).")
    if not np.isfinite(theta):
        raise ChristoffelError(f"theta doit être fini (reçu {theta}).")
    if not (0.0 <= theta <= np.pi):
        raise ChristoffelError(f"theta doit appartenir à [0, π] (reçu {theta}).")


def _validate_params(params: KerrParameters) -> None:
    if not isinstance(params, KerrParameters):
        raise ChristoffelError(
            f"params doit être une instance de KerrParameters, "
            f"reçu {type(params).__name__}."
        )


def _validate_eps(eps: float) -> float:
    if not isinstance(eps, (int, float, np.floating)):
        raise ChristoffelError(f"eps doit être un nombre, reçu {type(eps).__name__}.")
    eps = float(eps)
    if not np.isfinite(eps):
        raise ChristoffelError(f"eps doit être fini (reçu {eps}).")
    if eps <= 0.0:
        raise ChristoffelError(f"eps doit être strictement positif (reçu {eps}).")
    if eps > 1e-3:
        raise ChristoffelError(
            f"eps = {eps} est trop grand (recommandé : 1e-8 ≤ eps ≤ 1e-5)."
        )
    if eps < 1e-12:
        raise ChristoffelError(
            f"eps = {eps} est trop petit (bruit numérique)."
        )
    return eps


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
    Calcule Γ^μ_αβ au point (r, θ).

    Returns
    -------
    Gamma : ndarray, shape (4, 4, 4)
    """
    _validate_params(params)
    _validate_coordinates(r, theta)
    eps = _validate_eps(eps)

    r = float(r)
    theta = float(theta)
    t = float(t)
    phi = float(phi)

    x0 = np.array([t, r, theta, phi], dtype=float)

    try:
        g = metric(r, theta, params)
        g_inv = inverse_metric(r, theta, params)
    except ZeroDivisionError as exc:
        raise ChristoffelError(
            f"Métrique singulière en r={r:.8g}, theta={theta:.8g} : {exc}"
        ) from exc
    except Exception as exc:
        raise ChristoffelError(
            f"Erreur lors de l'évaluation de la métrique : {exc}"
        ) from exc

    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(g_inv)):
        raise ChristoffelError("Métrique ou inverse non finie.")

    dg = np.zeros((4, 4, 4), dtype=float)

    for sigma in range(4):
        if sigma in (0, 3):  # indépendance en t et φ
            continue

        x_plus = x0.copy()
        x_minus = x0.copy()
        x_plus[sigma] += eps
        x_minus[sigma] -= eps

        if x_plus[1] <= 0.0 or x_minus[1] <= 0.0:
            raise ChristoffelError(
                f"Le pas eps={eps} fait sortir r du domaine positif."
            )

        try:
            g_plus = metric(float(x_plus[1]), float(x_plus[2]), params)
            g_minus = metric(float(x_minus[1]), float(x_minus[2]), params)
        except (ZeroDivisionError, ValueError) as exc:
            raise ChristoffelError(
                f"Impossible d'évaluer la métrique au voisinage : {exc}"
            ) from exc

        dg[sigma] = (g_plus - g_minus) / (2.0 * eps)

    Gamma = np.zeros((4, 4, 4), dtype=float)

    for lam in range(4):
        for mu in range(4):
            for nu in range(mu, 4):
                s = 0.0
                for sigma in range(4):
                    s += g_inv[lam, sigma] * (
                        dg[mu, sigma, nu]
                        + dg[nu, sigma, mu]
                        - dg[sigma, mu, nu]
                    )
                val = 0.5 * s
                Gamma[lam, mu, nu] = val
                Gamma[lam, nu, mu] = val

    if not np.all(np.isfinite(Gamma)):
        raise ChristoffelError("Christoffel non finis.")

    return Gamma


def christoffel_at_point(
    position: FloatArray,
    params: KerrParameters,
    *,
    eps: float = 1e-7,
) -> FloatArray:
    position = np.asarray(position, dtype=float)
    if position.shape != (4,):
        raise ChristoffelError(f"position shape (4,) attendue, reçu {position.shape}.")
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
    if Gamma.shape != (4, 4, 4):
        raise ChristoffelError(f"Gamma shape (4,4,4) attendue, reçu {Gamma.shape}.")
    return bool(np.allclose(Gamma, np.swapaxes(Gamma, 1, 2), atol=atol, rtol=0.0))


def _self_test() -> None:
    params = KerrParameters(M=1.0, a=0.0)
    Gamma = numerical_christoffel(10.0, np.pi / 2.0, params)
    assert Gamma.shape == (4, 4, 4)
    assert verify_christoffel_symmetry(Gamma)

    expected = params.M * (10.0 - 2.0 * params.M) / (10.0 ** 3)
    assert np.isclose(Gamma[1, 0, 0], expected, rtol=1e-5, atol=1e-7)

    # Erreurs
    for bad in [(-1.0, np.pi/2), (10.0, -0.1)]:
        try:
            numerical_christoffel(*bad, params)
            raise AssertionError("Aurait dû lever ChristoffelError")
        except ChristoffelError:
            pass

    print("kerr_christoffel.py : self-test OK")


if __name__ == "__main__":
    _self_test()
