#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
riemann_tensor.py
=================

KERR_NEUTRON_OBSERVATORY
Module : tenseur de Riemann

Responsabilité
--------------
Calculer numériquement les objets géométriques nécessaires à la
construction du tenseur de Riemann à partir d'une métrique covariante
g_{mu nu}(x).

Convention
----------
Coordonnées :

    x^mu = (t, r, theta, phi)

Signature :

    (-, +, +, +)

Le tenseur de Riemann est défini ici par :

    R^rho_{ sigma mu nu }
        =
        d_mu Gamma^rho_{nu sigma}
        - d_nu Gamma^rho_{mu sigma}
        + Gamma^rho_{mu lambda} Gamma^lambda_{nu sigma}
        - Gamma^rho_{nu lambda} Gamma^lambda_{mu sigma}

où :

    Gamma^rho_{mu nu}
        =
        1/2 g^{rho lambda}
        (
            d_mu g_{lambda nu}
            + d_nu g_{lambda mu}
            - d_lambda g_{mu nu}
        )

La dérivation des composantes métriques est effectuée par
différences finies centrées.

Important
---------
Ce module fournit une méthode NUMÉRIQUE générale.

Il ne remplace pas une expression analytique exacte du tenseur
de Riemann de Kerr.

Les dérivées numériques deviennent particulièrement délicates :
    - près de la singularité Sigma = 0 ;
    - lorsque la métrique devient mal conditionnée ;
    - avec un pas de dérivation mal choisi.

Le module expose donc explicitement le pas numérique utilisé.

Ce module ne calcule pas directement :
    - les équations géodésiques ;
    - les invariants analytiques de Kerr ;
    - les ondes gravitationnelles ;
    - une métrique perturbée physiquement déterminée.

Il peut cependant accepter une fonction métrique générale,
ce qui permettra ultérieurement de l'utiliser avec
PerturbedKerrMetric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

METRIC_DIMENSION = 4

MetricFunction = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_metric_matrix(
    metric: np.ndarray,
) -> np.ndarray:
    """
    Valide une matrice métrique covariante 4 x 4.
    """
    try:
        g = np.asarray(
            metric,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "La métrique doit être convertible en tableau NumPy."
        ) from exc

    if g.shape != (
        METRIC_DIMENSION,
        METRIC_DIMENSION,
    ):
        raise ValueError(
            "La métrique doit avoir la forme (4, 4)."
        )

    if not np.all(np.isfinite(g)):
        raise ValueError(
            "La métrique contient des valeurs non finies."
        )

    if not np.allclose(
        g,
        g.T,
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError(
            "La métrique covariante doit être symétrique."
        )

    return np.array(
        g,
        dtype=float,
        copy=True,
    )


def validate_point(
    x: np.ndarray,
) -> np.ndarray:
    """
    Valide un point x^mu de dimension 4.
    """
    try:
        point = np.asarray(
            x,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Le point doit être convertible en tableau NumPy."
        ) from exc

    if point.shape != (METRIC_DIMENSION,):
        raise ValueError(
            "Un point doit avoir la forme (4,)."
        )

    if not np.all(np.isfinite(point)):
        raise ValueError(
            "Le point contient des valeurs non finies."
        )

    return np.array(
        point,
        dtype=float,
        copy=True,
    )


# ---------------------------------------------------------------------------
# Différences finies
# ---------------------------------------------------------------------------

def default_step(
    coordinate_value: float,
    *,
    relative_step: float = 1e-5,
    minimum_step: float = 1e-7,
) -> float:
    """
    Détermine un pas numérique relatif à une coordonnée.

    h = max(relative_step * max(1, |x|), minimum_step)

    Le pas ne prétend pas être optimal pour toutes les métriques.
    """
    if not np.isfinite(coordinate_value):
        raise ValueError(
            "La coordonnée doit être finie."
        )

    return max(
        relative_step * max(
            1.0,
            abs(float(coordinate_value)),
        ),
        minimum_step,
    )


def metric_derivative(
    metric_function: MetricFunction,
    x: np.ndarray,
    coordinate: int,
    *,
    step: float | None = None,
) -> np.ndarray:
    """
    Calcule :

        partial_coordinate g_{mu nu}

    par différence finie centrée :

        [g(x+h) - g(x-h)] / (2h)

    Parameters
    ----------
    metric_function:
        Fonction retournant g_{mu nu}(x).

    x:
        Point de dimension 4.

    coordinate:
        Indice de la coordonnée différenciée.

    step:
        Pas absolu. Si None, un pas adaptatif est utilisé.
    """
    point = validate_point(x)

    if not 0 <= coordinate < METRIC_DIMENSION:
        raise IndexError(
            "L'indice de coordonnée doit être compris entre 0 et 3."
        )

    h = (
        default_step(point[coordinate])
        if step is None
        else float(step)
    )

    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(
            "Le pas de dérivation doit être strictement positif "
            "et fini."
        )

    x_plus = point.copy()
    x_minus = point.copy()

    x_plus[coordinate] += h
    x_minus[coordinate] -= h

    g_plus = validate_metric_matrix(
        metric_function(x_plus)
    )

    g_minus = validate_metric_matrix(
        metric_function(x_minus)
    )

    derivative = (
        g_plus - g_minus
    ) / (2.0 * h)

    if not np.all(np.isfinite(derivative)):
        raise ValueError(
            "La dérivée numérique de la métrique contient "
            "des valeurs non finies."
        )

    return derivative


def metric_first_derivatives(
    metric_function: MetricFunction,
    x: np.ndarray,
    *,
    step: float | None = None,
) -> np.ndarray:
    """
    Retourne toutes les premières dérivées :

        dg[i, mu, nu] = partial_i g_{mu nu}

    Forme :

        (4, 4, 4)
    """
    derivatives = np.empty(
        (
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
        ),
        dtype=float,
    )

    for i in range(METRIC_DIMENSION):
        derivatives[i] = metric_derivative(
            metric_function,
            x,
            i,
            step=step,
        )

    return derivatives


# ---------------------------------------------------------------------------
# Connexion de Levi-Civita
# ---------------------------------------------------------------------------

def christoffel_symbols(
    metric_function: MetricFunction,
    x: np.ndarray,
    *,
    step: float | None = None,
) -> np.ndarray:
    """
    Calcule :

        Gamma^rho_{mu nu}

    à partir de la métrique et de ses premières dérivées.

    Retour :

        Gamma[rho, mu, nu]

    de forme :

        (4, 4, 4)
    """
    point = validate_point(x)

    g = validate_metric_matrix(
        metric_function(point)
    )

    g_inv = np.linalg.inv(g)

    dg = metric_first_derivatives(
        metric_function,
        point,
        step=step,
    )

    gamma = np.zeros(
        (
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
        ),
        dtype=float,
    )

    for rho in range(METRIC_DIMENSION):
        for mu in range(METRIC_DIMENSION):
            for nu in range(METRIC_DIMENSION):

                value = 0.0

                for lam in range(METRIC_DIMENSION):
                    value += g_inv[rho, lam] * (
                        dg[mu, lam, nu]
                        + dg[nu, lam, mu]
                        - dg[lam, mu, nu]
                    )

                gamma[rho, mu, nu] = 0.5 * value

    return gamma


def verify_christoffel_symmetry(
    gamma: np.ndarray,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-8,
) -> bool:
    """
    Vérifie la symétrie :

        Gamma^rho_{mu nu}
        =
        Gamma^rho_{nu mu}

    pour une connexion de Levi-Civita.
    """
    gamma = np.asarray(
        gamma,
        dtype=float,
    )

    if gamma.shape != (
        METRIC_DIMENSION,
        METRIC_DIMENSION,
        METRIC_DIMENSION,
    ):
        raise ValueError(
            "Le tenseur de Christoffel doit avoir la forme (4,4,4)."
        )

    return np.allclose(
        gamma,
        np.swapaxes(gamma, 1, 2),
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------------------------
# Dérivée numérique de Christoffel
# ---------------------------------------------------------------------------

def christoffel_derivative(
    metric_function: MetricFunction,
    x: np.ndarray,
    derivative_coordinate: int,
    *,
    metric_step: float | None = None,
    christoffel_step: float | None = None,
) -> np.ndarray:
    """
    Calcule :

        partial_i Gamma^rho_{mu nu}

    par différence finie centrée.

    Le calcul nécessite donc plusieurs évaluations
    de la connexion.
    """
    point = validate_point(x)

    if not 0 <= derivative_coordinate < METRIC_DIMENSION:
        raise IndexError(
            "L'indice de dérivation doit être compris entre 0 et 3."
        )

    h = (
        default_step(point[derivative_coordinate])
        if christoffel_step is None
        else float(christoffel_step)
    )

    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(
            "Le pas de Christoffel doit être strictement positif."
        )

    x_plus = point.copy()
    x_minus = point.copy()

    x_plus[derivative_coordinate] += h
    x_minus[derivative_coordinate] -= h

    gamma_plus = christoffel_symbols(
        metric_function,
        x_plus,
        step=metric_step,
    )

    gamma_minus = christoffel_symbols(
        metric_function,
        x_minus,
        step=metric_step,
    )

    return (
        gamma_plus - gamma_minus
    ) / (2.0 * h)


# ---------------------------------------------------------------------------
# Tenseur de Riemann
# ---------------------------------------------------------------------------

def riemann_tensor(
    metric_function: MetricFunction,
    x: np.ndarray,
    *,
    metric_step: float | None = None,
    christoffel_step: float | None = None,
) -> np.ndarray:
    """
    Calcule le tenseur :

        R^rho_{ sigma mu nu }

    avec :

        R^rho_{ sigma mu nu }
            =
            partial_mu Gamma^rho_{nu sigma}
            - partial_nu Gamma^rho_{mu sigma}
            + Gamma^rho_{mu lambda}
              Gamma^lambda_{nu sigma}
            - Gamma^rho_{nu lambda}
              Gamma^lambda_{mu sigma}

    Retour :

        R[rho, sigma, mu, nu]

    de forme :

        (4, 4, 4, 4)

    Le tenseur retourné est le tenseur de Riemann avec
    le premier indice contravariant.
    """
    point = validate_point(x)

    gamma = christoffel_symbols(
        metric_function,
        point,
        step=metric_step,
    )

    dgamma = np.empty(
        (
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
        ),
        dtype=float,
    )

    for mu in range(METRIC_DIMENSION):
        dgamma[mu] = christoffel_derivative(
            metric_function,
            point,
            mu,
            metric_step=metric_step,
            christoffel_step=christoffel_step,
        )

    Riemann = np.zeros(
        (
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
            METRIC_DIMENSION,
        ),
        dtype=float,
    )

    for rho in range(METRIC_DIMENSION):
        for sigma in range(METRIC_DIMENSION):
            for mu in range(METRIC_DIMENSION):
                for nu in range(METRIC_DIMENSION):

                    derivative_term = (
                        dgamma[mu, rho, nu, sigma]
                        - dgamma[nu, rho, mu, sigma]
                    )

                    connection_term = 0.0

                    for lam in range(METRIC_DIMENSION):
                        connection_term += (
                            gamma[rho, mu, lam]
                            * gamma[lam, nu, sigma]
                            - gamma[rho, nu, lam]
                            * gamma[lam, mu, sigma]
                        )

                    Riemann[
                        rho,
                        sigma,
                        mu,
                        nu,
                    ] = (
                        derivative_term
                        + connection_term
                    )

    if not np.all(np.isfinite(Riemann)):
        raise ValueError(
            "Le tenseur de Riemann contient des valeurs non finies."
        )

    return Riemann


# ---------------------------------------------------------------------------
# Abaissement du premier indice
# ---------------------------------------------------------------------------

def lower_first_riemann_index(
    metric_function: MetricFunction,
    x: np.ndarray,
    riemann: np.ndarray | None = None,
    *,
    metric_step: float | None = None,
    christoffel_step: float | None = None,
) -> np.ndarray:
    """
    Abaisse le premier indice :

        R_{rho sigma mu nu}
            =
            g_{rho lambda}
            R^lambda_{ sigma mu nu}

    Retour :

        R_lower[rho, sigma, mu, nu]
    """
    point = validate_point(x)

    g = validate_metric_matrix(
        metric_function(point)
    )

    if riemann is None:
        riemann = riemann_tensor(
            metric_function,
            point,
            metric_step=metric_step,
            christoffel_step=christoffel_step,
        )

    R = np.asarray(
        riemann,
        dtype=float,
    )

    expected_shape = (
        METRIC_DIMENSION,
        METRIC_DIMENSION,
        METRIC_DIMENSION,
        METRIC_DIMENSION,
    )

    if R.shape != expected_shape:
        raise ValueError(
            "Le tenseur de Riemann doit avoir la forme (4,4,4,4)."
        )

    lowered = np.einsum(
        "rl,lsmn->rsmn",
        g,
        R,
    )

    return lowered


# ---------------------------------------------------------------------------
# Contractions
# ---------------------------------------------------------------------------

def ricci_tensor_from_riemann(
    riemann: np.ndarray,
) -> np.ndarray:
    """
    Construit le tenseur de Ricci par contraction :

        R_{sigma nu}
            =
            R^rho_{ sigma rho nu}
    """
    R = np.asarray(
        riemann,
        dtype=float,
    )

    expected_shape = (
        METRIC_DIMENSION,
        METRIC_DIMENSION,
        METRIC_DIMENSION,
        METRIC_DIMENSION,
    )

    if R.shape != expected_shape:
        raise ValueError(
            "Le tenseur de Riemann doit avoir la forme (4,4,4,4)."
        )

    return np.einsum(
        "rsrn->sn",
        R,
    )


def ricci_scalar_from_riemann(
    metric_function: MetricFunction,
    x: np.ndarray,
    riemann: np.ndarray | None = None,
    *,
    metric_step: float | None = None,
    christoffel_step: float | None = None,
) -> float:
    """
    Calcule :

        R = g^{mu nu} R_{mu nu}
    """
    point = validate_point(x)

    g = validate_metric_matrix(
        metric_function(point)
    )

    g_inv = np.linalg.inv(g)

    if riemann is None:
        riemann = riemann_tensor(
            metric_function,
            point,
            metric_step=metric_step,
            christoffel_step=christoffel_step,
        )

    ricci = ricci_tensor_from_riemann(
        riemann
    )

    scalar = np.einsum(
        "mn,mn",
        g_inv,
        ricci,
    )

    return float(scalar)


def kretschmann_from_riemann(
    metric_function: MetricFunction,
    x: np.ndarray,
    riemann: np.ndarray | None = None,
    *,
    metric_step: float | None = None,
    christoffel_step: float | None = None,
) -> float:
    """
    Calcule numériquement :

        K =
        R_{abcd} R^{abcd}

    à partir du tenseur de Riemann.

    Le tenseur est d'abord abaissé :

        R_{abcd}

    puis les quatre indices sont relevés par contraction
    avec quatre métriques inverses.
    """
    point = validate_point(x)

    g = validate_metric_matrix(
        metric_function(point)
    )

    g_inv = np.linalg.inv(g)

    R_lower = lower_first_riemann_index(
        metric_function,
        point,
        riemann=riemann,
        metric_step=metric_step,
        christoffel_step=christoffel_step,
    )

    raised = np.einsum(
        "ae,bf,cg,dh,efgh->abcd",
        g_inv,
        g_inv,
        g_inv,
        g_inv,
        R_lower,
    )

    scalar = np.einsum(
        "abcd,abcd",
        R_lower,
        raised,
    )

    return float(scalar)


# ---------------------------------------------------------------------------
# Vérifications des symétries
# ---------------------------------------------------------------------------

def verify_antisymmetry_last_pair(
    riemann: np.ndarray,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> bool:
    """
    Vérifie :

        R^rho_{ sigma mu nu}
        =
        -R^rho_{ sigma nu mu}
    """
    R = np.asarray(
        riemann,
        dtype=float,
    )

    return np.allclose(
        R,
        -np.swapaxes(R, 2, 3),
        atol=atol,
        rtol=rtol,
    )


def verify_first_bianchi(
    riemann: np.ndarray,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> bool:
    """
    Vérifie l'identité de Bianchi algébrique :

        R^rho_{ sigma mu nu}
        + R^rho_{ mu nu sigma}
        + R^rho_{ nu sigma mu}
        = 0
    """
    R = np.asarray(
        riemann,
        dtype=float,
    )

    cyclic = (
        R
        + np.transpose(
            R,
            (0, 2, 3, 1),
        )
        + np.transpose(
            R,
            (0, 3, 1, 2),
        )
    )

    return np.allclose(
        cyclic,
        0.0,
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------------------------
# Interface de calcul
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RiemannTensorCalculator:
    """
    Encapsule une fonction métrique et les paramètres
    de différentiation numérique.
    """

    metric_function: MetricFunction
    metric_step: float | None = None
    christoffel_step: float | None = None

    def christoffel(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Calcule les symboles de Christoffel.
        """
        return christoffel_symbols(
            self.metric_function,
            x,
            step=self.metric_step,
        )

    def riemann(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Calcule le tenseur de Riemann.
        """
        return riemann_tensor(
            self.metric_function,
            x,
            metric_step=self.metric_step,
            christoffel_step=self.christoffel_step,
        )

    def ricci(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Calcule le tenseur de Ricci.
        """
        return ricci_tensor_from_riemann(
            self.riemann(x)
        )

    def ricci_scalar(
        self,
        x: np.ndarray,
    ) -> float:
        """
        Calcule le scalaire de Ricci.
        """
        return ricci_scalar_from_riemann(
            self.metric_function,
            x,
            metric_step=self.metric_step,
            christoffel_step=self.christoffel_step,
        )

    def kretschmann(
        self,
        x: np.ndarray,
    ) -> float:
        """
        Calcule le scalaire de Kretschmann numériquement.
        """
        return kretschmann_from_riemann(
            self.metric_function,
            x,
            metric_step=self.metric_step,
            christoffel_step=self.christoffel_step,
        )


# ---------------------------------------------------------------------------
# Auto-test minimal
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Tests élémentaires sur une métrique de Minkowski.

    Pour Minkowski :

        Gamma = 0

        Riemann = 0

        Ricci = 0

        K = 0

    Ce test vérifie principalement la cohérence de l'algorithme
    numérique et des contractions.
    """

    def minkowski_metric(
        x: np.ndarray,
    ) -> np.ndarray:
        del x

        return np.diag(
            [
                -1.0,
                1.0,
                1.0,
                1.0,
            ]
        )

    x = np.array(
        [
            0.0,
            10.0,
            1.0,
            0.5,
        ],
        dtype=float,
    )

    calculator = RiemannTensorCalculator(
        metric_function=minkowski_metric,
        metric_step=1e-5,
        christoffel_step=1e-5,
    )

    gamma = calculator.christoffel(x)

    assert np.allclose(
        gamma,
        0.0,
        atol=1e-10,
        rtol=0.0,
    )

    R = calculator.riemann(x)

    assert np.allclose(
        R,
        0.0,
        atol=1e-8,
        rtol=0.0,
    )

    ricci = calculator.ricci(x)

    assert np.allclose(
        ricci,
        0.0,
        atol=1e-8,
        rtol=0.0,
    )

    R_scalar = calculator.ricci_scalar(x)

    assert abs(R_scalar) <= 1e-8

    K = calculator.kretschmann(x)

    assert abs(K) <= 1e-8

    assert verify_christoffel_symmetry(
        gamma,
        atol=1e-10,
        rtol=0.0,
    )

    assert verify_antisymmetry_last_pair(
        R,
        atol=1e-8,
        rtol=0.0,
    )

    assert verify_first_bianchi(
        R,
        atol=1e-8,
        rtol=0.0,
    )

    print("riemann_tensor.py : self-test OK")


if __name__ == "__main__":
    _self_test()
