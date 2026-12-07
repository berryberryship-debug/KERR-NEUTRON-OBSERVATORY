#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
curvature_invariants.py
=======================

KERR_NEUTRON_OBSERVATORY
Module : invariants de courbure de Kerr

Responsabilité
--------------
Calculer les invariants scalaires de courbure connus analytiquement
pour la métrique de Kerr en coordonnées de Boyer-Lindquist.

Le module fournit notamment :

    R
        Scalaire de Ricci.

    Ricci^2
        R_{mu nu} R^{mu nu}.

    Kretschmann
        R_{mu nu rho sigma} R^{mu nu rho sigma}.

Pour la solution de Kerr dans le vide :

    R = 0

    R_{mu nu} R^{mu nu} = 0

alors que le scalaire de Kretschmann est non nul en général.

Le scalaire de Kretschmann utilisé ici est :

    K =
        48 M^2
        [r^6
         - 15 r^4 a^2 cos^2(theta)
         + 15 r^2 a^4 cos^4(theta)
         - a^6 cos^6(theta)]
        / Sigma^6

avec :

    Sigma = r^2 + a^2 cos^2(theta)

Cette expression est celle de la géométrie de Kerr
dans les conventions utilisées par le projet.

Convention
----------
Coordonnées :

    x^mu = (t, r, theta, phi)

Signature :

    (-, +, +, +)

Unités :

    G = c = 1

Domaine
-------
L'expression analytique n'est pas définie au point de singularité
de l'anneau :

    Sigma = 0

Le module signale explicitement cette situation.

Ce module ne calcule PAS :
    - le tenseur complet de Riemann ;
    - les composantes du tenseur de Ricci ;
    - les connexions de Levi-Civita ;
    - les dérivées numériques de la métrique ;
    - les invariants d'une métrique perturbée arbitraire.

Ces responsabilités seront traitées séparément afin d'éviter
de confondre une expression analytique connue avec une reconstruction
tensorielle numérique.

Limitation importante
---------------------
Les invariants analytiques ci-dessous sont ceux de la géométrie
de Kerr exacte.

Ils ne peuvent pas être appliqués automatiquement à une métrique
perturbée g + h en conservant leur valeur : une perturbation modifie
en général la courbure et donc les invariants.

Le calcul des invariants d'une métrique perturbée nécessitera
ultérieurement un calcul tensoriel complet.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .kerr_metric import KerrMetric, KerrParameters


# ---------------------------------------------------------------------------
# Constantes numériques
# ---------------------------------------------------------------------------

CURVATURE_ATOL = 1e-14


# ---------------------------------------------------------------------------
# Fonctions géométriques locales
# ---------------------------------------------------------------------------

def sigma(
    r: float,
    theta: float,
    a: float,
) -> float:
    """
    Retourne :

        Sigma = r^2 + a^2 cos^2(theta)

    de la métrique de Kerr.
    """
    return (
        r * r
        + a * a * math.cos(theta) ** 2
    )


def validate_kerr_point(
    r: float,
    theta: float,
    params: KerrParameters,
) -> None:
    """
    Vérifie que le point demandé permet l'évaluation
    des invariants analytiques.

    Le seul cas exclu ici est :

        Sigma = 0

    correspondant à la singularité de l'anneau de Kerr.
    """
    values = (
        ("r", r),
        ("theta", theta),
        ("M", params.M),
        ("a", params.a),
    )

    for name, value in values:
        if not math.isfinite(float(value)):
            raise ValueError(
                f"{name} doit être une valeur finie."
            )

    s = sigma(r, theta, params.a)

    if abs(s) <= CURVATURE_ATOL:
        raise ValueError(
            "Le point demandé est situé sur la singularité "
            "Sigma = 0 de la géométrie de Kerr."
        )


# ---------------------------------------------------------------------------
# Invariants de Ricci
# ---------------------------------------------------------------------------

def ricci_scalar(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne le scalaire de Ricci :

        R = g^{mu nu} R_{mu nu}

    Pour la solution de Kerr dans le vide :

        R = 0.

    La fonction conserve néanmoins les coordonnées comme arguments
    afin de maintenir une interface homogène avec les autres
    invariants de courbure.
    """
    validate_kerr_point(
        r,
        theta,
        params,
    )

    return 0.0


def ricci_tensor_squared(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne :

        R_{mu nu} R^{mu nu}

    Pour la solution de Kerr dans le vide :

        R_{mu nu} = 0

    donc :

        R_{mu nu} R^{mu nu} = 0.
    """
    validate_kerr_point(
        r,
        theta,
        params,
    )

    return 0.0


# ---------------------------------------------------------------------------
# Scalaire de Kretschmann
# ---------------------------------------------------------------------------

def kretschmann_scalar(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne le scalaire de Kretschmann :

        K = R_{mu nu rho sigma} R^{mu nu rho sigma}

    pour la métrique de Kerr.

    Expression :

        K =
            48 M^2
            [r^6
             - 15 r^4 a^2 cos^2(theta)
             + 15 r^2 a^4 cos^4(theta)
             - a^6 cos^6(theta)]
            / Sigma^6

    où :

        Sigma = r^2 + a^2 cos^2(theta)

    Cette quantité est un invariant scalaire de la courbure.
    Elle ne dépend donc pas d'un choix particulier de composante
    tensorielle pour être définie.

    Attention :
        K peut devenir négatif dans certaines régions de Kerr.
        Cela ne constitue pas une erreur numérique : le contraction
        de Riemann dans une géométrie lorentzienne n'est pas
        une norme positive définie.
    """
    validate_kerr_point(
        r,
        theta,
        params,
    )

    M = params.M
    a = params.a

    c = math.cos(theta)
    c2 = c * c

    s = sigma(
        r,
        theta,
        a,
    )

    numerator = (
        r**6
        - 15.0 * r**4 * a**2 * c2
        + 15.0 * r**2 * a**4 * c2**2
        - a**6 * c2**3
    )

    denominator = s**6

    return (
        48.0
        * M**2
        * numerator
        / denominator
    )


# ---------------------------------------------------------------------------
# Invariants regroupés
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CurvatureInvariants:
    """
    Ensemble des invariants scalaires principaux de Kerr
    calculés au même point (r, theta).

    Attributs
    ---------
    ricci:
        Scalaire de Ricci R.

    ricci_squared:
        R_{mu nu} R^{mu nu}.

    kretschmann:
        R_{mu nu rho sigma} R^{mu nu rho sigma}.
    """

    ricci: float
    ricci_squared: float
    kretschmann: float


def curvature_invariants(
    r: float,
    theta: float,
    params: KerrParameters,
) -> CurvatureInvariants:
    """
    Calcule les invariants de courbure principaux de Kerr
    au point demandé.
    """
    return CurvatureInvariants(
        ricci=ricci_scalar(
            r,
            theta,
            params,
        ),
        ricci_squared=ricci_tensor_squared(
            r,
            theta,
            params,
        ),
        kretschmann=kretschmann_scalar(
            r,
            theta,
            params,
        ),
    )


# ---------------------------------------------------------------------------
# Interface avec KerrMetric
# ---------------------------------------------------------------------------

def curvature_from_kerr(
    r: float,
    theta: float,
    kerr: KerrMetric,
) -> CurvatureInvariants:
    """
    Calcule les invariants analytiques à partir d'une instance
    KerrMetric.
    """
    return curvature_invariants(
        r,
        theta,
        kerr.params,
    )


# ---------------------------------------------------------------------------
# Vérifications analytiques
# ---------------------------------------------------------------------------

def verify_vacuum_ricci(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 1e-14,
) -> bool:
    """
    Vérifie les deux identités de vide :

        R = 0

        R_{mu nu} R^{mu nu} = 0
    """
    R = ricci_scalar(
        r,
        theta,
        params,
    )

    R2 = ricci_tensor_squared(
        r,
        theta,
        params,
    )

    return (
        abs(R) <= atol
        and abs(R2) <= atol
    )


def verify_schwarzschild_limit(
    r: float,
    theta: float,
    M: float,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> bool:
    """
    Vérifie la limite a = 0.

    Pour Schwarzschild :

        K = 48 M^2 / r^6
    """
    if r == 0.0:
        raise ValueError(
            "r = 0 est interdit dans cette vérification."
        )

    params = KerrParameters(
        M=M,
        a=0.0,
    )

    computed = kretschmann_scalar(
        r,
        theta,
        params,
    )

    expected = (
        48.0
        * M**2
        / r**6
    )

    return math.isclose(
        computed,
        expected,
        abs_tol=atol,
        rel_tol=rtol,
    )


def verify_asymptotic_decay(
    r_near: float,
    r_far: float,
    theta: float,
    params: KerrParameters,
) -> bool:
    """
    Vérifie qualitativement que le scalaire de Kretschmann
    décroît lorsqu'on s'éloigne du trou noir.

    Cette fonction ne constitue pas une preuve de monotonie
    globale : elle compare seulement deux points.
    """
    if r_far <= r_near:
        raise ValueError(
            "r_far doit être supérieur à r_near."
        )

    k_near = abs(
        kretschmann_scalar(
            r_near,
            theta,
            params,
        )
    )

    k_far = abs(
        kretschmann_scalar(
            r_far,
            theta,
            params,
        )
    )

    return k_far < k_near


# ---------------------------------------------------------------------------
# Auto-test minimal
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Vérifications analytiques minimales.

    Ces vérifications ne remplacent pas les tests pytest
    du répertoire tests/.
    """

    params = KerrParameters(
        M=1.0,
        a=0.5,
    )

    r = 10.0
    theta = math.pi / 3.0

    # ---------------------------------------------------------------
    # 1. Invariants de Ricci nuls
    # ---------------------------------------------------------------

    assert verify_vacuum_ricci(
        r,
        theta,
        params,
    )

    # ---------------------------------------------------------------
    # 2. Kretschmann fini
    # ---------------------------------------------------------------

    K = kretschmann_scalar(
        r,
        theta,
        params,
    )

    assert math.isfinite(K)

    # ---------------------------------------------------------------
    # 3. Limite Schwarzschild
    # ---------------------------------------------------------------

    assert verify_schwarzschild_limit(
        r=10.0,
        theta=theta,
        M=1.0,
    )

    # ---------------------------------------------------------------
    # 4. Décroissance asymptotique
    # ---------------------------------------------------------------

    assert verify_asymptotic_decay(
        r_near=10.0,
        r_far=100.0,
        theta=theta,
        params=params,
    )

    # ---------------------------------------------------------------
    # 5. Interface regroupée
    # ---------------------------------------------------------------

    invariants = curvature_from_kerr(
        r,
        theta,
        KerrMetric(params),
    )

    assert invariants.ricci == 0.0
    assert invariants.ricci_squared == 0.0
    assert math.isfinite(invariants.kretschmann)

    # ---------------------------------------------------------------
    # 6. Vérification directe de la limite a = 0
    # ---------------------------------------------------------------

    schwarzschild = KerrParameters(
        M=2.0,
        a=0.0,
    )

    computed = kretschmann_scalar(
        r=8.0,
        theta=theta,
        params=schwarzschild,
    )

    expected = (
        48.0
        * 2.0**2
        / 8.0**6
    )

    assert math.isclose(
        computed,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )

    print("curvature_invariants.py : self-test OK")


if __name__ == "__main__":
    _self_test()
