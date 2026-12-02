#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
horizon_geometry.py
===================

KERR_NEUTRON_OBSERVATORY
Module : géométrie des horizons de Kerr

Responsabilité
--------------
Calculer et caractériser les surfaces caractéristiques
de la géométrie de Kerr en coordonnées de Boyer-Lindquist.

Quantités traitées
------------------
1. Horizon extérieur :
       r_plus = M + sqrt(M^2 - a^2)

2. Horizon intérieur :
       r_minus = M - sqrt(M^2 - a^2)

3. Surface limite stationnaire :
       r_erg(theta)
       = M + sqrt(M^2 - a^2 cos^2(theta))

4. Paramètre de spin réduit :
       chi = a / M

5. Séparation radiale des horizons :
       delta_r = r_plus - r_minus

Convention
----------
Unités géométriques :

    G = c = 1

Paramètres :
    M > 0
    |a| <= M

Coordonnées :
    (t, r, theta, phi)

Important
---------
L'horizon extérieur est une surface nulle.
La surface limite stationnaire délimite l'ergorégion.

Ces deux surfaces coïncident aux pôles, mais pas en général
à l'équateur.

Le module ne calcule pas :
    - les géodésiques ;
    - les coordonnées régulières à travers l'horizon ;
    - la dynamique de l'accrétion ;
    - les propriétés d'un horizon perturbé ;
    - les horizons d'une métrique non-Kerr.

Pour une métrique perturbée, les horizons devront être déterminés
à partir de la structure causale de cette métrique. Il serait
incorrect de réutiliser automatiquement les formules de Kerr.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .kerr_metric import KerrParameters


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_parameters(
    params: KerrParameters,
) -> None:
    """
    Vérifie les conditions d'existence d'un trou noir de Kerr :
        M > 0
        |a| <= M
    """
    if not math.isfinite(params.M):
        raise ValueError("La masse M doit être finie.")

    if not math.isfinite(params.a):
        raise ValueError("Le paramètre a doit être fini.")

    if params.M <= 0.0:
        raise ValueError("La masse M doit être strictement positive.")

    if abs(params.a) > params.M:
        raise ValueError(
            "Un trou noir de Kerr exige |a| <= M."
        )


# ---------------------------------------------------------------------------
# Paramètres sans dimension
# ---------------------------------------------------------------------------

def dimensionless_spin(
    params: KerrParameters,
) -> float:
    """
    Retourne le spin réduit :

        chi = a / M
    """
    validate_parameters(params)

    return params.a / params.M


def extremality_parameter(
    params: KerrParameters,
) -> float:
    """
    Retourne :

        epsilon = sqrt(1 - chi^2)

    epsilon = 0 correspond à Kerr extrême.
    """
    chi = dimensionless_spin(params)

    return math.sqrt(
        max(0.0, 1.0 - chi * chi)
    )


def is_extremal(
    params: KerrParameters,
    *,
    atol: float = 1e-12,
) -> bool:
    """
    Vérifie si le trou noir est extrême à la tolérance donnée.
    """
    validate_parameters(params)

    return math.isclose(
        abs(params.a),
        params.M,
        rel_tol=0.0,
        abs_tol=atol,
    )


# ---------------------------------------------------------------------------
# Horizons
# ---------------------------------------------------------------------------

def outer_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon de l'horizon extérieur :

        r_plus = M + sqrt(M^2 - a^2)
    """
    validate_parameters(params)

    discriminant = (
        params.M**2
        - params.a**2
    )

    return (
        params.M
        + math.sqrt(
            max(0.0, discriminant)
        )
    )


def inner_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon de l'horizon intérieur :

        r_minus = M - sqrt(M^2 - a^2)
    """
    validate_parameters(params)

    discriminant = (
        params.M**2
        - params.a**2
    )

    return (
        params.M
        - math.sqrt(
            max(0.0, discriminant)
        )
    )


def horizon_separation(
    params: KerrParameters,
) -> float:
    """
    Séparation radiale :

        delta_r = r_plus - r_minus
    """
    return (
        outer_horizon_radius(params)
        - inner_horizon_radius(params)
    )


def delta_function(
    r: float,
    params: KerrParameters,
) -> float:
    """
    Retourne la fonction Delta de Kerr :

        Delta = r^2 - 2 M r + a^2

    Les horizons sont les racines de Delta.
    """
    if not math.isfinite(r):
        raise ValueError("r doit être fini.")

    validate_parameters(params)

    return (
        r * r
        - 2.0 * params.M * r
        + params.a * params.a
    )


# ---------------------------------------------------------------------------
# Surface limite stationnaire et ergorégion
# ---------------------------------------------------------------------------

def stationary_limit_radius(
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Rayon de la surface limite stationnaire :

        r_erg(theta)
            = M + sqrt(M^2 - a^2 cos^2(theta))

    Elle correspond à :

        g_tt = 0

    dans les coordonnées de Boyer-Lindquist.
    """
    validate_parameters(params)

    if not math.isfinite(theta):
        raise ValueError("theta doit être fini.")

    discriminant = (
        params.M**2
        - params.a**2 * math.cos(theta)**2
    )

    return (
        params.M
        + math.sqrt(
            max(0.0, discriminant)
        )
    )


def is_inside_ergoregion(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 0.0,
) -> bool:
    """
    Vérifie si un point se situe entre l'horizon extérieur
    et la surface limite stationnaire.

    Convention :
        r_plus <= r < r_erg(theta)

    L'intérieur de l'horizon n'est pas classé comme ergorégion
    dans cette fonction.
    """
    if not math.isfinite(r):
        raise ValueError("r doit être fini.")

    r_plus = outer_horizon_radius(params)
    r_erg = stationary_limit_radius(
        theta,
        params,
    )

    return (
        r >= r_plus - atol
        and r < r_erg - atol
    )


# ---------------------------------------------------------------------------
# Surface des horizons
# ---------------------------------------------------------------------------

def horizon_area(
    params: KerrParameters,
) -> float:
    """
    Aire de l'horizon extérieur de Kerr :

        A = 4 pi (r_plus^2 + a^2)

    """
    r_plus = outer_horizon_radius(params)

    return (
        4.0
        * math.pi
        * (
            r_plus**2
            + params.a**2
        )
    )


def horizon_angular_velocity(
    params: KerrParameters,
) -> float:
    """
    Vitesse angulaire de l'horizon :

        Omega_H = a / (r_plus^2 + a^2)
    """
    r_plus = outer_horizon_radius(params)

    return (
        params.a
        / (
            r_plus**2
            + params.a**2
        )
    )


def horizon_surface_gravity(
    params: KerrParameters,
) -> float:
    """
    Gravité de surface de Kerr :

        kappa =
            (r_plus - r_minus)
            / [2 (r_plus^2 + a^2)]

    Pour Kerr extrême :

        kappa = 0.
    """
    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    return (
        (r_plus - r_minus)
        / (
            2.0
            * (
                r_plus**2
                + params.a**2
            )
        )
    )


# ---------------------------------------------------------------------------
# Diagnostic regroupé
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class HorizonGeometry:
    """
    Ensemble des propriétés géométriques principales
    de l'horizon extérieur de Kerr.
    """

    r_plus: float
    r_minus: float
    separation: float
    dimensionless_spin: float
    extremality: float
    area: float
    angular_velocity: float
    surface_gravity: float
    extremal: bool


def horizon_geometry(
    params: KerrParameters,
) -> HorizonGeometry:
    """
    Calcule les principales propriétés des horizons de Kerr.
    """
    return HorizonGeometry(
        r_plus=outer_horizon_radius(params),
        r_minus=inner_horizon_radius(params),
        separation=horizon_separation(params),
        dimensionless_spin=dimensionless_spin(params),
        extremality=extremality_parameter(params),
        area=horizon_area(params),
        angular_velocity=horizon_angular_velocity(params),
        surface_gravity=horizon_surface_gravity(params),
        extremal=is_extremal(params),
    )


# ---------------------------------------------------------------------------
# Vérifications algébriques
# ---------------------------------------------------------------------------

def verify_horizon_roots(
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie :

        Delta(r_plus) = 0
        Delta(r_minus) = 0
    """
    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    return (
        math.isclose(
            delta_function(r_plus, params),
            0.0,
            abs_tol=atol,
            rel_tol=rtol,
        )
        and math.isclose(
            delta_function(r_minus, params),
            0.0,
            abs_tol=atol,
            rel_tol=rtol,
        )
    )


def verify_area_identity(
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie l'identité :

        A = 8 pi M r_plus
    """
    expected = (
        8.0
        * math.pi
        * params.M
        * outer_horizon_radius(params)
    )

    return math.isclose(
        horizon_area(params),
        expected,
        abs_tol=atol,
        rel_tol=rtol,
    )


# ---------------------------------------------------------------------------
# Auto-test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Vérifications de référence pour Schwarzschild,
    Kerr non extrême et Kerr extrême.
    """

    # ---------------------------------------------------------------
    # 1. Schwarzschild : a = 0
    # ---------------------------------------------------------------

    schwarzschild = KerrParameters(
        M=1.0,
        a=0.0,
    )

    assert math.isclose(
        outer_horizon_radius(schwarzschild),
        2.0,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    assert math.isclose(
        inner_horizon_radius(schwarzschild),
        0.0,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    assert math.isclose(
        stationary_limit_radius(
            math.pi / 2.0,
            schwarzschild,
        ),
        2.0,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    assert math.isclose(
        horizon_surface_gravity(schwarzschild),
        0.25,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    # ---------------------------------------------------------------
    # 2. Kerr non extrême
    # ---------------------------------------------------------------

    kerr = KerrParameters(
        M=1.0,
        a=0.8,
    )

    assert verify_horizon_roots(kerr)
    assert verify_area_identity(kerr)

    r_plus = outer_horizon_radius(kerr)
    r_erg_equator = stationary_limit_radius(
        math.pi / 2.0,
        kerr,
    )

    assert r_erg_equator > r_plus

    assert is_inside_ergoregion(
        r=1.5,
        theta=math.pi / 2.0,
        params=kerr,
    )

    # ---------------------------------------------------------------
    # 3. Kerr extrême
    # ---------------------------------------------------------------

    extremal = KerrParameters(
        M=1.0,
        a=1.0,
    )

    assert is_extremal(extremal)

    assert math.isclose(
        outer_horizon_radius(extremal),
        1.0,
        abs_tol=1e-14,
    )

    assert math.isclose(
        inner_horizon_radius(extremal),
        1.0,
        abs_tol=1e-14,
    )

    assert math.isclose(
        horizon_surface_gravity(extremal),
        0.0,
        abs_tol=1e-14,
    )

    # ---------------------------------------------------------------
    # 4. Diagnostic regroupé
    # ---------------------------------------------------------------

    diagnostic = horizon_geometry(kerr)

    assert diagnostic.r_plus > diagnostic.r_minus
    assert diagnostic.area > 0.0
    assert diagnostic.extremality > 0.0

    print("horizon_geometry.py : self-test OK")


if __name__ == "__main__":
    _self_test()
