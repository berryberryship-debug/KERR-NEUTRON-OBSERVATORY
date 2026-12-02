#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kerr_metric.py
==============

KERR_NEUTRON_OBSERVATORY
Module : géométrie de Kerr

Responsabilité
--------------
Fournir la métrique de Kerr en coordonnées de Boyer-Lindquist,
avec signature (-, +, +, +), dans les unités géométriques G = c = 1.

Ce module ne calcule pas :
    - les géodésiques ;
    - les trajectoires de sondes ;
    - la propagation des photons ;
    - les tenseurs de courbure complets ;
    - les ondes gravitationnelles.

Il fournit uniquement les objets géométriques fondamentaux nécessaires
aux modules qui les utiliseront.

Convention des coordonnées
--------------------------
x^mu = (t, r, theta, phi)

où :
    t     : coordonnée temporelle
    r     : coordonnée radiale de Boyer-Lindquist
    theta : angle polaire, 0 <= theta <= pi
    phi   : angle azimutal, 0 <= phi < 2*pi

Convention de signature
-----------------------
(-, +, +, +)

Métrique
--------
ds² = g_mu_nu dx^mu dx^nu

Pour Kerr :

Sigma = r² + a² cos²(theta)

Delta = r² - 2 M r + a²

ds² =
    -(1 - 2 M r / Sigma) dt²
    - (4 M a r sin²(theta) / Sigma) dt dphi
    + Sigma / Delta dr²
    + Sigma dtheta²
    + (r² + a² + 2 M a² r sin²(theta) / Sigma)
      sin²(theta) dphi²

Attention :
dans la matrice g_mu_nu, le terme g_tphi vaut

g_tphi = -2 M a r sin²(theta) / Sigma

car le terme croisé dans ds² est 2 g_tphi dt dphi.

Unités
------
G = c = 1.

Dans ces unités, M et a ont la dimension d'une longueur.

Le paramètre a est le moment angulaire spécifique :

a = J / M

Condition physique standard pour un trou noir de Kerr :
|a| <= M

Pour |a| > M, la solution mathématique existe, mais ne décrit
pas un trou noir de Kerr standard avec horizon.

Validation interne
-------------------
Les fonctions de validation permettent notamment de vérifier :

    det(g) = -Sigma² sin²(theta)

et, lorsque la matrice est inversible,

    g^mu_alpha g_alpha_nu = delta^mu_nu

Références principales
----------------------
Kerr, R. P. (1963).
Gravitational Field of a Spinning Mass as an Example of Algebraically
Special Metrics.
Physical Review Letters, 11, 237-238.

Boyer, R. H.; Lindquist, D. (1967).
Maximal analytic extension of the Kerr metric.
Journal of Mathematical Physics, 8, 265-281.

Misner, C. W.; Thorne, K. S.; Wheeler, J. A. (1973).
Gravitation.
W. H. Freeman.

Wald, R. M. (1984).
General Relativity.
University of Chicago Press.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


# ---------------------------------------------------------------------------
# Constantes et conventions
# ---------------------------------------------------------------------------

SIGNATURE = (-1, +1, +1, +1)

G = 1.0
C = 1.0


# ---------------------------------------------------------------------------
# Paramètres de Kerr
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class KerrParameters:
    """
    Paramètres physiques de la solution de Kerr.

    Parameters
    ----------
    M:
        Masse géométrisée du trou noir.

    a:
        Paramètre de rotation a = J/M.

    Notes
    -----
    Dans les unités G = c = 1, M et a ont la dimension d'une longueur.

    Pour un trou noir de Kerr standard :
        |a| <= M
    """

    M: float
    a: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.M):
            raise ValueError("M doit être fini.")

        if not math.isfinite(self.a):
            raise ValueError("a doit être fini.")

        if self.M <= 0.0:
            raise ValueError("M doit être strictement positif.")

        if abs(self.a) > self.M:
            raise ValueError(
                "La condition |a| <= M est violée : "
                "ce couple (M, a) ne décrit pas un trou noir de Kerr standard."
            )

    @property
    def dimensionless_spin(self) -> float:
        """Paramètre de rotation adimensionnel chi = a/M."""
        return self.a / self.M

    @property
    def angular_momentum(self) -> float:
        """Moment angulaire J = a M dans G = c = 1."""
        return self.a * self.M


# ---------------------------------------------------------------------------
# Géométrie élémentaire
# ---------------------------------------------------------------------------

def sigma(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne Sigma = r² + a² cos²(theta).
    """
    return r * r + params.a * params.a * math.cos(theta) ** 2


def delta(
    r: float,
    params: KerrParameters,
) -> float:
    """
    Retourne Delta = r² - 2 M r + a².
    """
    return r * r - 2.0 * params.M * r + params.a * params.a


def outer_horizon_radius(params: KerrParameters) -> float:
    """
    Rayon r_+ de l'horizon externe en coordonnées de Boyer-Lindquist.
    """
    discriminant = params.M * params.M - params.a * params.a
    return params.M + math.sqrt(discriminant)


def inner_horizon_radius(params: KerrParameters) -> float:
    """
    Rayon r_- de l'horizon interne en coordonnées de Boyer-Lindquist.
    """
    discriminant = params.M * params.M - params.a * params.a
    return params.M - math.sqrt(discriminant)


def ergosurface_radius(
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Rayon de la surface statique (limite externe de l'ergosphère).

    r_ergo(theta) =
        M + sqrt(M² - a² cos²(theta))
    """
    discriminant = (
        params.M * params.M
        - params.a * params.a * math.cos(theta) ** 2
    )

    if discriminant < 0.0:
        # Ne devrait pas arriver pour |a| <= M,
        # mais protège contre les petites erreurs numériques.
        discriminant = 0.0

    return params.M + math.sqrt(discriminant)


# ---------------------------------------------------------------------------
# Métrique covariante
# ---------------------------------------------------------------------------

def metric(
    r: float,
    theta: float,
    params: KerrParameters,
) -> np.ndarray:
    """
    Retourne la matrice covariante g_mu_nu de Kerr.

    Ordre des coordonnées :
        (t, r, theta, phi)

    Signature :
        (-, +, +, +)

    Convention :
        ds² = g_mu_nu dx^mu dx^nu
    """
    M = params.M
    a = params.a

    s = sigma(r, theta, params)
    d = delta(r, params)

    sin_theta = math.sin(theta)
    sin2 = sin_theta * sin_theta

    if abs(d) < np.finfo(float).eps:
        raise ZeroDivisionError(
            "Delta est numériquement nul : "
            "la métrique de Boyer-Lindquist est singulière "
            "sur cette coordonnée à l'horizon."
        )

    if abs(s) < np.finfo(float).eps:
        raise ZeroDivisionError(
            "Sigma est numériquement nul : "
            "la coordonnée se trouve à la singularité de Kerr."
        )

    g = np.zeros((4, 4), dtype=float)

    g[0, 0] = -(1.0 - 2.0 * M * r / s)

    g[1, 1] = s / d

    g[2, 2] = s

    g[3, 3] = (
        r * r
        + a * a
        + (2.0 * M * a * a * r * sin2) / s
    ) * sin2

    # Terme croisé.
    # Le terme correspondant dans ds² est :
    #     2 g_tphi dt dphi
    g_tphi = -(2.0 * M * a * r * sin2) / s

    g[0, 3] = g_tphi
    g[3, 0] = g_tphi

    return g


# ---------------------------------------------------------------------------
# Métrique inverse
# ---------------------------------------------------------------------------

def inverse_metric(
    r: float,
    theta: float,
    params: KerrParameters,
) -> np.ndarray:
    """
    Retourne la métrique contravariante g^mu_nu.

    Ordre :
        (t, r, theta, phi)
    """
    M = params.M
    a = params.a

    s = sigma(r, theta, params)
    d = delta(r, params)

    sin_theta = math.sin(theta)
    sin2 = sin_theta * sin_theta

    if abs(d) < np.finfo(float).eps:
        raise ZeroDivisionError(
            "Delta est numériquement nul : "
            "la métrique inverse diverge dans les coordonnées "
            "de Boyer-Lindquist."
        )

    if abs(s) < np.finfo(float).eps:
        raise ZeroDivisionError(
            "Sigma est numériquement nul."
        )

    if abs(sin2) < np.finfo(float).eps:
        raise ZeroDivisionError(
            "sin(theta) est numériquement nul : "
            "les coordonnées de Boyer-Lindquist sont dégénérées "
            "sur l'axe de rotation."
        )

    g_inv = np.zeros((4, 4), dtype=float)

    # g^tt
    g_inv[0, 0] = (
        -(
            (r * r + a * a) ** 2
            - a * a * d * sin2
        )
        / (s * d)
    )

    # g^tphi = g^phit
    g_inv[0, 3] = (
        -(2.0 * M * a * r)
        / (s * d)
    )
    g_inv[3, 0] = g_inv[0, 3]

    # g^rr
    g_inv[1, 1] = d / s

    # g^theta theta
    g_inv[2, 2] = 1.0 / s

    # g^phi phi
    g_inv[3, 3] = (
        d - a * a * sin2
    ) / (s * d * sin2)

    return g_inv


# ---------------------------------------------------------------------------
# Tenseur de Killing temporel / composantes utiles
# ---------------------------------------------------------------------------

def lapse_squared(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne -g_tt.

    Cette quantité est positive dans la région où le vecteur
    de Killing temporel est timelike.
    """
    return -metric(r, theta, params)[0, 0]


def frame_dragging_angular_velocity(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne omega = -g_tphi / g_phiphi.

    Cette quantité caractérise la vitesse angulaire locale
    associée au dragging des référentiels dans cette représentation.
    """
    g = metric(r, theta, params)

    return -g[0, 3] / g[3, 3]


# ---------------------------------------------------------------------------
# Vérifications géométriques
# ---------------------------------------------------------------------------

def metric_determinant(
    r: float,
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Retourne det(g_mu_nu).

    Pour Kerr en coordonnées de Boyer-Lindquist :

        det(g) = -Sigma² sin²(theta)
    """
    s = sigma(r, theta, params)

    return -(s * s) * math.sin(theta) ** 2


def verify_metric_inverse(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie numériquement :

        g_mu_alpha g^alpha_nu = delta_mu_nu
    """
    g = metric(r, theta, params)
    g_inv = inverse_metric(r, theta, params)

    identity = g @ g_inv

    return np.allclose(
        identity,
        np.eye(4),
        atol=atol,
        rtol=rtol,
    )


def verify_determinant(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie la relation analytique :

        det(g) = -Sigma² sin²(theta)
    """
    g = metric(r, theta, params)
    expected = metric_determinant(r, theta, params)

    return math.isclose(
        float(np.linalg.det(g)),
        expected,
        abs_tol=atol,
        rel_tol=rtol,
    )


def verify_symmetry(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 1e-12,
) -> bool:
    """
    Vérifie la symétrie du tenseur métrique :

        g_mu_nu = g_nu_mu
    """
    g = metric(r, theta, params)

    return np.allclose(
        g,
        g.T,
        atol=atol,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
# Objet géométrique principal
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class KerrMetric:
    """
    Interface compacte vers la géométrie de Kerr.

    Cet objet conserve les paramètres de la solution et fournit
    les quantités géométriques fondamentales à un point (r, theta).
    """

    params: KerrParameters

    def sigma(self, r: float, theta: float) -> float:
        return sigma(r, theta, self.params)

    def delta(self, r: float) -> float:
        return delta(r, self.params)

    def outer_horizon(self) -> float:
        return outer_horizon_radius(self.params)

    def inner_horizon(self) -> float:
        return inner_horizon_radius(self.params)

    def ergosurface(self, theta: float) -> float:
        return ergosurface_radius(theta, self.params)

    def covariant(self, r: float, theta: float) -> np.ndarray:
        return metric(r, theta, self.params)

    def contravariant(self, r: float, theta: float) -> np.ndarray:
        return inverse_metric(r, theta, self.params)

    def determinant(self, r: float, theta: float) -> float:
        return metric_determinant(r, theta, self.params)

    def frame_dragging(
        self,
        r: float,
        theta: float,
    ) -> float:
        return frame_dragging_angular_velocity(
            r,
            theta,
            self.params,
        )


# ---------------------------------------------------------------------------
# Auto-test minimal du module
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Tests analytiques minimaux exécutables directement.

    Ces tests ne constituent pas encore la suite pytest du projet.
    Ils servent uniquement à détecter immédiatement les erreurs
    fondamentales du module isolé.
    """
    params = KerrParameters(
        M=1.0,
        a=0.5,
    )

    r = 10.0
    theta = math.pi / 3.0

    g = metric(r, theta, params)
    g_inv = inverse_metric(r, theta, params)

    assert g.shape == (4, 4)
    assert g_inv.shape == (4, 4)

    assert verify_symmetry(r, theta, params)
    assert verify_metric_inverse(r, theta, params)
    assert verify_determinant(r, theta, params)

    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    assert r_plus > r_minus
    assert r_plus > 0.0
    assert r_minus >= 0.0

    chi = params.dimensionless_spin

    assert math.isclose(chi, 0.5)
    assert math.isclose(
        params.angular_momentum,
        0.5,
    )

    # Vérification de la limite Schwarzschild a = 0.
    schwarzschild = KerrParameters(
        M=1.0,
        a=0.0,
    )

    r_s = 10.0
    theta_s = math.pi / 2.0

    g_s = metric(r_s, theta_s, schwarzschild)

    expected_gtt = -(1.0 - 2.0 / r_s)
    expected_grr = 1.0 / (1.0 - 2.0 / r_s)

    assert math.isclose(
        g_s[0, 0],
        expected_gtt,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    assert math.isclose(
        g_s[1, 1],
        expected_grr,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    assert math.isclose(
        g_s[0, 3],
        0.0,
        abs_tol=1e-12,
    )

    print("kerr_metric.py : self-test OK")


if __name__ == "__main__":
    _self_test()
