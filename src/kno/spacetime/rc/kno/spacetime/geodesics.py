#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/spacetime/geodesics.py

Géodésiques dans un espace-temps de Kerr ou dans une métrique
stationnaire fournie par l'utilisateur.

Convention :
    Signature métrique : (-, +, +, +)
    Unités géométriques : G = c = 1
    Coordonnées : (t, r, theta, phi)
    Paramètre affine : lambda

Équation géodésique :
    d²x^mu/dlambda²
      + Gamma^mu_{alpha beta}
        (dx^alpha/dlambda)(dx^beta/dlambda) = 0

Les dérivées de la métrique sont calculées par différences finies.
La précision dépend donc du pas numérique et de la régularité
des coordonnées.

Ce module ne prétend pas fournir une intégration validée dans
toutes les régions de Kerr. Les coordonnées de Boyer-Lindquist
deviennent notamment problématiques aux horizons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

Array = np.ndarray
MetricFunction = Callable[[Array], Array]


class GeodesicError(ValueError):
    """Erreur liée à la construction ou à l'intégration d'une géodésique."""


@dataclass(frozen=True)
class GeodesicSettings:
    finite_difference_step: float = 1e-5
    normalization_tolerance: float = 1e-8
    max_coordinate_radius: float = 1e8

    def validate(self) -> None:
        if self.finite_difference_step <= 0.0:
            raise GeodesicError(
                "Le pas de différences finies doit être positif."
            )

        if self.normalization_tolerance <= 0.0:
            raise GeodesicError(
                "La tolérance doit être strictement positive."
            )

        if self.max_coordinate_radius <= 0.0:
            raise GeodesicError(
                "Le rayon maximal doit être positif."
            )


@dataclass
class GeodesicState:
    """
    État d'une particule ou d'un rayon lumineux.

    position :
        (t, r, theta, phi)

    velocity :
        dx^mu/dlambda

    mass_shell :
        -1 pour une trajectoire temporelle normalisée,
         0 pour une trajectoire nulle,
        +1 pour une trajectoire spatiale normalisée.
    """

    position: Array
    velocity: Array
    mass_shell: float = -1.0

    def validate(self) -> None:
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)

        if self.position.shape != (4,):
            raise GeodesicError(
                "La position doit contenir quatre coordonnées."
            )

        if self.velocity.shape != (4,):
            raise GeodesicError(
                "La vitesse doit contenir quatre composantes."
            )

        if not np.all(np.isfinite(self.position)):
            raise GeodesicError("Position non finie.")

        if not np.all(np.isfinite(self.velocity)):
            raise GeodesicError("Vitesse non finie.")

        if self.mass_shell not in (-1.0, 0.0, 1.0):
            raise GeodesicError(
                "mass_shell doit valoir -1, 0 ou +1."
            )


def metric_derivatives(
    metric: MetricFunction,
    position: Array,
    step: float = 1e-5,
) -> Array:
    """
    Calcule ∂_alpha g_mu_nu par différences centrales.

    Retour :
        tableau de forme (4, 4, 4)

        dérivatives[alpha, mu, nu]
            = ∂_alpha g_mu_nu
    """

    x = np.asarray(position, dtype=float)

    if x.shape != (4,):
        raise GeodesicError("Position de dimension incorrecte.")

    if step <= 0.0:
        raise GeodesicError("Le pas doit être positif.")

    derivatives = np.zeros((4, 4, 4), dtype=float)

    for alpha in range(4):
        dx = np.zeros(4)
        dx[alpha] = step

        g_plus = np.asarray(metric(x + dx), dtype=float)
        g_minus = np.asarray(metric(x - dx), dtype=float)

        if g_plus.shape != (4, 4) or g_minus.shape != (4, 4):
            raise GeodesicError(
                "La fonction métrique doit retourner une matrice 4x4."
            )

        derivatives[alpha] = (
            g_plus - g_minus
        ) / (2.0 * step)

    return derivatives


def christoffel_symbols(
    metric: MetricFunction,
    position: Array,
    step: float = 1e-5,
) -> Array:
    """
    Calcule les symboles de Christoffel :

    Gamma^rho_mu_nu =
        1/2 g^(rho sigma) (
            ∂_mu g_sigma nu
          + ∂_nu g_sigma mu
          - ∂_sigma g_mu nu
        )

    Retour :
        tableau Gamma[rho, mu, nu]
    """

    x = np.asarray(position, dtype=float)
    g = np.asarray(metric(x), dtype=float)

    if g.shape != (4, 4):
        raise GeodesicError("La métrique doit être une matrice 4x4.")

    if not np.all(np.isfinite(g)):
        raise GeodesicError("La métrique contient des valeurs non finies.")

    if not np.allclose(g, g.T, atol=1e-10):
        raise GeodesicError("La métrique doit être symétrique.")

    try:
        g_inv = np.linalg.inv(g)
    except np.linalg.LinAlgError as exc:
        raise GeodesicError(
            "Métrique singulière : inversion impossible."
        ) from exc

    dg = metric_derivatives(metric, x, step)

    gamma = np.zeros((4, 4, 4), dtype=float)

    for rho in range(4):
        for mu in range(4):
            for nu in range(4):
                value = 0.0

                for sigma in range(4):
                    value += g_inv[rho, sigma] * (
                        dg[mu, sigma, nu]
                        + dg[nu, sigma, mu]
                        - dg[sigma, mu, nu]
                    )

                gamma[rho, mu, nu] = 0.5 * value

    return gamma


def geodesic_acceleration(
    metric: MetricFunction,
    position: Array,
    velocity: Array,
    step: float = 1e-5,
) -> Array:
    """
    Calcule l'accélération géodésique :

        d²x^rho/dlambda² =
            -Gamma^rho_mu_nu v^mu v^nu
    """

    v = np.asarray(velocity, dtype=float)

    if v.shape != (4,):
        raise GeodesicError("La vitesse doit être de dimension 4.")

    gamma = christoffel_symbols(
        metric,
        position,
        step=step,
    )

    return -np.einsum("mab,a,b->m", gamma, v, v)


def geodesic_rhs(
    affine_parameter: float,
    state_vector: Array,
    metric: MetricFunction,
    step: float = 1e-5,
) -> Array:
    """
    Système du premier ordre destiné à un intégrateur ODE.

    state_vector = (x^0, x^1, x^2, x^3,
                    v^0, v^1, v^2, v^3)
    """

    del affine_parameter

    y = np.asarray(state_vector, dtype=float)

    if y.shape != (8,):
        raise GeodesicError(
            "Le vecteur d'état doit contenir huit composantes."
        )

    position = y[:4]
    velocity = y[4:]

    acceleration = geodesic_acceleration(
        metric,
        position,
        velocity,
        step=step,
    )

    return np.concatenate((velocity, acceleration))


def four_velocity_norm(
    metric: MetricFunction,
    position: Array,
    velocity: Array,
) -> float:
    """
    Calcule g_mu_nu u^mu u^nu.
    """

    g = np.asarray(metric(position), dtype=float)
    u = np.asarray(velocity, dtype=float)

    return float(np.einsum("m,mn,n->", u, g, u))


def normalization_error(
    metric: MetricFunction,
    state: GeodesicState,
) -> float:
    """
    Écart entre la norme calculée et la coquille de masse attendue.
    """

    state.validate()

    actual = four_velocity_norm(
        metric,
        state.position,
        state.velocity,
    )

    return abs(actual - state.mass_shell)


def conserved_energy(
    metric: MetricFunction,
    position: Array,
    velocity: Array,
) -> float:
    """
    Énergie associée au vecteur de Killing stationnaire :

        E = -p_t = -g_tmu u^mu

    Cette quantité est conservée uniquement si la métrique
    possède effectivement la symétrie stationnaire requise.
    """

    g = np.asarray(metric(position), dtype=float)
    u = np.asarray(velocity, dtype=float)

    if g.shape != (4, 4) or u.shape != (4,):
        raise GeodesicError("Dimensions incompatibles.")

    return float(-np.dot(g[0, :], u))


def conserved_angular_momentum(
    metric: MetricFunction,
    position: Array,
    velocity: Array,
) -> float:
    """
    Moment cinétique associé à la symétrie axiale :

        L_z = p_phi = g_phimu u^mu

    Sa conservation suppose une symétrie axiale.
    """

    g = np.asarray(metric(position), dtype=float)
    u = np.asarray(velocity, dtype=float)

    if g.shape != (4, 4) or u.shape != (4,):
        raise GeodesicError("Dimensions incompatibles.")

    return float(np.dot(g[3, :], u))


def radial_potential_kerr(
    mass: float,
    spin: float,
    radius: float,
    energy: float,
    angular_momentum: float,
    carter_constant: float,
    rest_mass: float = 1.0,
) -> float:
    """
    Potentiel radial de Carter pour Kerr :

        R(r) =
        [E(r²+a²)-aL]²
        - Δ[μ²r²+(L-aE)²+Q]

    Convention :
        μ = 1 pour une particule massive normalisée,
        μ = 0 pour un photon.

    Cette fonction retourne R(r), sans intégrer la trajectoire.
    """

    if mass <= 0.0:
        raise GeodesicError("La masse doit être positive.")

    if abs(spin) > mass:
        raise GeodesicError("|a| doit être inférieur ou égal à M.")

    if radius <= 0.0:
        raise GeodesicError("Le rayon doit être positif.")

    delta = radius**2 - 2.0 * mass * radius + spin**2

    first = (
        energy * (radius**2 + spin**2)
        - spin * angular_momentum
    ) ** 2

    second = delta * (
        rest_mass**2 * radius**2
        + (angular_momentum - spin * energy) ** 2
        + carter_constant
    )

    return float(first - second)


def validate_initial_state(
    metric: MetricFunction,
    state: GeodesicState,
    settings: Optional[GeodesicSettings] = None,
) -> None:
    """
    Vérifie les dimensions, les valeurs finies et la normalisation
    initiale de la trajectoire.
    """

    if settings is None:
        settings = GeodesicSettings()

    settings.validate()
    state.validate()

    if abs(state.position[1]) > settings.max_coordinate_radius:
        raise GeodesicError("Rayon de coordonnées excessif.")

    error = normalization_error(metric, state)

    if error > settings.normalization_tolerance:
        raise GeodesicError(
            "La condition de normalisation initiale n'est pas satisfaite : "
            f"erreur={error:.6e}"
        )


def minkowski_metric(position: Array) -> Array:
    """
    Métrique de Minkowski en coordonnées cartésiennes.
    """

    del position

    return np.diag([-1.0, 1.0, 1.0, 1.0])


def self_test() -> None:
    """
    Tests élémentaires analytiques en espace-temps plat.

    Ces tests ne valident pas encore les trajectoires de Kerr.
    """

    x = np.array([0.0, 1.0, 2.0, 3.0])

    gamma = christoffel_symbols(
        minkowski_metric,
        x,
    )

    assert np.allclose(gamma, 0.0, atol=1e-8)

    velocity = np.array([1.0, 0.0, 0.0, 0.0])

    acceleration = geodesic_acceleration(
        minkowski_metric,
        x,
        velocity,
    )

    assert np.allclose(acceleration, 0.0, atol=1e-8)

    state = GeodesicState(
        position=x,
        velocity=velocity,
        mass_shell=-1.0,
    )

    assert normalization_error(
        minkowski_metric,
        state,
    ) < 1e-10

    energy = conserved_energy(
        minkowski_metric,
        x,
        velocity,
    )

    assert np.isclose(energy, 1.0)

    print("geodesics.py : tests élémentaires réussis.")


if __name__ == "__main__":
    self_test()
