#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
null_geodesics.py
=================

KERR_NEUTRON_OBSERVATORY
Module : propagation des géodésiques nulles dans Kerr.

Responsabilité
--------------
Construire et intégrer des géodésiques nulles dans la métrique
de Kerr, à partir de l'interface officielle ``spacetime.kerr``.

Périmètre actuel
----------------
Le constructeur ``make_ray_from_impact_parameter`` décrit un rayon
initial équatorial :

    theta = pi / 2
    k^theta = 0
    Q = 0

Le module ne prétend donc pas encore fournir un propagateur
arbitraire dans tout l'espace des constantes de Carter.

Convention
----------
    coordonnées : (t, r, theta, phi)
    signature   : (-, +, +, +)
    unités      : G = c = 1

Équation géodésique
-------------------
Pour x^mu(lambda) :

    d²x^mu/dlambda²
        + Gamma^mu_{alpha beta}
          dx^alpha/dlambda
          dx^beta/dlambda
        = 0

soit, avec k^mu = dx^mu/dlambda :

    dx^mu/dlambda = k^mu

    dk^mu/dlambda
        = -Gamma^mu_{alpha beta} k^alpha k^beta

Important
---------
Une erreur géométrique pendant l'intégration est propagée comme
une erreur explicite. Elle n'est jamais remplacée par une dérivée
nulle, car cela pourrait produire une trajectoire numériquement
plausible mais physiquement fausse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from kno.spacetime.kerr import (
    KerrParameters,
    metric,
    outer_horizon_radius,
)
from kno.spacetime.kerr_christoffel import (
    ChristoffelError,
    numerical_christoffel,
)


FloatArray = NDArray[np.float64]


class GeodesicError(ValueError):
    """Erreur lors de la construction ou de l'intégration."""


@dataclass(frozen=True, slots=True)
class NullRay:
    """
    État initial d'un rayon nul.

    Parameters
    ----------
    position :
        ``(t, r, theta, phi)``.
    wave_vector :
        ``k^mu = dx^mu/dlambda``.
    affine_param :
        Valeur initiale du paramètre affine.
    """

    position: FloatArray
    wave_vector: FloatArray
    affine_param: float = 0.0

    def __post_init__(self) -> None:
        position = np.asarray(self.position, dtype=float)
        wave_vector = np.asarray(self.wave_vector, dtype=float)

        if position.shape != (4,):
            raise GeodesicError(
                f"position doit avoir la forme (4,), reçu {position.shape}."
            )

        if wave_vector.shape != (4,):
            raise GeodesicError(
                "wave_vector doit avoir la forme (4,), "
                f"reçu {wave_vector.shape}."
            )

        if not np.all(np.isfinite(position)):
            raise GeodesicError(
                "position contient des valeurs non finies."
            )

        if not np.all(np.isfinite(wave_vector)):
            raise GeodesicError(
                "wave_vector contient des valeurs non finies."
            )

        affine_param = float(self.affine_param)

        if not np.isfinite(affine_param):
            raise GeodesicError(
                "affine_param doit être fini."
            )

        object.__setattr__(
            self,
            "position",
            position.copy(),
        )

        object.__setattr__(
            self,
            "wave_vector",
            wave_vector.copy(),
        )

        object.__setattr__(
            self,
            "affine_param",
            affine_param,
        )


def _sigma(
    r: float,
    theta: float,
    a: float,
) -> float:
    """Sigma = r² + a² cos²(theta)."""
    return r * r + a * a * np.cos(theta) ** 2


def _delta(
    r: float,
    M: float,
    a: float,
) -> float:
    """Delta = r² - 2 M r + a²."""
    return r * r - 2.0 * M * r + a * a


def _validate_positive_finite(
    value: float,
    name: str,
) -> float:
    value = float(value)

    if not np.isfinite(value):
        raise GeodesicError(
            f"{name} doit être fini."
        )

    if value <= 0.0:
        raise GeodesicError(
            f"{name} doit être strictement positif."
        )

    return value


def _validate_theta(theta: float) -> float:
    theta = float(theta)

    if not np.isfinite(theta):
        raise GeodesicError(
            "theta doit être fini."
        )

    if not (0.0 < theta < np.pi):
        raise GeodesicError(
            "theta doit appartenir strictement à (0, pi)."
        )

    return theta


def make_ray_from_impact_parameter(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 200.0,
    energy: float = 1.0,
    theta: float = np.pi / 2.0,
) -> NullRay:
    """
    Construit un rayon nul équatorial à partir de son paramètre
    d'impact asymptotique b = L_z / E.

    Le rayon est initialement dirigé vers les r décroissants.

    Pour le cas équatorial :

        Q = 0

    et le potentiel radial est

        R(r)
          = P² - Delta [ (L_z - a E)² + Q ]

    avec

        P = E(r² + a²) - a L_z.

    La construction utilisée ici est donc spécialisée au plan
    équatorial.
    """
    if not isinstance(params, KerrParameters):
        raise GeodesicError(
            "params doit être une instance de KerrParameters."
        )

    b = float(impact_parameter)
    E = float(energy)

    if not np.isfinite(b):
        raise GeodesicError(
            "impact_parameter doit être fini."
        )

    if not np.isfinite(E) or E <= 0.0:
        raise GeodesicError(
            "energy doit être fini et strictement positif."
        )

    r = _validate_positive_finite(r_start, "r_start")
    theta = _validate_theta(theta)

    M = float(params.M)
    a = float(params.a)

    r_plus = float(outer_horizon_radius(params))

    if r <= r_plus:
        raise GeodesicError(
            f"r_start={r:.8g} est à l'intérieur ou sur l'horizon "
            f"extérieur r+={r_plus:.8g}."
        )

    # Pour une construction asymptotique propre, on exige une
    # marge raisonnable au-dessus de l'horizon.
    if r <= 1.05 * r_plus:
        raise GeodesicError(
            f"r_start={r:.8g} est trop proche de r+={r_plus:.8g}."
        )

    if np.isclose(np.sin(theta), 0.0):
        raise GeodesicError(
            "La construction par impact parameter équatorial "
            "n'est pas définie aux pôles."
        )

    Lz = b * E
    Q = 0.0

    sigma = _sigma(r, theta, a)
    delta = _delta(r, M, a)

    if sigma <= 0.0 or not np.isfinite(sigma):
        raise GeodesicError(
            "Sigma invalide lors de la construction du rayon."
        )

    if delta <= 0.0 or not np.isfinite(delta):
        raise GeodesicError(
            "Delta invalide lors de la construction du rayon."
        )

    P = E * (r * r + a * a) - a * Lz

    # Composantes contravariantes k^mu de la géodésique nulle
    # équatoriale.
    kt = (
        (r * r + a * a) * P / delta
        + a * (Lz - a * E)
    ) / sigma

    kphi = (
        a * P / delta
        + (Lz - a * E) / (np.sin(theta) ** 2)
    ) / sigma

    ktheta = 0.0

    radial_potential = (
        P * P
        - delta * (
            (Lz - a * E) ** 2
            + Q
        )
    )

    # Une valeur légèrement négative peut résulter de l'arrondi
    # près d'un point tournant ; une valeur franchement négative
    # signifie que l'état demandé n'est pas autorisé.
    scale = max(
        1.0,
        abs(P * P),
        abs(delta * ((Lz - a * E) ** 2 + Q)),
    )

    if radial_potential < -1e-12 * scale:
        raise GeodesicError(
            "Le potentiel radial est négatif au point initial : "
            "aucune direction radiale réelle n'est disponible."
        )

    radial_potential = max(radial_potential, 0.0)

    # Direction entrante : dr/dlambda < 0.
    kr = -np.sqrt(radial_potential) / sigma

    wave_vector = np.array(
        [
            kt,
            kr,
            ktheta,
            kphi,
        ],
        dtype=float,
    )

    position = np.array(
        [
            0.0,
            r,
            theta,
            0.0,
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(wave_vector)):
        raise GeodesicError(
            "Le vecteur d'onde initial contient des valeurs non finies."
        )

    # Contrôle de nullité local.
    g = np.asarray(metric(r, theta, params), dtype=float)
    null_value = float(wave_vector @ g @ wave_vector)

    null_scale = max(
        1.0,
        float(np.max(np.abs(g))) * float(np.max(np.abs(wave_vector))) ** 2,
    )

    if abs(null_value) > 1e-9 * null_scale:
        raise GeodesicError(
            "Le vecteur d'onde initial n'est pas numériquement nul : "
            f"g(k,k)={null_value:.6e}."
        )

    return NullRay(
        position=position,
        wave_vector=wave_vector,
    )


def _null_geodesic_rhs(
    params: KerrParameters,
    state: FloatArray,
) -> FloatArray:
    """
    Calcule dy/dlambda pour l'état

        y = (x^mu, k^mu).

    Toute erreur géométrique est propagée sous forme de
    ``GeodesicError``. Elle ne doit jamais être remplacée
    par des zéros.
    """
    state = np.asarray(state, dtype=float)

    if state.shape != (8,):
        raise GeodesicError(
            f"L'état doit avoir la forme (8,), reçu {state.shape}."
        )

    if not np.all(np.isfinite(state)):
        raise GeodesicError(
            "L'état contient des valeurs non finies."
        )

    x = state[:4]
    k = state[4:]

    r = float(x[1])
    theta = float(x[2])

    if r <= 0.0:
        raise GeodesicError(
            f"r={r:.16g} est hors du domaine r>0."
        )

    if not (0.0 < theta < np.pi):
        raise GeodesicError(
            f"theta={theta:.16g} est hors du domaine "
            "0 < theta < pi utilisé par ce propagateur."
        )

    try:
        Gamma = numerical_christoffel(
            r=r,
            theta=theta,
            params=params,
            eps=5e-7,
        )
    except ChristoffelError as exc:
        raise GeodesicError(
            "Échec du calcul des symboles de Christoffel "
            f"à r={r:.16g}, theta={theta:.16g} : {exc}"
        ) from exc

    dk = -np.einsum(
        "mab,a,b->m",
        Gamma,
        k,
        optimize=True,
    )

    rhs = np.concatenate(
        (
            k,
            dk,
        )
    )

    if not np.all(np.isfinite(rhs)):
        raise GeodesicError(
            "Le membre droit de la géodésique contient "
            "des valeurs non finies."
        )

    return rhs


def integrate_null_geodesic(
    params: KerrParameters,
    initial_ray: NullRay,
    *,
    lambda_max: float = 800.0,
    max_step: float = 0.4,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    stop_at_horizon: bool = True,
) -> Tuple[FloatArray, FloatArray]:
    """
    Intègre une géodésique nulle.

    Returns
    -------
    lambdas :
        Paramètre affine.
    trajectory :
        Tableau de forme ``(n, 8)`` contenant

            (t, r, theta, phi, kt, kr, ktheta, kphi).

    Raises
    ------
    GeodesicError
        En cas d'échec de construction ou d'intégration.
    """
    if not isinstance(params, KerrParameters):
        raise GeodesicError(
            "params doit être KerrParameters."
        )

    if not isinstance(initial_ray, NullRay):
        raise GeodesicError(
            "initial_ray doit être NullRay."
        )

    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    max_step = _validate_positive_finite(
        max_step,
        "max_step",
    )

    rtol = _validate_positive_finite(
        rtol,
        "rtol",
    )

    atol = _validate_positive_finite(
        atol,
        "atol",
    )

    y0 = np.concatenate(
        (
            initial_ray.position,
            initial_ray.wave_vector,
        )
    )

    r_plus = float(outer_horizon_radius(params))

    def event_horizon(
        lam: float,
        y: FloatArray,
    ) -> float:
        return float(y[1] - r_plus)

    event_horizon.terminal = True
    event_horizon.direction = -1

    # L'intégration est volontairement arrêtée en cas d'échec
    # du RHS. solve_ivp peut propager l'exception de la fonction
    # utilisateur ; nous la convertissons ici en GeodesicError
    # pour garder une interface homogène.
    try:
        sol = solve_ivp(
            lambda lam, y: _null_geodesic_rhs(
                params,
                y,
            ),
            (
                float(initial_ray.affine_param),
                float(initial_ray.affine_param + lambda_max),
            ),
            y0,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            events=(
                event_horizon
                if stop_at_horizon
                else None
            ),
        )
    except GeodesicError:
        raise
    except Exception as exc:
        raise GeodesicError(
            f"Échec de l'intégration de la géodésique : {exc}"
        ) from exc

    if sol.t.size == 0 or sol.y.size == 0:
        raise GeodesicError(
            "L'intégration n'a produit aucun état."
        )

    if not np.all(np.isfinite(sol.t)):
        raise GeodesicError(
            "Le paramètre affine contient des valeurs non finies."
        )

    trajectory = sol.y.T

    if not np.all(np.isfinite(trajectory)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if not sol.success:
        raise GeodesicError(
            "L'intégration a échoué : "
            f"{sol.message}"
        )

    return (
        np.asarray(sol.t, dtype=float),
        np.asarray(trajectory, dtype=float),
    )


def weak_field_deflection(
    M: float,
    b: float,
) -> float:
    """
    Référence faible champ pour Schwarzschild.

    Approximation :

        δ = 4M/b + (15π/4)(M/b)^2

    Cette fonction est une référence analytique.
    Elle ne modifie jamais directement un résultat numérique.
    """
    M = float(M)
    b = float(b)

    if not np.isfinite(M) or M <= 0.0:
        raise GeodesicError(
            "M doit être fini et strictement positif."
        )

    if not np.isfinite(b) or b <= 0.0:
        raise GeodesicError(
            "b doit être fini et strictement positif."
        )

    u = M / b

    return float(
        4.0 * u
        + (15.0 * np.pi / 4.0) * u * u
    )


def _is_outgoing_at_end(
    trajectory: FloatArray,
) -> bool:
    """Vérifie que le dernier vecteur radial est sortant."""
    if trajectory.shape[0] == 0:
        return False

    return bool(
        trajectory[-1, 5] > 0.0
    )


def _reached_asymptotic_region(
    trajectory: FloatArray,
    r_start: float,
    *,
    fraction: float = 0.8,
) -> bool:
    """
    Vérifie que le rayon a suffisamment retrouvé la région
    extérieure après son passage proche du trou noir.

    Ce critère est volontairement explicite : terminer une
    intégration à lambda_max ne signifie pas automatiquement
    que le rayon est revenu dans la région asymptotique.
    """
    if trajectory.shape[0] == 0:
        return False

    r_end = float(trajectory[-1, 1])

    return (
        np.isfinite(r_end)
        and r_end >= fraction * float(r_start)
        and trajectory[-1, 5] > 0.0
    )


def compute_deflection(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 250.0,
    lambda_max: float = 1000.0,
    use_higher_order_correction: bool = False,
) -> float:
    """
    Calcule numériquement l'angle de déflexion.

    Pour le rayon entrant puis sortant :

        delta = Delta(phi) - pi

    où Delta(phi) est la variation azimutale totale.

    Important
    ---------
    Le résultat numérique n'est jamais remplacé ou mélangé avec
    une formule analytique.

    ``use_higher_order_correction`` est conservé uniquement pour
    compatibilité d'interface. Lorsqu'il vaut True, la correction
    analytique n'est pas injectée dans la valeur retournée : la
    référence analytique doit être obtenue séparément avec
    ``weak_field_deflection``.
    """
    if not isinstance(params, KerrParameters):
        raise GeodesicError(
            "params doit être KerrParameters."
        )

    b = float(impact_parameter)

    if not np.isfinite(b) or b <= 0.0:
        raise GeodesicError(
            "impact_parameter doit être fini et strictement positif."
        )

    r_start = _validate_positive_finite(
        r_start,
        "r_start",
    )

    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    ray = make_ray_from_impact_parameter(
        params,
        b,
        r_start=r_start,
    )

    _, trajectory = integrate_null_geodesic(
        params,
        ray,
        lambda_max=lambda_max,
        max_step=0.35,
        rtol=1e-8,
        atol=1e-8,
        stop_at_horizon=True,
    )

    if trajectory.shape[0] < 15:
        raise GeodesicError(
            "Trajectoire trop courte pour mesurer une déflexion."
        )

    if not _is_outgoing_at_end(trajectory):
        raise GeodesicError(
            "Le rayon n'est pas ressortant à la fin de l'intégration."
        )

    if not _reached_asymptotic_region(
        trajectory,
        r_start,
    ):
        raise GeodesicError(
            "Le rayon n'a pas retrouvé une région suffisamment "
            "asymptotique avant la fin de l'intégration."
        )

    phi_initial = float(trajectory[0, 3])
    phi_final = float(trajectory[-1, 3])

    delta_phi = phi_final - phi_initial

    # Pour le rayon entrant puis sortant dans la convention
    # utilisée par ce module, l'angle géométrique total tend
    # vers pi + delta au faible champ.
    deflection = delta_phi - np.pi

    if not np.isfinite(deflection):
        raise GeodesicError(
            "Déflexion non finie."
        )

    # La référence analytique reste indépendante.
    if use_higher_order_correction:
        # Aucun mélange numérique/analytique n'est effectué ici.
        # Le paramètre est conservé pour compatibilité.
        pass

    return float(deflection)


def compare_with_weak_field(
    params: KerrParameters,
    impact_parameter: float,
) -> tuple[float, float, float]:
    """
    Compare une déflexion numérique à la référence faible champ.

    Returns
    -------
    numerical :
        Déflexion issue du propagateur.
    reference :
        Approximation analytique faible champ.
    absolute_error :
        ``numerical - reference``.
    """
    numerical = compute_deflection(
        params,
        impact_parameter,
    )

    reference = weak_field_deflection(
        params.M,
        impact_parameter,
    )

    return (
        numerical,
        reference,
        numerical - reference,
    )


def _self_test() -> None:
    """
    Tests minimaux du module.
    """
    params = KerrParameters(
        M=1.0,
        a=0.0,
    )

    ray = make_ray_from_impact_parameter(
        params,
        15.0,
        r_start=100.0,
    )

    assert ray.position.shape == (4,)
    assert ray.wave_vector.shape == (4,)

    # Le rayon est initialement entrant.
    assert ray.wave_vector[1] < 0.0

    # Contrôle explicite de nullité initiale.
    g0 = np.asarray(
        metric(
            ray.position[1],
            ray.position[2],
            params,
        ),
        dtype=float,
    )

    null_initial = float(
        ray.wave_vector @ g0 @ ray.wave_vector
    )

    assert np.isclose(
        null_initial,
        0.0,
        rtol=0.0,
        atol=1e-8,
    ), (
        f"g(k,k) initial = {null_initial:.6e}"
    )

    lambdas, trajectory = integrate_null_geodesic(
        params,
        ray,
        lambda_max=400.0,
        max_step=0.5,
        rtol=1e-9,
        atol=1e-10,
    )

    assert lambdas.ndim == 1
    assert trajectory.ndim == 2
    assert trajectory.shape[1] == 8
    assert trajectory.shape[0] == lambdas.size
    assert np.all(np.isfinite(trajectory))

    # Le rayon doit avoir quitté la phase initiale entrante
    # avant la fin pour ce cas de faible champ.
    assert trajectory[-1, 5] > 0.0

    d20 = compute_deflection(
        params,
        20.0,
        r_start=200.0,
        lambda_max=1000.0,
    )

    print(
        f"  Schwarzschild, b=20 : "
        f"delta_numérique = {d20:.8f} rad"
    )

    assert np.isfinite(d20)
    assert d20 > 0.0

    reference = weak_field_deflection(
        params.M,
        20.0,
    )

    print(
        f"  référence faible champ : "
        f"delta = {reference:.8f} rad"
    )

    # La comparaison est informative à ce stade.
    # On ne force pas encore une tolérance de validation forte :
    # la précision dépend notamment de r_start, lambda_max,
    # max_step et de la discrétisation des Christoffel.

    print("null_geodesics.py : self-test OK")


if __name__ == "__main__":
    _self_test()
