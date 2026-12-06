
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
de Kerr, à partir de l'interface officielle :

    kno.spacetime.kerr_metric

Périmètre
---------
Le constructeur make_ray_from_impact_parameter décrit un rayon
initial strictement équatorial :

    theta = pi / 2
    k^theta = 0
    Q = 0

Le module ne constitue pas encore un propagateur arbitraire
dans tout l'espace des constantes de Carter.

Convention
----------
    coordonnées : (t, r, theta, phi)
    signature   : (-, +, +, +)
    unités      : G = c = 1

Équation géodésique
-------------------
    dx^mu/dlambda = k^mu

    dk^mu/dlambda =
        -Gamma^mu_{alpha beta} k^alpha k^beta

Important
---------
Aucune erreur géométrique ne doit être remplacée par une
dérivée nulle.

Une intégration interrompue à l'horizon n'est pas assimilée
à une trajectoire complète de diffusion.

La déflexion n'est mesurée que pour un rayon ressortant
ayant retrouvé une région extérieure suffisamment éloignée.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from kno.spacetime.kerr_metric import (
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
    """Erreur de construction, de propagation ou de mesure."""


@dataclass(frozen=True, slots=True)
class NullRay:
    """
    État initial d'un rayon nul.

    Parameters
    ----------
    position :
        Coordonnées (t, r, theta, phi).

    wave_vector :
        Vecteur tangent contravariant k^mu.

    affine_param :
        Valeur initiale du paramètre affine.
    """

    position: FloatArray
    wave_vector: FloatArray
    affine_param: float = 0.0

    def __post_init__(self) -> None:
        try:
            position = np.asarray(self.position, dtype=float)
            wave_vector = np.asarray(self.wave_vector, dtype=float)
            affine_param = float(self.affine_param)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeodesicError(
                f"État initial non convertible en valeurs numériques : {exc}"
            ) from exc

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

        if not np.isfinite(affine_param):
            raise GeodesicError(
                "affine_param doit être fini."
            )

        if position[1] <= 0.0:
            raise GeodesicError(
                "La coordonnée radiale initiale doit être positive."
            )

        if not (0.0 < position[2] < np.pi):
            raise GeodesicError(
                "La coordonnée theta initiale doit appartenir à (0, pi)."
            )

        if np.linalg.norm(wave_vector) == 0.0:
            raise GeodesicError(
                "Le vecteur tangent initial ne peut pas être nul."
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
    """Delta = r² - 2Mr + a²."""
    return r * r - 2.0 * M * r + a * a


def _validate_positive_finite(
    value: float,
    name: str,
) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeodesicError(
            f"{name} doit être numérique."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise GeodesicError(
            f"{name} doit être fini et strictement positif."
        )

    return value


def _validate_finite(
    value: float,
    name: str,
) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeodesicError(
            f"{name} doit être numérique."
        ) from exc

    if not np.isfinite(value):
        raise GeodesicError(
            f"{name} doit être fini."
        )

    return value


def _validate_equatorial_theta(
    theta: float,
) -> float:
    """
    Vérifie la restriction équatoriale du constructeur.

    Le potentiel de Carter utilisé ici suppose Q = 0.
    """
    theta = _validate_finite(theta, "theta")

    tolerance = 1e-12

    if abs(theta - np.pi / 2.0) > tolerance:
        raise GeodesicError(
            "Ce constructeur est strictement équatorial : "
            "theta doit être égal à pi/2."
        )

    return float(np.pi / 2.0)


def _validate_kerr_parameters(
    params: KerrParameters,
) -> tuple[float, float]:
    if not isinstance(params, KerrParameters):
        raise GeodesicError(
            "params doit être une instance de KerrParameters."
        )

    try:
        M = float(params.M)
        a = float(params.a)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeodesicError(
            "Paramètres de Kerr non numériques."
        ) from exc

    if not np.isfinite(M) or M <= 0.0:
        raise GeodesicError(
            "La masse M doit être finie et strictement positive."
        )

    if not np.isfinite(a):
        raise GeodesicError(
            "Le spin a doit être fini."
        )

    if abs(a) > M:
        raise GeodesicError(
            "La condition de Kerr |a| <= M n'est pas respectée."
        )

    return M, a


def _metric_matrix(
    r: float,
    theta: float,
    params: KerrParameters,
) -> FloatArray:
    try:
        g = np.asarray(
            metric(r, theta, params),
            dtype=float,
        )
    except Exception as exc:
        raise GeodesicError(
            f"Échec du calcul de la métrique à r={r:.12g} : {exc}"
        ) from exc

    if g.shape != (4, 4):
        raise GeodesicError(
            f"La métrique doit avoir la forme (4,4), reçu {g.shape}."
        )

    if not np.all(np.isfinite(g)):
        raise GeodesicError(
            "La métrique contient des valeurs non finies."
        )

    return g


def _null_residual(
    g: FloatArray,
    k: FloatArray,
) -> float:
    return float(k @ g @ k)


def _null_tolerance_scale(
    g: FloatArray,
    k: FloatArray,
) -> float:
    return max(
        1.0,
        float(np.linalg.norm(g, ord=np.inf))
        * float(np.linalg.norm(k)) ** 2,
    )


def make_ray_from_impact_parameter(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 200.0,
    energy: float = 1.0,
    theta: float = np.pi / 2.0,
) -> NullRay:
    """
    Construit un rayon nul équatorial.

    Paramètre d'impact :

        b = Lz / E

    Le signe de b est conservé :
        b > 0 : moment angulaire positif ;
        b < 0 : moment angulaire négatif.

    Le rayon est initialement dirigé vers les r décroissants.

    Potentiel radial :

        R(r) = P² - Delta[(Lz - aE)² + Q]

        P = E(r² + a²) - aLz

        Q = 0

    Le vecteur tangent est construit à partir des équations
    séparées de Kerr.
    """
    M, a = _validate_kerr_parameters(params)

    b = _validate_finite(
        impact_parameter,
        "impact_parameter",
    )

    E = _validate_positive_finite(
        energy,
        "energy",
    )

    r = _validate_positive_finite(
        r_start,
        "r_start",
    )

    theta = _validate_equatorial_theta(theta)

    try:
        r_plus = float(outer_horizon_radius(params))
    except Exception as exc:
        raise GeodesicError(
            f"Impossible de calculer l'horizon extérieur : {exc}"
        ) from exc

    if not np.isfinite(r_plus):
        raise GeodesicError(
            "Le rayon de l'horizon extérieur n'est pas fini."
        )

    if r <= r_plus:
        raise GeodesicError(
            f"r_start={r:.12g} est à l'intérieur ou sur l'horizon "
            f"extérieur r+={r_plus:.12g}."
        )

    if r <= 1.05 * r_plus:
        raise GeodesicError(
            "r_start est trop proche de l'horizon pour cette "
            "construction asymptotique."
        )

    Lz = b * E
    Q = 0.0

    sigma = _sigma(r, theta, a)
    delta = _delta(r, M, a)

    if not np.isfinite(sigma) or sigma <= 0.0:
        raise GeodesicError(
            "Sigma invalide lors de la construction du rayon."
        )

    if not np.isfinite(delta) or delta <= 0.0:
        raise GeodesicError(
            "Delta invalide lors de la construction du rayon."
        )

    P = E * (r * r + a * a) - a * Lz

    radial_potential = (
        P * P
        - delta * (
            (Lz - a * E) ** 2 + Q
        )
    )

    radial_scale = max(
        1.0,
        abs(P * P),
        abs(delta * ((Lz - a * E) ** 2 + Q)),
    )

    radial_tolerance = 1e-12 * radial_scale

    if radial_potential < -radial_tolerance:
        raise GeodesicError(
            "Le potentiel radial est négatif au point initial : "
            f"R(r)={radial_potential:.8e}."
        )

    radial_potential = max(
        radial_potential,
        0.0,
    )

    kt = (
        (r * r + a * a) * P / delta
        + a * (Lz - a * E)
    ) / sigma

    kphi = (
        a * P / delta
        + (Lz - a * E)
    ) / sigma

    ktheta = 0.0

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
            "Le vecteur tangent initial contient des valeurs non finies."
        )

    g = _metric_matrix(
        r,
        theta,
        params,
    )

    residual = _null_residual(
        g,
        wave_vector,
    )

    tolerance = (
        1e-9
        * _null_tolerance_scale(g, wave_vector)
    )

    if abs(residual) > tolerance:
        raise GeodesicError(
            "Le vecteur tangent initial n'est pas nul : "
            f"g(k,k)={residual:.8e}, "
            f"tolérance={tolerance:.8e}."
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
    Membre droit du système géodésique du premier ordre.

    État :

        y = (t, r, theta, phi, kt, kr, ktheta, kphi)
    """
    state = np.asarray(
        state,
        dtype=float,
    )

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
            f"Coordonnée radiale invalide : r={r:.16g}."
        )

    if not (0.0 < theta < np.pi):
        raise GeodesicError(
            f"Coordonnée polaire invalide : theta={theta:.16g}."
        )

    try:
        Gamma = np.asarray(
            numerical_christoffel(
                r=r,
                theta=theta,
                params=params,
                eps=5e-7,
            ),
            dtype=float,
        )
    except ChristoffelError as exc:
        raise GeodesicError(
            "Échec du calcul des symboles de Christoffel "
            f"à r={r:.12g}, theta={theta:.12g} : {exc}"
        ) from exc
    except Exception as exc:
        raise GeodesicError(
            f"Erreur inattendue dans le calcul géométrique : {exc}"
        ) from exc

    if Gamma.shape != (4, 4, 4):
        raise GeodesicError(
            "Les symboles de Christoffel doivent avoir "
            f"la forme (4,4,4), reçu {Gamma.shape}."
        )

    if not np.all(np.isfinite(Gamma)):
        raise GeodesicError(
            "Les symboles de Christoffel contiennent "
            "des valeurs non finies."
        )

    dk = -np.einsum(
        "mab,a,b->m",
        Gamma,
        k,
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
    stop_at_radius: float = None,
    radial_direction: int = -1,
) -> Tuple[FloatArray, FloatArray]:
    """
    Intègre une géodésique nulle.

    Returns
    -------
    lambdas :
        Tableau du paramètre affine.

    trajectory :
        Tableau de forme (n,8) contenant :

        (t, r, theta, phi, kt, kr, ktheta, kphi).

    Notes
    -----
    Si stop_at_horizon vaut True, l'intégration s'arrête
    lorsque le rayon atteint l'horizon extérieur.

    Une trajectoire arrêtée à l'horizon peut être retournée
    comme intégration réussie, mais ne constitue pas une
    trajectoire de diffusion complète.
    """
    _validate_kerr_parameters(params)

    if not isinstance(initial_ray, NullRay):
        raise GeodesicError(
            "initial_ray doit être une instance de NullRay."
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

    if rtol >= 1.0:
        raise GeodesicError(
            "rtol doit être inférieur à 1."
        )

    if atol >= 1.0:
        raise GeodesicError(
            "atol doit être inférieur à 1."
        )

    y0 = np.concatenate(
        (
            initial_ray.position,
            initial_ray.wave_vector,
        )
    )

    r_plus = float(
        outer_horizon_radius(params)
    )

    if initial_ray.position[1] <= r_plus:
        raise GeodesicError(
            "Le rayon initial doit se trouver à l'extérieur "
            "de l'horizon."
        )

    if radial_direction not in (-1, 1):
        raise GeodesicError(
            "radial_direction doit valoir -1 ou +1."
        )

    event_functions = []

    if stop_at_horizon:
        def event_horizon(
            lam: float,
            y: FloatArray,
        ) -> float:
            del lam
            return float(y[1] - r_plus)

        event_horizon.terminal = True
        event_horizon.direction = -1
        event_functions.append(event_horizon)

    if stop_at_radius is not None:
        stop_at_radius = _validate_positive_finite(
            stop_at_radius,
            "stop_at_radius",
        )

        if stop_at_radius <= r_plus:
            raise GeodesicError(
                "stop_at_radius doit être strictement extérieur "
                "à l'horizon."
            )

        initial_radius = float(initial_ray.position[1])

        if radial_direction == -1 and initial_radius <= stop_at_radius:
            raise GeodesicError(
                "Pour une traversée entrante, le rayon initial "
                "doit être supérieur au rayon cible."
            )

        if radial_direction == 1 and initial_radius >= stop_at_radius:
            raise GeodesicError(
                "Pour une traversée sortante, le rayon initial "
                "doit être inférieur au rayon cible."
            )

        def event_radius(
            lam: float,
            y: FloatArray,
        ) -> float:
            del lam
            return float(y[1] - stop_at_radius)

        event_radius.terminal = True
        event_radius.direction = radial_direction
        event_functions.append(event_radius)

    events = tuple(event_functions) if event_functions else None

    lambda_start = float(
        initial_ray.affine_param
    )

    lambda_end = lambda_start + lambda_max

    if not np.isfinite(lambda_end):
        raise GeodesicError(
            "La borne finale du paramètre affine n'est pas finie."
        )

    try:
        sol = solve_ivp(
            fun=lambda lam, y: _null_geodesic_rhs(
                params,
                y,
            ),
            t_span=(
                lambda_start,
                lambda_end,
            ),
            y0=y0,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            events=events,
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

    lambdas = np.asarray(
        sol.t,
        dtype=float,
    )

    trajectory = np.asarray(
        sol.y.T,
        dtype=float,
    )

    if trajectory.shape != (lambdas.size, 8):
        raise GeodesicError(
            "Dimensions incohérentes entre le paramètre affine "
            "et la trajectoire."
        )

    if not np.all(np.isfinite(lambdas)):
        raise GeodesicError(
            "Le paramètre affine contient des valeurs non finies."
        )

    if not np.all(np.isfinite(trajectory)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if not sol.success:
        raise GeodesicError(
            f"L'intégration a échoué : {sol.message}"
        )

    return (
        lambdas,
        trajectory,
    )


def weak_field_deflection(
    M: float,
    b: float,
) -> float:
    """
    Approximation faible champ de Schwarzschild :

        delta = 4M/b + (15 pi / 4)(M/b)^2

    Cette fonction fournit une référence analytique
    indépendante du résultat numérique.

    Elle ne constitue pas une formule générale pour Kerr.
    """
    M = _validate_positive_finite(
        M,
        "M",
    )

    b = _validate_positive_finite(
        b,
        "b",
    )

    u = M / b

    return float(
        4.0 * u
        + (15.0 * np.pi / 4.0) * u * u
    )


def _is_outgoing_at_end(
    trajectory: FloatArray,
) -> bool:
    if trajectory.ndim != 2:
        return False

    if trajectory.shape[0] == 0 or trajectory.shape[1] != 8:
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
    Critère minimal de retour dans la région extérieure.

    Ce critère est nécessaire mais ne constitue pas à lui seul
    une preuve de convergence asymptotique.
    """
    if trajectory.ndim != 2:
        return False

    if trajectory.shape[0] == 0 or trajectory.shape[1] != 8:
        return False

    r_start = _validate_positive_finite(
        r_start,
        "r_start",
    )

    fraction = _validate_positive_finite(
        fraction,
        "fraction",
    )

    if fraction > 1.0:
        raise GeodesicError(
            "fraction doit être inférieure ou égale à 1."
        )

    r_end = float(
        trajectory[-1, 1]
    )

    return bool(
        np.isfinite(r_end)
        and r_end >= fraction * r_start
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
    Calcule l'excès angulaire par rapport à un rayon rectiligne
    entre les mêmes rayons initial et final.

    delta = Delta_phi - Delta_phi_flat

    Delta_phi_flat =
        pi - asin(b / r_start) - asin(b / r_end)

    Le résultat est une mesure corrigée à rayons finis.
    Il ne constitue pas, à lui seul, une valeur asymptotique exacte.

    use_higher_order_correction est conservé pour compatibilité
    d'interface. Aucune correction analytique n'est injectée.
    """
    _validate_kerr_parameters(params)

    b = _validate_positive_finite(
        impact_parameter,
        "impact_parameter",
    )
    r_start = _validate_positive_finite(r_start, "r_start")
    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    if b > r_start:
        raise GeodesicError(
            "Le paramètre d'impact b ne peut pas dépasser "
            "le rayon initial r_start."
        )

    if not isinstance(use_higher_order_correction, bool):
        raise GeodesicError(
            "use_higher_order_correction doit être booléen."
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

    if not np.all(np.isfinite(trajectory)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if not _is_outgoing_at_end(trajectory):
        raise GeodesicError(
            "Le rayon n'est pas ressortant à la fin de l'intégration."
        )

    if not _reached_asymptotic_region(trajectory, r_start):
        raise GeodesicError(
            "Le rayon n'a pas retrouvé une région extérieure "
            "suffisamment éloignée."
        )

    r_end = float(trajectory[-1, 1])

    if r_end <= 0.0 or b > r_end:
        raise GeodesicError(
            "Le rayon final ne permet pas la correction "
            "géométrique des extrémités."
        )

    delta_phi = float(trajectory[-1, 3] - trajectory[0, 3])

    flat_angle = (
        np.pi
        - np.arcsin(b / r_start)
        - np.arcsin(b / r_end)
    )

    deflection = delta_phi - flat_angle

    if not np.isfinite(deflection):
        raise GeodesicError(
            "La déflexion calculée n'est pas finie."
        )

    return float(deflection)

def compare_with_weak_field(
    params: KerrParameters,
    impact_parameter: float,
) -> tuple[float, float, float]:
    """
    Compare le résultat numérique à la référence faible champ.

    Cette comparaison est réservée à Schwarzschild.

    Returns
    -------
    numerical :
        Déflexion numérique.

    reference :
        Approximation analytique faible champ.

    difference :
        numerical - reference.
    """
    _validate_kerr_parameters(params)

    if float(params.a) != 0.0:
        raise GeodesicError(
            "La comparaison faible champ implémentée ici "
            "est réservée au cas Schwarzschild (a=0)."
        )

    b = _validate_positive_finite(
        impact_parameter,
        "impact_parameter",
    )

    numerical = compute_deflection(
        params,
        b,
    )

    reference = weak_field_deflection(
        params.M,
        b,
    )

    return (
        numerical,
        reference,
        numerical - reference,
    )


def _self_test() -> None:
    """
    Tests internes minimaux.

    Ces tests vérifient :
        - la construction du rayon ;
        - la nullité initiale ;
        - les dimensions de la trajectoire ;
        - la finitude des résultats ;
        - la conservation approximative de E et Lz.

    Ils ne remplacent pas les tests pytest du dépôt.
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
    assert ray.wave_vector[1] < 0.0

    g0 = _metric_matrix(
        ray.position[1],
        ray.position[2],
        params,
    )

    null_initial = _null_residual(
        g0,
        ray.wave_vector,
    )

    assert abs(null_initial) <= (
        1e-8
        * _null_tolerance_scale(
            g0,
            ray.wave_vector,
        )
    ), (
        f"Nullité initiale non respectée : {null_initial:.8e}"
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

    # Pour Kerr stationnaire et axisymétrique :
    # E = -p_t et Lz = p_phi sont conservés.
    #
    # Ces quantités sont évaluées à partir de g_mu_nu k^nu.

    energies = []
    angular_momenta = []

    for state in trajectory:
        r = float(state[1])
        theta = float(state[2])
        k = state[4:]

        g = _metric_matrix(
            r,
            theta,
            params,
        )

        p = g @ k

        energies.append(-float(p[0]))
        angular_momenta.append(float(p[3]))

    energies = np.asarray(
        energies,
        dtype=float,
    )

    angular_momenta = np.asarray(
        angular_momenta,
        dtype=float,
    )

    assert np.all(np.isfinite(energies))
    assert np.all(np.isfinite(angular_momenta))

    assert np.allclose(
        energies,
        energies[0],
        rtol=1e-5,
        atol=1e-7,
    ), "La conservation de l'énergie n'est pas suffisamment respectée."

    assert np.allclose(
        angular_momenta,
        angular_momenta[0],
        rtol=1e-5,
        atol=1e-7,
    ), "La conservation de Lz n'est pas suffisamment respectée."

    d20 = compute_deflection(
        params,
        20.0,
        r_start=200.0,
        lambda_max=1000.0,
    )

    assert np.isfinite(d20)
    assert d20 > 0.0

    reference = weak_field_deflection(
        params.M,
        20.0,
    )

    print(
        f"Schwarzschild b=20 : "
        f"delta numérique = {d20:.10f} rad"
    )

    print(
        f"Référence faible champ = "
        f"{reference:.10f} rad"
    )

    print(
        f"Écart numérique = "
        f"{d20 - reference:+.8e} rad"
    )

    print(
        "null_geodesics.py : self-test terminé."
    )


if __name__ == "__main__":
    _self_test()
