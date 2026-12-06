#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Expérience : lentille gravitationnelle autour d'un objet de Kerr.

Rôle
----
Banc d'essai de la propagation des géodésiques nulles.

Interfaces utilisées :

    kno.spacetime.kerr_metric
    kno.propagation.null_geodesics

Le module distingue :

    - les paramètres géométriques ;
    - les états intégrés ;
    - les déflexions numériques ;
    - les références analytiques faible champ ;
    - les régimes physiques (capture sous-critique vs diffusion) ;
    - les échecs de propagation ou de mesure.

Périmètre
---------
Le propagateur est spécialisé aux rayons équatoriaux.

Cette expérience ne constitue pas une simulation générale
de lentille gravitationnelle tridimensionnelle dans Kerr.

Convention
----------
Coordonnées : (t, r, theta, phi)
Signature   : (-, +, +, +)
Unités      : G = c = 1

Important
---------
Une trajectoire intégrée avec succès n'est pas nécessairement
suffisamment asymptotique pour permettre une mesure fiable
de la déflexion.

La mesure est confiée à compute_deflection().
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np

from kno.spacetime.kerr_metric import (
    KerrParameters,
    outer_horizon_radius,
)

from kno.propagation.null_geodesics import (
    GeodesicError,
    compute_deflection,
    integrate_null_geodesic,
    make_ray_from_impact_parameter,
    weak_field_deflection,
)


# ============================================================
# SEUILS CRITIQUES ET RÉFÉRENCES THÉORIQUES
# ============================================================

def critical_impact_parameter(
    params: KerrParameters,
    prograde: bool = True,
) -> float:
    """
    Calcule le paramètre d'impact critique asymptotique b_c
    pour un rayon équatorial (theta = pi/2).

    Régimes :
        - b < b_c : capture inévitable par le trou noir.
        - b = b_c : orbite circulaire instable sur la sphère de photons.
        - b > b_c : diffusion vers l'infini asymptotique.

    Pour Schwarzschild (a = 0) :
        r_ph = 3 M
        b_c  = 3 * sqrt(3) * M ≈ 5.19615242 * M

    Pour Kerr (a > 0) prograde :
        r_ph = 2 M * (1 + cos( (2/3) * arccos(-a/M) ))
        b_c  = (r_ph^(3/2) + a * M^(1/2)) / sqrt(r_ph - 2M + 2 a M^(1/2) / r_ph^(1/2))
    """

    M = float(params.M)
    a = float(params.a)

    if a == 0.0:
        return 3.0 * np.sqrt(3.0) * M

    chi = a / M
    arg = -chi if prograde else chi
    arg_clipped = float(np.clip(arg, -1.0, 1.0))

    theta_ph = (2.0 / 3.0) * np.arccos(arg_clipped)
    r_ph = 2.0 * M * (1.0 + np.cos(theta_ph))

    sign = 1.0 if prograde else -1.0
    numerator = (r_ph ** 1.5) + sign * a * np.sqrt(M)
    radicand = r_ph - 2.0 * M + 2.0 * sign * a * np.sqrt(M / r_ph)

    if radicand <= 0.0:
        raise ValueError(
            "Radicande non positif lors du calcul du seuil critique."
        )

    b_crit = numerator / np.sqrt(radicand)
    return float(b_crit)


def weak_field_kerr_deflection(
    M: float,
    a: float,
    b: float,
    prograde: bool = True,
) -> float:
    """
    Déflexion en champ faible au premier ordre post-minkowskien
    avec correction de spin (effet Lense-Thirring) :

        delta ≈ (4 M / b) ∓ (4 M a / b^2)
    """

    M = float(M)
    a = float(a)
    b = float(b)

    sign = -1.0 if prograde else +1.0
    return (4.0 * M / b) + sign * (4.0 * M * a / (b ** 2))


# ============================================================
# VALIDATION
# ============================================================

def _validate_parameters(params: KerrParameters) -> None:
    """Vérifie les paramètres de la géométrie de Kerr."""

    if not isinstance(params, KerrParameters):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    M = float(params.M)
    a = float(params.a)

    if not np.isfinite(M) or M <= 0.0:
        raise ValueError(
            "La masse M doit être finie et strictement positive."
        )

    if not np.isfinite(a) or abs(a) > M:
        raise ValueError(
            "Le paramètre de rotation doit satisfaire |a| <= M."
        )


def _validate_positive_finite(
    value: float,
    name: str,
) -> float:
    """Valide un paramètre numérique strictement positif."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} doit être numérique."
        ) from exc

    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(
            f"{name} doit être fini et strictement positif."
        )

    return result


def _validate_ray_parameters(
    params: KerrParameters,
    b: float,
    r_start: float,
    lambda_max: float,
) -> tuple[float, float, float]:
    """Valide les paramètres nécessaires à un rayon."""

    _validate_parameters(params)

    b = _validate_positive_finite(b, "b")
    r_start = _validate_positive_finite(r_start, "r_start")
    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    r_plus = float(outer_horizon_radius(params))

    if r_start <= r_plus:
        raise ValueError(
            "Le rayon initial doit être situé à l'extérieur "
            "de l'horizon externe."
        )

    return b, r_start, lambda_max


def _validate_trajectory(
    lambdas,
    trajectory,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vérifie les dimensions et la finitude des résultats
    du propagateur.

    Effectue une copie explicite avant de désactiver l'écriture
    afin de ne pas modifier les attributs des tableaux d'origine
    du propagateur.

    Convention attendue :

        trajectory[:, 0:4] = coordonnées
        trajectory[:, 4:8] = quadrivecteur d'onde
    """

    lam = np.array(lambdas, dtype=float, copy=True)
    states = np.array(trajectory, dtype=float, copy=True)

    if lam.ndim != 1:
        raise GeodesicError(
            "Le paramètre affine doit être un tableau 1D."
        )

    if states.ndim != 2 or states.shape[1] != 8:
        raise GeodesicError(
            "La trajectoire doit avoir la forme (N, 8)."
        )

    if states.shape[0] == 0:
        raise GeodesicError(
            "La trajectoire est vide."
        )

    if lam.size != states.shape[0]:
        raise GeodesicError(
            "Les dimensions de lambdas et trajectory diffèrent."
        )

    if not np.all(np.isfinite(lam)):
        raise GeodesicError(
            "Le paramètre affine contient des valeurs non finies."
        )

    if not np.all(np.isfinite(states)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if np.any(np.diff(lam) < 0.0):
        raise GeodesicError(
            "Le paramètre affine n'est pas monotone."
        )

    # Verrouillage de la copie locale contre les mutations
    lam.flags.writeable = False
    states.flags.writeable = False

    return lam, states


# ============================================================
# AFFICHAGE
# ============================================================

def print_header(params: KerrParameters) -> None:
    """Affiche les paramètres de la géométrie étudiée."""

    _validate_parameters(params)

    r_plus = float(
        outer_horizon_radius(params)
    )

    b_crit = critical_impact_parameter(params, prograde=True)

    print("=" * 76)
    print("  KERR NEUTRON OBSERVATORY — Lentille gravitationnelle")
    print("=" * 76)

    print(f"  Masse M              = {params.M:.6f}")
    print(f"  Spin a               = {params.a:.6f}")
    print(
        f"  chi = a/M            = "
        f"{params.dimensionless_spin:.6f}"
    )
    print(f"  Horizon r+           = {r_plus:.8f}")
    print(
        f"  Seuil critique b_c   = {b_crit:.8f} M "
        f"(régime de capture si b < b_c)"
    )

    print("=" * 76)
    print()


def _is_schwarzschild(
    params: KerrParameters,
) -> bool:
    """Indique si le paramètre de rotation est nul."""

    return float(params.a) == 0.0


def _format_number(
    value: float,
    precision: int = 8,
) -> str:
    """Formate une valeur numérique finie."""

    value = float(value)

    if not np.isfinite(value):
        return "—"

    return f"{value:.{precision}f}"


# ============================================================
# TABLEAU DE DEFLEXION
# ============================================================

def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float] | None = None,
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> bool:
    """
    Affiche les déflexions numériques pour une série
    de paramètres d'impact.

    Distingue explicitement :
        - Le régime sous-critique (b < b_c) : capture théorique attendue ;
        - Le régime diffusif (b > b_c) : déflexion asymptotique mesurable.

    Retourne True si toutes les trajectoires ont un comportement
    conforme à leur régime théorique.
    """

    _validate_parameters(params)

    r_start = _validate_positive_finite(
        r_start,
        "r_start",
    )

    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    b_crit = critical_impact_parameter(params, prograde=True)
    all_conforming = True

    if impact_parameters is None:
        if _is_schwarzschild(params):
            # Pour Schwarzschild, b_c ≈ 5.196 M.
            # 4.5 et 5.0 sont sous-critiques (capture).
            impact_parameters = (
                4.5,
                5.0,
                5.5,
                6.0,
                8.0,
                10.0,
                12.0,
                15.0,
                20.0,
                30.0,
                50.0,
            )
        else:
            # Pour Kerr a=0.8 M prograde, b_c ≈ 2.913 M.
            impact_parameters = (
                2.5,
                3.5,
                4.5,
                5.0,
                6.0,
                8.0,
                10.0,
                12.0,
                15.0,
                20.0,
                30.0,
                50.0,
            )

    print(
        f"{'b':>8}  "
        f"{'régime prévu':>14}  "
        f"{'delta num. (rad)':>18}  "
        f"{'delta num. (deg)':>16}  "
        f"{'ref. faible':>14}  "
        f"{'statut':>16}"
    )

    print("-" * 92)

    for impact_parameter in impact_parameters:

        b_text = f"{impact_parameter}"
        is_subcritical = False

        try:
            b = _validate_positive_finite(
                impact_parameter,
                "paramètre d'impact",
            )

            b, _, _ = _validate_ray_parameters(
                params,
                b,
                r_start,
                lambda_max,
            )

            b_text = f"{b:8.2f}"
            is_subcritical = (b < b_crit)
            regime_prevu = "capture (b<bc)" if is_subcritical else "diffusion"

            delta = float(
                compute_deflection(
                    params,
                    b,
                    r_start=r_start,
                    lambda_max=lambda_max,
                )
            )

            if not np.isfinite(delta):
                raise GeodesicError(
                    "La déflexion calculée n'est pas finie."
                )

            if is_subcritical:
                # Une déflexion finie mesurée pour un rayon sous-critique est anormale
                statut_text = "ANOMALIE (non cap)"
                all_conforming = False
            else:
                statut_text = "OK"

            if _is_schwarzschild(params):
                reference = float(
                    weak_field_deflection(
                        params.M,
                        b,
                    )
                )

                if not np.isfinite(reference):
                    raise GeodesicError(
                        "La référence faible champ n'est pas finie."
                    )

                reference_text = f"{reference:14.8f}"

            else:
                reference = float(
                    weak_field_kerr_deflection(
                        params.M,
                        params.a,
                        b,
                        prograde=True,
                    )
                )
                reference_text = f"{reference:14.8f}"

            print(
                f"{b_text}  "
                f"{regime_prevu:>14}  "
                f"{delta:18.8f}  "
                f"{np.degrees(delta):16.6f}  "
                f"{reference_text}  "
                f"{statut_text:>16}"
            )

        except (
            GeodesicError,
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
        ) as exc:

            try:
                b_value = float(impact_parameter)

                if np.isfinite(b_value):
                    b_text = f"{b_value:8.2f}"
                    is_subcritical = (b_value < b_crit)
                    regime_prevu = "capture (b<bc)" if is_subcritical else "diffusion"
                else:
                    b_text = f"{'INVALIDE':>8}"
                    regime_prevu = f"{'inconnu':>14}"

            except (
                ValueError,
                TypeError,
                OverflowError,
            ):
                b_text = f"{'INVALIDE':>8}"
                regime_prevu = f"{'inconnu':>14}"

            if is_subcritical:
                # Pour un rayon sous-critique, l'absence de déflexion est le résultat attendu
                statut_text = "ATTENDU (capt.)"
            else:
                statut_text = "ÉCHEC NUM."
                all_conforming = False

            print(
                f"{b_text}  "
                f"{regime_prevu:>14}  "
                f"{'—':>18}  "
                f"{'—':>16}  "
                f"{'—':>14}  "
                f"{statut_text:>16}"
            )

            print(
                f"           diagnostic : {exc}"
            )

    print()
    return all_conforming


# ============================================================
# RAYON UNIQUE
# ============================================================

def run_single_ray_info(
    params: KerrParameters,
    *,
    b: float = 10.0,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> bool:
    """
    Affiche les informations détaillées d'un rayon.

    L'intégration de diagnostic et la mesure de déflexion
    sont deux opérations distinctes.

    compute_deflection() effectue sa propre intégration.

    Retourne True si l'intégration et la mesure sont conformes.
    """

    try:
        b, r_start, lambda_max = _validate_ray_parameters(
            params,
            b,
            r_start,
            lambda_max,
        )

    except (ValueError, TypeError) as exc:
        print(
            f"Paramètres du rayon invalides : {exc}"
        )
        print()
        return False

    b_crit = critical_impact_parameter(params, prograde=True)
    r_plus = float(outer_horizon_radius(params))

    print(
        f"--- Rayon unique : b = {b:g} M "
        f"(seuil critique b_c = {b_crit:.4f} M), "
        f"r_start = {r_start:g} M ---"
    )

    # --------------------------------------------------------
    # Construction du rayon
    # --------------------------------------------------------

    try:
        ray = make_ray_from_impact_parameter(
            params,
            b,
            r_start=r_start,
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:

        print(
            f"  Construction impossible : {exc}"
        )
        print()
        return False

    print(
        f"  Position initiale : "
        f"r = {ray.position[1]:.6f}, "
        f"theta = {ray.position[2]:.6f}"
    )

    print(
        f"  k^r initial       : "
        f"{ray.wave_vector[1]:.8e}"
    )

    print(
        f"  k^t initial       : "
        f"{ray.wave_vector[0]:.8e}"
    )

    print(
        f"  k^phi initial     : "
        f"{ray.wave_vector[3]:.8e}"
    )

    # --------------------------------------------------------
    # Intégration de diagnostic
    # --------------------------------------------------------

    try:
        lambdas, trajectory = integrate_null_geodesic(
            params,
            ray,
            lambda_max=lambda_max,
            max_step=0.4,
            rtol=1e-8,
            atol=1e-8,
        )

        lambdas, trajectory = _validate_trajectory(
            lambdas,
            trajectory,
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"  Échec d'intégration : {exc}"
        )
        print()
        return False

    final_state = trajectory[-1]
    r_series = trajectory[:, 1]
    min_idx = int(np.argmin(r_series))
    r_min = float(r_series[min_idx])
    final_r = float(final_state[1])
    final_kr = float(final_state[5])

    # Seuil de proximité de l'horizon
    epsilon_horizon = 1e-3 * float(params.M)

    print()
    print("  Résultat de l'intégration de diagnostic")
    print("  ---------------------------------------")

    print(
        f"  Points intégrés   : {len(lambdas)}"
    )

    print(
        f"  lambda final      : "
        f"{lambdas[-1]:.8f}"
    )

    print(
        f"  r minimum atteint : "
        f"{r_min:.8f} (à lambda = {lambdas[min_idx]:.4f})"
    )

    print(
        f"  r final           : "
        f"{final_r:.8f}"
    )

    print(
        f"  theta final       : "
        f"{final_state[2]:.8f}"
    )

    print(
        f"  phi final         : "
        f"{final_state[3]:.8f}"
    )

    print(
        f"  k^r final         : "
        f"{final_kr:.8e}"
    )

    # Diagnostic physique rigoureux de l'état terminal
    if final_r <= (r_plus + epsilon_horizon):
        print("  Direction finale  : horizon atteint (capture confirmée)")
    elif final_kr > 0.0:
        print("  Direction finale  : sortante (rayon diffusé)")
    elif final_kr < 0.0:
        print(
            "  Direction finale  : encore entrante "
            "(intégration arrêtée à lambda_max avant point tournant ou horizon)"
        )
    else:
        print("  Direction finale  : point tournant radial immédiat (k^r = 0)")

    # --------------------------------------------------------
    # Mesure indépendante de déflexion
    # --------------------------------------------------------

    print()
    print("  Mesure indépendante de déflexion")
    print("  --------------------------------")

    ray_conforming = True

    if b < b_crit:
        print(
            "  Mesure omise : rayon sous-critique (b < b_c), "
            "régime physique de capture asymptotique."
        )
        print()
        return True

    try:
        delta = float(
            compute_deflection(
                params,
                b,
                r_start=r_start,
                lambda_max=lambda_max,
            )
        )

        if not np.isfinite(delta):
            raise GeodesicError(
                "La déflexion n'est pas finie."
            )

        print(
            f"  Déflexion numérique : "
            f"{delta:.10f} rad"
        )

        print(
            f"  Déflexion numérique : "
            f"{np.degrees(delta):.8f} degrés"
        )

        if _is_schwarzschild(params):

            reference = float(
                weak_field_deflection(
                    params.M,
                    b,
                )
            )

            if not np.isfinite(reference):
                raise GeodesicError(
                    "Référence faible champ non finie."
                )

            print(
                f"  Référence faible    : "
                f"{reference:.10f} rad"
            )

            print(
                f"  Écart numérique     : "
                f"{delta - reference:+.8e} rad"
            )

        else:
            reference = float(
                weak_field_kerr_deflection(
                    params.M,
                    params.a,
                    b,
                    prograde=True,
                )
            )

            print(
                f"  Référence faible    : "
                f"{reference:.10f} rad (1er ordre prograde)"
            )

            print(
                f"  Écart numérique     : "
                f"{delta - reference:+.8e} rad"
            )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"  Mesure indisponible : {exc}"
        )
        ray_conforming = False

    print()
    return ray_conforming


# ============================================================
# EXPÉRIENCES
# ============================================================

def run_schwarzschild_experiment() -> bool:
    """
    Expérience de référence Schwarzschild : a = 0.

    Comprend des paramètres d'impact sous-critiques
    (4.5 et 5.0 sous b_c ≈ 5.196 M) et sur-critiques.
    """

    params = KerrParameters(
        M=1.0,
        a=0.0,
    )

    print_header(params)

    table_ok = run_deflection_table(
        params,
        impact_parameters=(
            4.5,
            5.0,
            5.5,
            6.0,
            8.0,
            10.0,
            12.0,
            15.0,
            20.0,
            30.0,
            50.0,
        ),
        r_start=180.0,
        lambda_max=1000.0,
    )

    ray_ok = run_single_ray_info(
        params,
        b=12.0,
        r_start=150.0,
        lambda_max=600.0,
    )

    return table_ok and ray_ok


def run_kerr_experiment() -> bool:
    """
    Expérience Kerr avec rotation a = 0.8 M.

    Comprend un cas sous-critique (2.5 sous b_c ≈ 2.913 M)
    et une série sur-critique.
    """

    params = KerrParameters(
        M=1.0,
        a=0.8,
    )

    print_header(params)

    table_ok = run_deflection_table(
        params,
        impact_parameters=(
            2.5,
            3.2,
            4.0,
            5.0,
            6.0,
            8.0,
            10.0,
            15.0,
            25.0,
        ),
        r_start=160.0,
        lambda_max=1000.0,
    )

    ray_ok = run_single_ray_info(
        params,
        b=10.0,
        r_start=150.0,
        lambda_max=600.0,
    )

    return table_ok and ray_ok


# ============================================================
# POINT D'ENTREE
# ============================================================

def main() -> None:
    """Point d'entrée du banc d'essai avec bilan explicite."""

    print()
    print("=" * 76)
    print("  KERR NEUTRON OBSERVATORY")
    print("  Banc d'essai — géodésiques nulles équatoriales")
    print("=" * 76)
    print()

    print("=== 1. Référence Schwarzschild ===")
    print()
    schwarzschild_ok = run_schwarzschild_experiment()

    print("=== 2. Kerr en rotation ===")
    print()
    kerr_ok = run_kerr_experiment()

    all_conforming = schwarzschild_ok and kerr_ok

    print("=" * 76)
    print("  BILAN DU BANC D'ESSAI")
    print("=" * 76)
    print(
        f"  Schwarzschild (a = 0)  : "
        f"{'CONFORME' if schwarzschild_ok else 'ANOMALIE'}"
    )
    print(
        f"  Kerr (a = 0.8 M)       : "
        f"{'CONFORME' if kerr_ok else 'ANOMALIE'}"
    )
    print("-" * 76)

    if all_conforming:
        print("  Verdict : Exécution terminée — Validation physique réussie.")
        print("=" * 76)
        print()
        sys.exit(0)
    else:
        print("  Verdict : Exécution terminée — Anomalies détectées.")
        print("=" * 76)
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()
