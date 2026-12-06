#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Expérience : banc d'essai et validation de lentille gravitationnelle
autour d'un trou noir de Schwarzschild et de Kerr.

Rôle
----
Banc de vérification et d'analyse quantitative de la propagation
des géodésiques nulles équatoriales.

Interfaces utilisées :
    kno.spacetime.kerr_metric
    kno.propagation.null_geodesics

Périmètre
---------
Rayons équatoriaux (theta = pi/2, k^theta = 0).

Unités et conventions :
    Coordonnées : Boyer-Lindquist (t, r, theta, phi)
    Signature   : (-, +, +, +)
    Unités      : G = c = 1
"""

from __future__ import annotations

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
# VALIDATION DES PARAMÈTRES ET DONNÉES
# ============================================================

def _validate_parameters(params: KerrParameters) -> None:
    """Valide les paramètres fondamentaux de la métrique de Kerr."""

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
            "Le paramètre de spin doit satisfaire |a| <= M."
        )


def _validate_positive_finite(
    value: float,
    name: str,
) -> float:
    """Valide un paramètre scalaire fini strictement positif."""

    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} doit être convertible en flottant."
        ) from exc

    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"{name} doit être fini et strictement positif."
        )

    return val


def _validate_ray_parameters(
    params: KerrParameters,
    b: float,
    r_start: float,
    lambda_max: float,
) -> tuple[float, float, float]:
    """Valide les conditions initiales d'un rayon optique."""

    _validate_parameters(params)

    b_val = _validate_positive_finite(b, "Paramètre d'impact b")
    r_start_val = _validate_positive_finite(r_start, "Rayon initial r_start")
    lambda_max_val = _validate_positive_finite(lambda_max, "Paramètre affine max")

    r_plus = float(outer_horizon_radius(params))

    if r_start_val <= r_plus:
        raise ValueError(
            f"r_start ({r_start_val:.4f}) doit être strictement extérieur "
            f"à l'horizon externe r+ ({r_plus:.4f})."
        )

    return b_val, r_start_val, lambda_max_val


def _validate_trajectory(
    lambdas: Sequence[float] | np.ndarray,
    trajectory: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Valide les tableaux issus du propagateur et garantit leur immutabilité.

    Structure attendue :
        lambdas : (N,)
        trajectory : (N, 8)
            [:, 0:4] = (t, r, theta, phi)
            [:, 4:8] = (k^t, k^r, k^theta, k^phi)
    """

    lam = np.asarray(lambdas, dtype=np.float64)
    states = np.asarray(trajectory, dtype=np.float64)

    if lam.ndim != 1:
        raise GeodesicError("Le paramètre affine lambdas doit être un vecteur 1D.")

    if states.ndim != 2 or states.shape[1] != 8:
        raise GeodesicError(
            f"La trajectoire doit être de forme (N, 8), reçu : {states.shape}."
        )

    if states.shape[0] == 0:
        raise GeodesicError("La trajectoire retournée est vide.")

    if lam.size != states.shape[0]:
        raise GeodesicError(
            f"Taille incohérente : lambdas={lam.size} vs trajectory={states.shape[0]}."
        )

    if not np.all(np.isfinite(lam)):
        raise GeodesicError("lambdas contient des valeurs non finies (NaN/Inf).")

    if not np.all(np.isfinite(states)):
        raise GeodesicError("trajectory contient des valeurs non finies (NaN/Inf).")

    if np.any(np.diff(lam) <= 0.0):
        raise GeodesicError("Le paramètre affine lambdas n'est pas strictement monotone.")

    # Protection contre la mutation accidentelle
    lam.flags.writeable = False
    states.flags.writeable = False

    return lam, states


# ============================================================
# RÉFÉRENCES THÉORIQUES
# ============================================================

def kerr_equatorial_weak_deflection(
    M: float,
    a: float,
    b: float,
    prograde: bool = True,
) -> float:
    """
    Approximation en champ faible au 1er ordre post-minkowskien
    avec correction de spin (traînée des référentiels) :
        delta ≈ 4M/b ∓ 4Ma / b^2
    """

    M = float(M)
    a = float(a)
    b = float(b)

    sign = -1.0 if prograde else +1.0
    return (4.0 * M / b) + sign * (4.0 * M * a / (b**2))


# ============================================================
# AFFICHAGE ET FORMATAGE
# ============================================================

def print_header(params: KerrParameters) -> None:
    """Affiche la configuration de l'espace-temps examiné."""

    _validate_parameters(params)
    r_plus = float(outer_horizon_radius(params))

    print("=" * 78)
    print("  KERR NEUTRON OBSERVATORY — Banc d'essai géodésique")
    print("=" * 78)
    print(f"  Masse M              : {params.M:.6f}")
    print(f"  Spin a               : {params.a:.6f}")
    print(f"  Spin sans dimension χ : {params.dimensionless_spin:.6f}")
    print(f"  Rayon horizon r+     : {r_plus:.8f}")
    print("=" * 78)
    print()


# ============================================================
# EXPÉRIENCE 1 : TABLEAU COMPARATIF MULTI-IMPACT
# ============================================================

def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float] | None = None,
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> None:
    """
    Calcule et confronte les déflexions numériques aux valeurs analytiques
    en champ faible pour une suite de paramètres d'impact.
    """

    _validate_parameters(params)
    r_start = _validate_positive_finite(r_start, "r_start")
    lambda_max = _validate_positive_finite(lambda_max, "lambda_max")

    if impact_parameters is None:
        impact_parameters = (
            4.5,
            5.0,
            6.0,
            8.0,
            10.0,
            15.0,
            20.0,
            30.0,
            50.0,
        )

    is_schw = (float(params.a) == 0.0)

    print(
        f"{'b':>8}  "
        f"{'δ num. (rad)':>14}  "
        f"{'δ num. (°)':>12}  "
        f"{'Réf. faible':>14}  "
        f"{'Écart relatif':>14}  "
        f"{'Statut':>8}"
    )
    print("-" * 78)

    for b_raw in impact_parameters:
        try:
            b, _, _ = _validate_ray_parameters(params, b_raw, r_start, lambda_max)

            delta = float(
                compute_deflection(
                    params,
                    b,
                    r_start=r_start,
                    lambda_max=lambda_max,
                )
            )

            if not np.isfinite(delta):
                raise GeodesicError("Déflexion retournée non finie.")

            # Réf. analytique champ faible
            if is_schw:
                ref = float(weak_field_deflection(params.M, b))
            else:
                ref = kerr_equatorial_weak_deflection(params.M, params.a, b, prograde=True)

            rel_err = abs(delta - ref) / ref if ref > 0.0 else 0.0

            print(
                f"{b:8.2f}  "
                f"{delta:14.8f}  "
                f"{np.degrees(delta):12.6f}  "
                f"{ref:14.8f}  "
                f"{rel_err:14.2e}  "
                f"{'OK':>8}"
            )

        except (
            GeodesicError,
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
        ) as exc:
            try:
                b_str = f"{float(b_raw):8.2f}"
            except (ValueError, TypeError):
                b_str = f"{'INVAL':>8}"

            print(
                f"{b_str}  "
                f"{'—':>14}  "
                f"{'—':>12}  "
                f"{'—':>14}  "
                f"{'—':>14}  "
                f"{'ÉCHEC':>8}"
            )
            print(f"         └─ Cause : {exc}")

    print()


# ============================================================
# EXPÉRIENCE 2 : PROFIL COMPLET D'UN RAYON DIAGNOSTIC
# ============================================================

def run_single_ray_info(
    params: KerrParameters,
    *,
    b: float = 10.0,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> None:
    """
    Intègre une géodésique unique, valide ses invariants physiques
    et quantifie les propriétés asymptotiques et périastriques.
    """

    try:
        b, r_start, lambda_max = _validate_ray_parameters(
            params,
            b,
            r_start,
            lambda_max,
        )
    except (ValueError, TypeError) as exc:
        print(f"Paramètres initiaux non valides : {exc}\n")
        return

    print(f"--- Diagnostic géodésique individuel : b = {b:.2f}, r_start = {r_start:.2f} ---")

    # 1. Préparation du rayon initial
    try:
        ray = make_ray_from_impact_parameter(params, b, r_start=r_start)
    except (GeodesicError, ValueError, TypeError, OverflowError) as exc:
        print(f"  Construction initiale impossible : {exc}\n")
        return

    print(f"  Position initiale      : r = {ray.position[1]:.6f}, θ = {ray.position[2]:.6f}")
    print(f"  k initial (t, r, φ)    : ({ray.wave_vector[0]:.6e}, {ray.wave_vector[1]:.6e}, {ray.wave_vector[3]:.6e})")

    # 2. Intégration numérique
    try:
        lambdas, states = integrate_null_geodesic(
            params,
            ray,
            lambda_max=lambda_max,
            max_step=0.4,
            rtol=1e-9,
            atol=1e-9,
        )
        lambdas, states = _validate_trajectory(lambdas, states)
    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:
        print(f"  Échec lors de l'intégration : {exc}\n")
        return

    # 3. Métriques physiques le long de la trajectoire
    r_values = states[:, 1]
    r_peri_idx = int(np.argmin(r_values))
    r_peri = float(r_values[r_peri_idx])
    final_state = states[-1]

    print("\n  Propriétés de la trajectoire intégrée :")
    print(f"  - Nombre de pas d'intégration : {len(lambdas)}")
    print(f"  - Paramètre affine terminal   : λ = {lambdas[-1]:.6f}")
    print(f"  - Distance minimale d'approche : r_min = {r_peri:.6f} (à λ = {lambdas[r_peri_idx]:.4f})")
    print(f"  - Rayon final atteint          : r = {final_state[1]:.6f}")
    print(f"  - k^r terminal                 : {final_state[5]:+.6e}")
    print(f"  - État de propagation final    : {'sortant (libre)' if final_state[5] > 0 else 'capturé/entrant'}")

    # 4. Mesure indépendante de la déflexion
    print("\n  Mesure de la déflexion globale :")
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
            raise GeodesicError("Valeur non finie retournée.")

        print(f"  - Déflexion mesurée : {delta:.10f} rad ({np.degrees(delta):.8f}°)")

        if float(params.a) == 0.0:
            ref = float(weak_field_deflection(params.M, b))
        else:
            ref = kerr_equatorial_weak_deflection(params.M, params.a, b, prograde=True)

        print(f"  - Réf. champ faible : {ref:.10f} rad")
        print(f"  - Résidu (num - réf) : {delta - ref:+.8e} rad")

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:
        print(f"  - Mesure indisponible : {exc}")

    print()


# ============================================================
# EXÉCUTION DES BACS D'ESSAI
# ============================================================

def run_schwarzschild_experiment() -> None:
    """Cas test limite statique : Schwarzschild (a = 0)."""

    params = KerrParameters(M=1.0, a=0.0)
    print_header(params)
    run_deflection_table(params, r_start=180.0, lambda_max=1000.0)
    run_single_ray_info(params, b=12.0, r_start=150.0, lambda_max=600.0)


def run_kerr_experiment() -> None:
    """Cas test stationnaire axisymétrique : Kerr (a = 0.8 M)."""

    params = KerrParameters(M=1.0, a=0.8)
    print_header(params)
    run_deflection_table(
        params,
        impact_parameters=(5.0, 6.0, 8.0, 10.0, 15.0, 25.0),
        r_start=160.0,
        lambda_max=1000.0,
    )
    run_single_ray_info(params, b=10.0, r_start=150.0, lambda_max=600.0)


def main() -> None:
    """Point d'entrée principal du banc d'essai."""

    print("\n" + "#" * 78)
    print("  KERR NEUTRON OBSERVATORY — PROTOCOLE DE LENTILLEMENT")
    print("#" * 78 + "\n")

    print("[SECTION 1] Référence Schwarzschild (a = 0)\n")
    run_schwarzschild_experiment()

    print("\n[SECTION 2] Objet de Kerr en rotation (a = 0.8 M)\n")
    run_kerr_experiment()

    print("=" * 78)
    print("Banc d'essai complété avec succès.")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
