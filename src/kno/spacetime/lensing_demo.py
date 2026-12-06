#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Banc d'essai et d'audit physique des géodésiques nulles équatoriales.

Rôle
----
Validation quantitative de la propagation géodésique et de la déflexion
autour d'objets compacts (Schwarzschild et Kerr).

Audit physique instrumenté :
    1. Conservation de l'énergie de Killing E = -k_t.
    2. Conservation du moment cinétique axial L_z = k_phi.
    3. Respect de la contrainte hamiltonienne de nullité g_uv k^u k^v = 0.
    4. Confinement dans le plan équatorial (theta = pi/2, k^theta = 0).
    5. Cohérence dynamique aux abords immédiats du seuil critique (b_c).

Interfaces requises :
    kno.spacetime.kerr_metric
    kno.propagation.null_geodesics

Conventions :
    Coordonnées : Boyer-Lindquist (t, r, theta, phi)
    Signature   : (-, +, +, +)
    Unités      : G = c = 1
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass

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
# STRUCTURES DE DIAGNOSTIC PHYSIQUE
# ============================================================

@dataclass(frozen=True)
class TrajectoryAudit:
    """Bilan quantitatif de la conservation des invariants sur une géodésique."""

    max_energy_drift: float
    max_lz_drift: float
    max_null_constraint_drift: float
    max_theta_deviation: float
    max_k_theta: float
    r_min: float
    final_r: float
    final_kr: float
    is_physically_valid: bool
    diagnostic_message: str


# ============================================================
# SEUILS CRITIQUES ET RÉFÉRENCES ANALYTIQUES
# ============================================================

def photon_sphere_radius(params: KerrParameters, prograde: bool = True) -> float:
    """
    Calcule le rayon équatorial de l'orbite circulaire de photons r_ph.

    - Schwarzschild (a = 0) : r_ph = 3 M
    - Kerr (a > 0) prograde : r_ph = 2 M (1 + cos( (2/3) arccos(-a/M) ))
    """
    M = float(params.M)
    a = float(params.a)

    if a == 0.0:
        return 3.0 * M

    chi = a / M
    arg = -chi if prograde else chi
    arg_clipped = float(np.clip(arg, -1.0, 1.0))
    theta_ph = (2.0 / 3.0) * np.arccos(arg_clipped)

    return float(2.0 * M * (1.0 + np.cos(theta_ph)))


def critical_impact_parameter(params: KerrParameters, prograde: bool = True) -> float:
    """
    Calcule le paramètre d'impact critique asymptotique b_c
    pour un rayon équatorial (theta = pi/2).

    - b < b_c : capture inévitable par le trou noir.
    - b = b_c : instabilité asymptotique sur la sphère de photons.
    - b > b_c : diffusion vers l'infini asymptotique.
    """
    M = float(params.M)
    a = float(params.a)

    if a == 0.0:
        return float(3.0 * np.sqrt(3.0) * M)

    r_ph = photon_sphere_radius(params, prograde=prograde)
    sign = 1.0 if prograde else -1.0

    numerator = (r_ph ** 1.5) + sign * a * np.sqrt(M)
    radicand = r_ph - 2.0 * M + 2.0 * sign * a * np.sqrt(M / r_ph)

    if radicand <= 0.0:
        raise ValueError("Radicande non physique lors du calcul de b_c.")

    return float(numerator / np.sqrt(radicand))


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
    M_val = float(M)
    a_val = float(a)
    b_val = float(b)

    sign = -1.0 if prograde else +1.0
    return (4.0 * M_val / b_val) + sign * (4.0 * M_val * a_val / (b_val ** 2))


# ============================================================
# VALIDATION DES PARAMÈTRES ET TABLEAUX
# ============================================================

def _validate_parameters(params: KerrParameters) -> None:
    """Vérifie l'intégrité des paramètres de Kerr."""
    if not isinstance(params, KerrParameters):
        raise TypeError("params doit être une instance de KerrParameters.")

    M = float(params.M)
    a = float(params.a)

    if not np.isfinite(M) or M <= 0.0:
        raise ValueError("La masse M doit être finie et strictement positive.")

    if not np.isfinite(a) or abs(a) > M:
        raise ValueError("Le spin doit satisfaire |a| <= M.")


def _validate_positive_finite(value: float, name: str) -> float:
    """Valide un paramètre scalaire fini strictement positif."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être numérique.") from exc

    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} doit être fini et strictement positif.")

    return result


def _validate_ray_parameters(
    params: KerrParameters,
    b: float,
    r_start: float,
    lambda_max: float,
) -> tuple[float, float, float]:
    """Valide les conditions initiales d'un rayon géodésique."""
    _validate_parameters(params)

    b_val = _validate_positive_finite(b, "Paramètre d'impact b")
    r_start_val = _validate_positive_finite(r_start, "r_start")
    lambda_max_val = _validate_positive_finite(lambda_max, "lambda_max")

    r_plus = float(outer_horizon_radius(params))
    if r_start_val <= r_plus:
        raise ValueError(
            f"r_start ({r_start_val:.4f}) doit être extérieur à l'horizon ({r_plus:.4f})."
        )

    return b_val, r_start_val, lambda_max_val


def _validate_trajectory(
    lambdas: Sequence[float] | np.ndarray,
    trajectory: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vérifie les dimensions et la finitude des résultats du propagateur.
    Garantit l'immutabilité des tableaux par copie explicite.
    """
    lam = np.array(lambdas, dtype=np.float64, copy=True)
    states = np.array(trajectory, dtype=np.float64, copy=True)

    if lam.ndim != 1:
        raise GeodesicError("Le paramètre affine lambdas doit être un vecteur 1D.")

    if states.ndim != 2 or states.shape[1] != 8:
        raise GeodesicError("La trajectoire doit être un tableau 2D de forme (N, 8).")

    if states.shape[0] == 0:
        raise GeodesicError("La trajectoire intégrée est vide.")

    if lam.size != states.shape[0]:
        raise GeodesicError("Incohérence de dimension entre lambdas et trajectory.")

    if not np.all(np.isfinite(lam)):
        raise GeodesicError("lambdas contient des valeurs non finies.")

    if not np.all(np.isfinite(states)):
        raise GeodesicError("states contient des valeurs non finies.")

    if np.any(np.diff(lam) <= 0.0):
        raise GeodesicError("Le paramètre affine n'est pas strictement croissant.")

    lam.flags.writeable = False
    states.flags.writeable = False

    return lam, states


# ============================================================
# AUDIT PHYSIQUE DES INVARIANTS GÉODÉSIQUES
# ============================================================

def audit_equatorial_invariants(
    params: KerrParameters,
    trajectory: np.ndarray,
    *,
    tol_energy: float = 1e-4,
    tol_lz: float = 1e-4,
    tol_null: float = 1e-4,
    tol_theta: float = 1e-6,
) -> TrajectoryAudit:
    """
    Évalue point par point la conservation des intégrales premières
    et de la condition de nullité le long de la trajectoire équatoriale.
    """
    M = float(params.M)
    a = float(params.a)

    r = trajectory[:, 1]
    theta = trajectory[:, 2]
    kt = trajectory[:, 4]
    kr = trajectory[:, 5]
    ktheta = trajectory[:, 6]
    kphi = trajectory[:, 7]

    delta = r**2 - 2.0 * M * r + a**2

    # Composantes métriques équatoriales (theta = pi/2)
    g_tt = -(1.0 - 2.0 * M / r)
    g_tphi = -2.0 * M * a / r
    g_phiphi = r**2 + a**2 + (2.0 * M * a**2 / r)
    g_rr = r**2 / delta

    # Invariants de Killing
    # E = -k_t = -(g_tt k^t + g_tphi k^phi)
    E_series = -(g_tt * kt + g_tphi * kphi)
    # L_z = k_phi = g_tphi k^t + g_phiphi k^phi
    Lz_series = g_tphi * kt + g_phiphi * kphi

    E0 = E_series[0]
    Lz0 = Lz_series[0]

    drift_E = np.max(np.abs((E_series - E0) / E0))
    drift_Lz = np.max(np.abs((Lz_series - Lz0) / Lz0)) if abs(Lz0) > 1e-12 else np.max(np.abs(Lz_series - Lz0))

    # Contrainte de genre nul : g_uv k^u k^v = 0
    norm_sq = g_tt * (kt**2) + 2.0 * g_tphi * kt * kphi + g_phiphi * (kphi**2) + g_rr * (kr**2)
    scale = np.abs(g_tt) * (kt**2) + g_phiphi * (kphi**2) + g_rr * (kr**2)
    null_residuals = np.abs(norm_sq) / np.maximum(scale, 1e-12)
    max_null_drift = float(np.max(null_residuals))

    # Écart au plan équatorial
    max_theta_dev = float(np.max(np.abs(theta - (np.pi / 2.0))))
    max_ktheta = float(np.max(np.abs(ktheta)))

    r_min = float(np.min(r))
    final_r = float(r[-1])
    final_kr = float(kr[-1])

    is_valid = bool(
        drift_E <= tol_energy
        and drift_Lz <= tol_lz
        and max_null_drift <= tol_null
        and max_theta_dev <= tol_theta
    )

    diagnostic = (
        "Invariants conservés"
        if is_valid
        else f"Dérive détectée (dE={drift_E:.2e}, dLz={drift_Lz:.2e}, null={max_null_drift:.2e})"
    )

    return TrajectoryAudit(
        max_energy_drift=float(drift_E),
        max_lz_drift=float(drift_Lz),
        max_null_constraint_drift=max_null_drift,
        max_theta_deviation=max_theta_dev,
        max_k_theta=max_ktheta,
        r_min=r_min,
        final_r=final_r,
        final_kr=final_kr,
        is_physically_valid=is_valid,
        diagnostic_message=diagnostic,
    )


# ============================================================
# AUDIT DU SEUIL CRITIQUE (b ≈ b_c)
# ============================================================

def audit_critical_threshold_behavior(
    params: KerrParameters,
    *,
    r_start: float = 160.0,
    lambda_max: float = 800.0,
    relative_delta: float = 1e-3,
) -> bool:
    """
    Vérifie la cohérence physique immédiate de part et d'autre du seuil critique b_c :
      1. b = b_c * (1 - eps) : capture sous-critique (pénétration vers l'horizon sans point tournant sortant).
      2. b = b_c * (1 + eps) : diffusion sur-critique avec point tournant proche de r_ph.
    """
    b_c = critical_impact_parameter(params, prograde=True)
    r_ph = photon_sphere_radius(params, prograde=True)
    r_plus = float(outer_horizon_radius(params))

    print(f"  Audit de cohérence au seuil critique : b_c = {b_c:.6f} M, r_ph = {r_ph:.6f} M")

    # 1. Cas sous-critique
    b_sub = b_c * (1.0 - relative_delta)
    sub_ok = False
    try:
        ray_sub = make_ray_from_impact_parameter(params, b_sub, r_start=r_start)
        _, traj_sub = integrate_null_geodesic(params, ray_sub, lambda_max=lambda_max, max_step=0.4)
        _, traj_sub = _validate_trajectory(_, traj_sub)
        r_final_sub = traj_sub[-1, 1]
        kr_final_sub = traj_sub[-1, 5]

        # La trajectoire doit être en absorption vers l'horizon
        sub_ok = (r_final_sub < r_ph) and (kr_final_sub < 0.0 or r_final_sub <= r_plus + 0.1 * params.M)
        print(f"    - Sous-critique (b = {b_sub:.6f}) : r_final = {r_final_sub:.4f} M (kr_final = {kr_final_sub:+.2e}) -> {'CAPTURE CONFIRMÉE' if sub_ok else 'ANOMALIE'}")
    except Exception as exc:
        print(f"    - Sous-critique (b = {b_sub:.6f}) : ÉCHEC TECHNIQUE ({exc})")

    # 2. Cas sur-critique
    b_sup = b_c * (1.0 + relative_delta)
    sup_ok = False
    try:
        ray_sup = make_ray_from_impact_parameter(params, b_sup, r_start=r_start)
        _, traj_sup = integrate_null_geodesic(params, ray_sup, lambda_max=lambda_max, max_step=0.4)
        _, traj_sup = _validate_trajectory(_, traj_sup)
        r_min_sup = np.min(traj_sup[:, 1])
        kr_final_sup = traj_sup[-1, 5]

        # Le rayon doit rebondir légèrement au-dessus de r_ph et repartir vers l'extérieur
        sup_ok = (r_min_sup > r_plus) and (abs(r_min_sup - r_ph) / r_ph < 0.15) and (kr_final_sup > 0.0)
        print(f"    - Sur-critique  (b = {b_sup:.6f}) : r_min = {r_min_sup:.4f} M (r_ph = {r_ph:.4f} M, kr_final = {kr_final_sup:+.2e}) -> {'DIFFUSION CONFIRMÉE' if sup_ok else 'ANOMALIE'}")
    except Exception as exc:
        print(f"    - Sur-critique  (b = {b_sup:.6f}) : ÉCHEC TECHNIQUE ({exc})")

    print()
    return sub_ok and sup_ok


# ============================================================
# AFFICHAGE ET EXÉCUTION DES BACS D'ESSAI
# ============================================================

def print_header(params: KerrParameters) -> None:
    """Affiche les propriétés physiques de l'espace-temps testé."""
    _validate_parameters(params)

    r_plus = float(outer_horizon_radius(params))
    r_ph = photon_sphere_radius(params, prograde=True)
    b_crit = critical_impact_parameter(params, prograde=True)

    print("=" * 80)
    print("  KERR NEUTRON OBSERVATORY — Lentille gravitationnelle & Audit physique")
    print("=" * 80)
    print(f"  Masse M              = {params.M:.6f}")
    print(f"  Spin a               = {params.a:.6f}")
    print(f"  Spin chi = a/M       = {params.dimensionless_spin:.6f}")
    print(f"  Horizon externe r+   = {r_plus:.8f} M")
    print(f"  Sphère photons r_ph  = {r_ph:.8f} M")
    print(f"  Seuil critique b_c   = {b_crit:.8f} M")
    print("=" * 80)
    print()


def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float],
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> bool:
    """
    Exécute le tableau de déflexion en partitionnant les régimes
    et en vérifiant la compatibilité physique.
    """
    _validate_parameters(params)
    r_start = _validate_positive_finite(r_start, "r_start")
    lambda_max = _validate_positive_finite(lambda_max, "lambda_max")

    b_crit = critical_impact_parameter(params, prograde=True)
    is_schw = (float(params.a) == 0.0)
    all_conforming = True

    print(
        f"{'b':>8}  "
        f"{'régime prévu':>14}  "
        f"{'delta num. (rad)':>18}  "
        f"{'delta num. (deg)':>16}  "
        f"{'ref. faible':>14}  "
        f"{'statut':>16}"
    )
    print("-" * 92)

    for b_raw in impact_parameters:
        try:
            b = _validate_positive_finite(b_raw, "paramètre d'impact")
            b, _, _ = _validate_ray_parameters(params, b, r_start, lambda_max)
            is_subcritical = (b < b_crit)
            regime_prevu = "capture (b<bc)" if is_subcritical else "diffusion"

            delta = float(compute_deflection(params, b, r_start=r_start, lambda_max=lambda_max))

            if not np.isfinite(delta):
                raise GeodesicError("Déflexion retournée non finie.")

            if is_subcritical:
                statut_text = "ANOMALIE (diff)"
                all_conforming = False
            else:
                statut_text = "OK"

            ref = (
                float(weak_field_deflection(params.M, b))
                if is_schw
                else float(weak_field_kerr_deflection(params.M, params.a, b, prograde=True))
            )

            print(
                f"{b:8.2f}  "
                f"{regime_prevu:>14}  "
                f"{delta:18.8f}  "
                f"{np.degrees(delta):16.6f}  "
                f"{ref:14.8f}  "
                f"{statut_text:>16}"
            )

        except (GeodesicError, ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            b_val = float(b_raw)
            is_sub = (b_val < b_crit)
            regime_prevu = "capture (b<bc)" if is_sub else "diffusion"

            if is_sub:
                statut_text = "ATTENDU (capt.)"
            else:
                statut_text = "ÉCHEC NUM."
                all_conforming = False

            print(
                f"{b_val:8.2f}  "
                f"{regime_prevu:>14}  "
                f"{'—':>18}  "
                f"{'—':>16}  "
                f"{'—':>14}  "
                f"{statut_text:>16}"
            )
            print(f"           diagnostic : {exc}")

    print()
    return all_conforming


def run_single_ray_audit(
    params: KerrParameters,
    *,
    b: float,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> bool:
    """
    Intègre un rayon unique et réalise l'audit d'intégrité de ses invariants.
    """
    try:
        b, r_start, lambda_max = _validate_ray_parameters(params, b, r_start, lambda_max)
    except (ValueError, TypeError) as exc:
        print(f"Paramètres invalides : {exc}\n")
        return False

    b_crit = critical_impact_parameter(params, prograde=True)
    r_plus = float(outer_horizon_radius(params))

    print(f"--- Rayon individuel : b = {b:.2f} M (b_c = {b_crit:.4f} M), r_start = {r_start:.2f} M ---")

    try:
        ray = make_ray_from_impact_parameter(params, b, r_start=r_start)
    except Exception as exc:
        print(f"  Erreur de construction du rayon : {exc}\n")
        return False

    try:
        lambdas, trajectory = integrate_null_geodesic(
            params,
            ray,
            lambda_max=lambda_max,
            max_step=0.4,
            rtol=1e-9,
            atol=1e-9,
        )
        lambdas, trajectory = _validate_trajectory(lambdas, trajectory)
    except Exception as exc:
        print(f"  Échec d'intégration géodésique : {exc}\n")
        return False

    audit = audit_equatorial_invariants(params, trajectory)

    print("  Diagnostic de trajectoire :")
    print(f"    - Points intégrés          : {len(lambdas)}")
    print(f"    - λ terminal               : {lambdas[-1]:.6f}")
    print(f"    - r minimum (périastre)    : {audit.r_min:.6f} M")
    print(f"    - r terminal               : {audit.final_r:.6f} M")
    print(f"    - k^r terminal             : {audit.final_kr:+.6e}")

    # Qualification dynamique de l'état terminal
    if audit.final_r <= (r_plus + 1e-3 * params.M):
        dir_text = "horizon atteint (capture confirmée)"
    elif audit.final_kr > 0.0:
        dir_text = "sortante (diffusion asymptotique)"
    elif audit.final_kr < 0.0:
        dir_text = "encore entrante (interrompue à λ_max avant point tournant ou horizon)"
    else:
        dir_text = "point tournant radial immédiat"
    print(f"    - Direction terminale      : {dir_text}")

    print("  Audit physique des invariants :")
    print(f"    - Dérive max. énergie E    : {audit.max_energy_drift:.3e} (seuil: 1e-4)")
    print(f"    - Dérive max. moment L_z   : {audit.max_lz_drift:.3e} (seuil: 1e-4)")
    print(f"    - Résidu contrainte nulle  : {audit.max_null_constraint_drift:.3e} (seuil: 1e-4)")
    print(f"    - Déviation plan équat.    : {audit.max_theta_deviation:.3e} rad (seuil: 1e-6)")
    print(f"    - Statut des invariants    : {'VALIDÉ' if audit.is_physically_valid else 'NON CONFORME'}")

    # Mesure de déflexion si sur-critique
    deflection_conforming = True
    if b > b_crit:
        try:
            delta = float(compute_deflection(params, b, r_start=r_start, lambda_max=lambda_max))
            ref = (
                float(weak_field_deflection(params.M, b))
                if float(params.a) == 0.0
                else float(weak_field_kerr_deflection(params.M, params.a, b, prograde=True))
            )
            print("  Mesure de déflexion :")
            print(f"    - δ numérique              : {delta:.10f} rad ({np.degrees(delta):.6f}°)")
            print(f"    - δ champ faible réf.      : {ref:.10f} rad")
            print(f"    - Écart numérique          : {delta - ref:+.6e} rad")
        except Exception as exc:
            print(f"    - Échec mesure déflexion   : {exc}")
            deflection_conforming = False
    else:
        print("  Mesure de déflexion omise    : rayon en régime de capture (b < b_c)")

    print()
    return audit.is_physically_valid and deflection_conforming


# ============================================================
# PROTOCOLES EXPÉRIMENTAUX
# ============================================================

def run_schwarzschild_experiment() -> bool:
    """Protocole complet Schwarzschild : a = 0."""
    params = KerrParameters(M=1.0, a=0.0)
    print_header(params)

    # 1. Audit du seuil critique analytique b_c = 3*sqrt(3)*M ≈ 5.196 M
    crit_ok = audit_critical_threshold_behavior(params)

    # 2. Tableau de déflexion
    impacts = (4.5, 5.0, 5.5, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0)
    table_ok = run_deflection_table(params, impacts, r_start=180.0, lambda_max=1000.0)

    # 3. Audit individuel d'invariants
    ray_ok = run_single_ray_audit(params, b=12.0, r_start=150.0, lambda_max=600.0)

    return crit_ok and table_ok and ray_ok


def run_kerr_experiment() -> bool:
    """Protocole complet Kerr en rotation prograde : a = 0.8 M."""
    params = KerrParameters(M=1.0, a=0.8)
    print_header(params)

    # 1. Audit du seuil critique analytique b_c ≈ 2.913 M
    crit_ok = audit_critical_threshold_behavior(params)

    # 2. Tableau de déflexion
    impacts = (2.5, 3.2, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 25.0)
    table_ok = run_deflection_table(params, impacts, r_start=160.0, lambda_max=1000.0)

    # 3. Audit individuel d'invariants
    ray_ok = run_single_ray_audit(params, b=10.0, r_start=150.0, lambda_max=600.0)

    return crit_ok and table_ok and ray_ok


# ============================================================
# POINT D'ENTREE
# ============================================================

def main() -> None:
    """Point d'entrée du banc d'essai avec audit complet et verdict dissocié."""
    print()
    print("=" * 80)
    print("  KERR NEUTRON OBSERVATORY")
    print("  Banc d'essai et validation physique des géodésiques nulles")
    print("=" * 80)
    print()

    print("=== 1. Expérience Schwarzschild (a = 0) ===")
    print()
    schw_passed = run_schwarzschild_experiment()

    print("=== 2. Expérience Kerr (a = 0.8 M) ===")
    print()
    kerr_passed = run_kerr_experiment()

    all_passed = schw_passed and kerr_passed

    print("=" * 80)
    print("  BILAN D'AUDIT PHYSIQUE ET OPÉRATIONNEL")
    print("=" * 80)
    print(f"  - Cas Schwarzschild (a = 0) : {'CONFORME AUX CRITÈRES' if schw_passed else 'NON CONFORME'}")
    print(f"  - Cas Kerr (a = 0.8 M)      : {'CONFORME AUX CRITÈRES' if kerr_passed else 'NON CONFORME'}")
    print("-" * 80)

    if all_passed:
        print("  VERDICT : Exécution terminée — Validation physique réussie sous tolérances.")
        print("=" * 80)
        print()
        sys.exit(0)
    else:
        print("  VERDICT : Exécution terminée — Échec des critères physiques d'audit.")
        print("=" * 80)
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()
