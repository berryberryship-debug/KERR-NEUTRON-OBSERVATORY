
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY

Banc d'essai et audit numérique des géodésiques nulles équatoriales.

Fonctions :
    1. Calcul de la sphère photonique équatoriale.
    2. Calcul du paramètre d'impact critique.
    3. Audit des invariants de Killing E et Lz.
    4. Audit de la contrainte hamiltonienne de nullité.
    5. Contrôle du confinement équatorial.
    6. Audit dynamique de part et d'autre du seuil critique.
    7. Mesure de déflexion pour les rayons diffusés.

Convention attendue du propagateur :
    trajectory[:, 0:4] = (t, r, theta, phi)
    trajectory[:, 4:8] = (k^t, k^r, k^theta, k^phi)

Les composantes du quadrivecteur d'onde sont supposées
contravariantes.

Coordonnées : Boyer-Lindquist
Signature   : (-, +, +, +)
Unités      : G = c = 1

IMPORTANT :
Une intégration terminée n'est pas, à elle seule,
une confirmation de capture ou de diffusion.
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
# CONFIGURATION NUMÉRIQUE
# ============================================================

RELATIVE_CRITICAL_TOL = 1e-8

TOL_ENERGY = 1e-4
TOL_LZ = 1e-4
TOL_NULL = 1e-4
TOL_THETA = 1e-6
TOL_K_THETA = 1e-6

CAPTURE_HORIZON_TOL = 1e-3


# ============================================================
# STRUCTURES DE DIAGNOSTIC
# ============================================================

@dataclass(frozen=True)
class TrajectoryAudit:
    max_energy_drift: float
    max_lz_drift: float
    max_null_residual: float
    max_theta_deviation: float
    max_k_theta: float
    r_min: float
    final_r: float
    final_kr: float
    is_physically_valid: bool
    diagnostic_message: str


@dataclass(frozen=True)
class CriticalAudit:
    b_critical: float
    r_photon: float
    subcritical_confirmed: bool
    supercritical_confirmed: bool
    diagnostic_message: str

    @property
    def passed(self) -> bool:
        return (
            self.subcritical_confirmed
            and self.supercritical_confirmed
        )


# ============================================================
# VALIDATION DES PARAMÈTRES
# ============================================================

def _validate_parameters(params: KerrParameters) -> None:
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
            "Le spin doit satisfaire |a| <= M."
        )


def _positive_finite(value: float, name: str) -> float:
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

    _validate_parameters(params)

    b_val = _positive_finite(b, "b")
    r_val = _positive_finite(r_start, "r_start")
    lam_val = _positive_finite(lambda_max, "lambda_max")

    r_plus = float(outer_horizon_radius(params))

    if r_val <= r_plus:
        raise ValueError(
            "Le rayon initial doit être extérieur à l'horizon."
        )

    return b_val, r_val, lam_val


def _validate_trajectory(
    lambdas,
    trajectory,
) -> tuple[np.ndarray, np.ndarray]:

    try:
        lam = np.array(
            lambdas,
            dtype=np.float64,
            copy=True,
        )
        states = np.array(
            trajectory,
            dtype=np.float64,
            copy=True,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeodesicError(
            "Impossible de convertir les résultats du propagateur."
        ) from exc

    if lam.ndim != 1:
        raise GeodesicError(
            "lambdas doit être un tableau unidimensionnel."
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
            "Dimensions incompatibles entre lambdas et trajectory."
        )

    if not np.all(np.isfinite(lam)):
        raise GeodesicError(
            "Le paramètre affine contient des valeurs non finies."
        )

    if not np.all(np.isfinite(states)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if np.any(np.diff(lam) <= 0.0):
        raise GeodesicError(
            "Le paramètre affine n'est pas strictement croissant."
        )

    lam.flags.writeable = False
    states.flags.writeable = False

    return lam, states


# ============================================================
# GÉOMÉTRIE : SPHÈRE PHOTONIQUE ET SEUIL CRITIQUE
# ============================================================

def photon_sphere_radius(
    params: KerrParameters,
    prograde: bool = True,
) -> float:

    _validate_parameters(params)

    M = float(params.M)
    a = float(params.a)

    if a == 0.0:
        return 3.0 * M

    chi = a / M
    argument = -chi if prograde else chi
    argument = float(np.clip(argument, -1.0, 1.0))

    angle = (2.0 / 3.0) * np.arccos(argument)

    return float(
        2.0 * M * (1.0 + np.cos(angle))
    )


def critical_impact_parameter(
    params: KerrParameters,
    prograde: bool = True,
) -> float:

    _validate_parameters(params)

    M = float(params.M)
    a = float(params.a)

    if a == 0.0:
        return float(3.0 * np.sqrt(3.0) * M)

    r_ph = photon_sphere_radius(
        params,
        prograde=prograde,
    )

    sign = 1.0 if prograde else -1.0

    numerator = (
        r_ph ** 1.5
        + sign * a * np.sqrt(M)
    )

    radicand = (
        r_ph
        - 2.0 * M
        + 2.0 * sign * a * np.sqrt(M / r_ph)
    )

    if not np.isfinite(radicand) or radicand <= 0.0:
        raise ValueError(
            "Radicande non physique dans le calcul du seuil critique."
        )

    result = numerator / np.sqrt(radicand)

    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(
            "Le paramètre d'impact critique calculé est invalide."
        )

    return float(result)


def classify_impact_parameter(
    b: float,
    b_critical: float,
    relative_tolerance: float = RELATIVE_CRITICAL_TOL,
) -> str:
    """
    Classe le paramètre d'impact en trois régimes.

    La bande critique évite une classification fondée
    sur une égalité flottante exacte.
    """

    b = float(b)
    b_critical = float(b_critical)

    tolerance = relative_tolerance * max(
        abs(b_critical),
        np.finfo(float).tiny,
    )

    difference = b - b_critical

    if abs(difference) <= tolerance:
        return "critique"

    if difference < 0.0:
        return "capture"

    return "diffusion"


# ============================================================
# RÉFÉRENCES DE CHAMP FAIBLE
# ============================================================

def weak_field_kerr_deflection(
    M: float,
    a: float,
    b: float,
    prograde: bool = True,
) -> float:

    M = _positive_finite(M, "M")
    b = _positive_finite(b, "b")

    try:
        a = float(a)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("a doit être numérique.") from exc

    if not np.isfinite(a):
        raise ValueError("a doit être fini.")

    sign = -1.0 if prograde else 1.0

    return float(
        4.0 * M / b
        + sign * 4.0 * M * a / (b ** 2)
    )


def _weak_field_reference(
    params: KerrParameters,
    b: float,
) -> float:

    if float(params.a) == 0.0:
        reference = weak_field_deflection(
            params.M,
            b,
        )
    else:
        reference = weak_field_kerr_deflection(
            params.M,
            params.a,
            b,
            prograde=True,
        )

    reference = float(reference)

    if not np.isfinite(reference):
        raise GeodesicError(
            "La référence analytique de champ faible est non finie."
        )

    return reference


# ============================================================
# AUDIT DES INVARIANTS GÉODÉSIQUES
# ============================================================

def audit_equatorial_invariants(
    params: KerrParameters,
    trajectory: np.ndarray,
    *,
    tol_energy: float = TOL_ENERGY,
    tol_lz: float = TOL_LZ,
    tol_null: float = TOL_NULL,
    tol_theta: float = TOL_THETA,
    tol_k_theta: float = TOL_K_THETA,
) -> TrajectoryAudit:
    """
    Audit des invariants dans la métrique de Kerr équatoriale.

    Hypothèse d'interface :
        colonnes 4:8 = composantes contravariantes k^mu.

    Les tolérances sont distinctes pour theta et k^theta.
    """

    _validate_parameters(params)

    states = np.asarray(trajectory, dtype=np.float64)

    if states.ndim != 2 or states.shape[1] != 8:
        raise GeodesicError(
            "La trajectoire doit avoir la forme (N, 8)."
        )

    if states.shape[0] == 0 or not np.all(np.isfinite(states)):
        raise GeodesicError(
            "Trajectoire vide ou contenant des valeurs non finies."
        )

    tolerances = (
        tol_energy,
        tol_lz,
        tol_null,
        tol_theta,
        tol_k_theta,
    )

    if any(
        not np.isfinite(float(value)) or float(value) <= 0.0
        for value in tolerances
    ):
        raise ValueError(
            "Toutes les tolérances doivent être finies et positives."
        )

    M = float(params.M)
    a = float(params.a)

    r = states[:, 1]
    theta = states[:, 2]

    kt = states[:, 4]
    kr = states[:, 5]
    ktheta = states[:, 6]
    kphi = states[:, 7]

    if np.any(r <= 0.0):
        raise GeodesicError(
            "La trajectoire contient un rayon non positif."
        )

    delta = r**2 - 2.0 * M * r + a**2

    if np.any(delta <= 0.0):
        raise GeodesicError(
            "La trajectoire atteint ou traverse la région "
            "où la forme Boyer-Lindquist utilisée devient singulière."
        )

    # Métrique de Kerr à theta = pi/2.
    g_tt = -(1.0 - 2.0 * M / r)
    g_tphi = -2.0 * M * a / r
    g_phiphi = r**2 + a**2 + 2.0 * M * a**2 / r
    g_rr = r**2 / delta
    g_thetatheta = r**2

    # Invariants de Killing.
    E = -(g_tt * kt + g_tphi * kphi)
    Lz = g_tphi * kt + g_phiphi * kphi

    E0 = float(E[0])
    Lz0 = float(Lz[0])

    energy_scale = max(
        abs(E0),
        np.finfo(float).tiny,
    )

    lz_scale = max(
        abs(Lz0),
        M * abs(E0),
        np.finfo(float).tiny,
    )

    drift_E = float(
        np.max(np.abs(E - E0)) / energy_scale
    )

    drift_Lz = float(
        np.max(np.abs(Lz - Lz0)) / lz_scale
    )

    # Norme quadrivectorielle.
    norm_sq = (
        g_tt * kt**2
        + 2.0 * g_tphi * kt * kphi
        + g_phiphi * kphi**2
        + g_rr * kr**2
        + g_thetatheta * ktheta**2
    )

    scale = (
        np.abs(g_tt * kt**2)
        + 2.0 * np.abs(g_tphi * kt * kphi)
        + np.abs(g_phiphi * kphi**2)
        + np.abs(g_rr * kr**2)
        + np.abs(g_thetatheta * ktheta**2)
    )

    null_residual = np.abs(norm_sq) / np.maximum(
        scale,
        np.finfo(float).tiny,
    )

    max_null = float(np.max(null_residual))

    theta_deviation = float(
        np.max(np.abs(theta - np.pi / 2.0))
    )

    max_k_theta = float(
        np.max(np.abs(ktheta))
    )

    r_min = float(np.min(r))
    final_r = float(r[-1])
    final_kr = float(kr[-1])

    valid = bool(
        drift_E <= tol_energy
        and drift_Lz <= tol_lz
        and max_null <= tol_null
        and theta_deviation <= tol_theta
        and max_k_theta <= tol_k_theta
    )

    if valid:
        diagnostic = "Invariants conformes aux tolérances."
    else:
        diagnostic = (
            f"Non-conformité : "
            f"dE={drift_E:.3e}, "
            f"dLz={drift_Lz:.3e}, "
            f"null={max_null:.3e}, "
            f"dtheta={theta_deviation:.3e}, "
            f"k_theta={max_k_theta:.3e}"
        )

    return TrajectoryAudit(
        max_energy_drift=drift_E,
        max_lz_drift=drift_Lz,
        max_null_residual=max_null,
        max_theta_deviation=theta_deviation,
        max_k_theta=max_k_theta,
        r_min=r_min,
        final_r=final_r,
        final_kr=final_kr,
        is_physically_valid=valid,
        diagnostic_message=diagnostic,
    )


# ============================================================
# INTÉGRATION DIAGNOSTIQUE
# ============================================================

def _integrate_ray(
    params: KerrParameters,
    b: float,
    *,
    r_start: float,
    lambda_max: float,
    max_step: float = 0.4,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:

    b, r_start, lambda_max = _validate_ray_parameters(
        params,
        b,
        r_start,
        lambda_max,
    )

    ray = make_ray_from_impact_parameter(
        params,
        b,
        r_start=r_start,
    )

    lambdas, trajectory = integrate_null_geodesic(
        params,
        ray,
        lambda_max=lambda_max,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
    )

    return _validate_trajectory(
        lambdas,
        trajectory,
    )


def _capture_confirmed(
    params: KerrParameters,
    final_r: float,
) -> bool:

    r_plus = float(outer_horizon_radius(params))
    tolerance = CAPTURE_HORIZON_TOL * float(params.M)

    return bool(final_r <= r_plus + tolerance)


# ============================================================
# AUDIT DYNAMIQUE DU SEUIL CRITIQUE
# ============================================================

def audit_critical_threshold_behavior(
    params: KerrParameters,
    *,
    r_start: float = 160.0,
    lambda_max: float = 800.0,
    relative_delta: float = 1e-3,
) -> CriticalAudit:
    """
    Teste un rayon sous-critique et un rayon sur-critique.

    Capture :
        confirmation uniquement si la trajectoire atteint
        le voisinage numérique de l'horizon.

    Diffusion :
        confirmation si le rayon présente un périastre extérieur
        à la sphère photonique puis repart vers l'extérieur.
    """

    _validate_parameters(params)

    relative_delta = _positive_finite(
        relative_delta,
        "relative_delta",
    )

    if relative_delta >= 1.0:
        raise ValueError(
            "relative_delta doit être inférieur à 1."
        )

    b_critical = critical_impact_parameter(
        params,
        prograde=True,
    )

    r_ph = photon_sphere_radius(
        params,
        prograde=True,
    )

    print(
        f"  Audit du seuil : "
        f"b_c={b_critical:.8f} M ; "
        f"r_ph={r_ph:.8f} M"
    )

    # --------------------------------------------------------
    # Rayon sous-critique
    # --------------------------------------------------------

    b_sub = b_critical * (1.0 - relative_delta)
    sub_confirmed = False

    try:
        _, trajectory_sub = _integrate_ray(
            params,
            b_sub,
            r_start=r_start,
            lambda_max=lambda_max,
        )

        final_r_sub = float(trajectory_sub[-1, 1])

        sub_confirmed = _capture_confirmed(
            params,
            final_r_sub,
        )

        if sub_confirmed:
            status = "CAPTURE NUMÉRIQUEMENT CONFIRMÉE"
        else:
            status = "CAPTURE ATTENDUE, NON CONFIRMÉE"

        print(
            f"    Sous-critique b={b_sub:.8f} : "
            f"r_final={final_r_sub:.8f} M — {status}"
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"    Sous-critique b={b_sub:.8f} : "
            f"ÉCHEC TECHNIQUE — {exc}"
        )

    # --------------------------------------------------------
    # Rayon sur-critique
    # --------------------------------------------------------

    b_sup = b_critical * (1.0 + relative_delta)
    sup_confirmed = False

    try:
        _, trajectory_sup = _integrate_ray(
            params,
            b_sup,
            r_start=r_start,
            lambda_max=lambda_max,
        )

        r_series = trajectory_sup[:, 1]
        kr_final = float(trajectory_sup[-1, 5])
        r_min = float(np.min(r_series))
        final_r = float(r_series[-1])

        # Le périastre doit être extérieur à la sphère photonique.
        # Le rayon doit ensuite repartir vers l'extérieur.
        sup_confirmed = bool(
            r_min > r_ph
            and final_r > r_min
            and kr_final > 0.0
        )

        status = (
            "DIFFUSION CONFIRMÉE"
            if sup_confirmed
            else "DIFFUSION NON CONFIRMÉE"
        )

        print(
            f"    Sur-critique b={b_sup:.8f} : "
            f"r_min={r_min:.8f} M ; "
            f"r_final={final_r:.8f} M ; "
            f"k^r={kr_final:+.3e} — {status}"
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"    Sur-critique b={b_sup:.8f} : "
            f"ÉCHEC TECHNIQUE — {exc}"
        )

    diagnostic = (
        "Les deux régimes sont confirmés."
        if sub_confirmed and sup_confirmed
        else "Au moins un régime n'a pas été confirmé."
    )

    print()

    return CriticalAudit(
        b_critical=b_critical,
        r_photon=r_ph,
        subcritical_confirmed=sub_confirmed,
        supercritical_confirmed=sup_confirmed,
        diagnostic_message=diagnostic,
    )


# ============================================================
# AFFICHAGE
# ============================================================

def print_header(params: KerrParameters) -> None:

    _validate_parameters(params)

    r_plus = float(outer_horizon_radius(params))
    r_ph = photon_sphere_radius(params)
    b_critical = critical_impact_parameter(params)

    print("=" * 80)
    print("  KERR NEUTRON OBSERVATORY")
    print("  Lentille gravitationnelle — Audit des géodésiques nulles")
    print("=" * 80)

    print(f"  M                  : {params.M:.8f}")
    print(f"  a                  : {params.a:.8f}")
    print(f"  a/M                : {params.dimensionless_spin:.8f}")
    print(f"  Horizon externe    : {r_plus:.8f} M")
    print(f"  Sphère photonique  : {r_ph:.8f} M")
    print(f"  Seuil critique     : {b_critical:.8f} M")

    print("=" * 80)
    print()


# ============================================================
# TABLEAU DE DÉFLEXION
# ============================================================

def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float],
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> bool:
    """
    Tableau de déflexion.

    Important :
        - une mesure finie sous le seuil critique est une anomalie ;
        - une mesure impossible sous le seuil ne confirme pas la capture ;
        - un rayon critique est traité séparément ;
        - une erreur numérique n'est pas une preuve physique.
    
    Retour :
        True signifie qu'aucune contradiction numérique n'a été
        détectée dans le tableau. Cela ne confirme pas à lui seul
        les captures attendues.
    """

    _validate_parameters(params)

    r_start = _positive_finite(r_start, "r_start")
    lambda_max = _positive_finite(lambda_max, "lambda_max")

    b_critical = critical_impact_parameter(params)
    no_contradiction = True

    print(
        f"{'b':>10} "
        f"{'régime':>14} "
        f"{'delta (rad)':>16} "
        f"{'delta (deg)':>14} "
        f"{'référence':>14} "
        f"{'statut':>42}"
    )

    print("-" * 120)

    for b_raw in impact_parameters:

        # Conversion isolée : aucune seconde exception dans le except.
        try:
            b = float(b_raw)
        except (TypeError, ValueError, OverflowError):
            print(
                f"{'INVALIDE':>10} "
                f"{'inconnu':>14} "
                f"{'—':>16} "
                f"{'—':>14} "
                f"{'—':>14} "
                f"{'ENTRÉE NON NUMÉRIQUE':>42}"
            )
            no_contradiction = False
            continue

        if not np.isfinite(b) or b <= 0.0:
            print(
                f"{'INVALIDE':>10} "
                f"{'inconnu':>14} "
                f"{'—':>16} "
                f"{'—':>14} "
                f"{'—':>14} "
                f"{'ENTRÉE NON FINIE OU NON POSITIVE':>42}"
            )
            no_contradiction = False
            continue

        regime = classify_impact_parameter(
            b,
            b_critical,
        )

        if regime == "critique":
            print(
                f"{b:10.4f} "
                f"{'critique':>14} "
                f"{'—':>16} "
                f"{'—':>14} "
                f"{'—':>14} "
                f"{'ORBITE INSTABLE — NON CONCLUSIVE':>42}"
            )
            no_contradiction = False
            continue

        if regime == "capture":
            print(
                f"{b:10.4f} "
                f"{'capture':>14} "
                f"{'—':>16} "
                f"{'—':>14} "
                f"{'—':>14} "
                f"{'NON MESURABLE (CAPTURE ATTENDUE, NON CONFIRMÉE)':>42}"
            )

            # Le tableau ne confirme pas la capture.
            # L'audit dynamique du seuil s'en charge séparément.
            continue

        try:
            b, _, _ = _validate_ray_parameters(
                params,
                b,
                r_start,
                lambda_max,
            )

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
                    "Déflexion numérique non finie."
                )

            reference = _weak_field_reference(
                params,
                b,
            )

            print(
                f"{b:10.4f} "
                f"{'diffusion':>14} "
                f"{delta:16.8f} "
                f"{np.degrees(delta):14.6f} "
                f"{reference:14.8f} "
                f"{'MESURE DISPONIBLE':>42}"
            )

        except (
            GeodesicError,
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
        ) as exc:

            print(
                f"{b:10.4f} "
                f"{'diffusion':>14} "
                f"{'—':>16} "
                f"{'—':>14} "
                f"{'—':>14} "
                f"{'ÉCHEC NUMÉRIQUE — DIFFUSION ATTENDUE':>42}"
            )

            print(f"           diagnostic : {exc}")
            no_contradiction = False

    print()

    return no_contradiction


# ============================================================
# AUDIT D'UN RAYON UNIQUE
# ============================================================

def run_single_ray_audit(
    params: KerrParameters,
    *,
    b: float,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> bool:

    try:
        b, r_start, lambda_max = _validate_ray_parameters(
            params,
            b,
            r_start,
            lambda_max,
        )
    except (ValueError, TypeError) as exc:
        print(f"Paramètres invalides : {exc}\n")
        return False

    b_critical = critical_impact_parameter(params)
    regime = classify_impact_parameter(
        b,
        b_critical,
    )

    r_plus = float(outer_horizon_radius(params))

    print(
        f"--- Rayon individuel : b={b:.8f} M ; "
        f"b_c={b_critical:.8f} M ; régime={regime} ---"
    )

    try:
        lambdas, trajectory = _integrate_ray(
            params,
            b,
            r_start=r_start,
            lambda_max=lambda_max,
        )
    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:
        print(f"Échec d'intégration : {exc}\n")
        return False

    try:
        audit = audit_equatorial_invariants(
            params,
            trajectory,
        )
    except (
        GeodesicError,
        ValueError,
        TypeError,
        FloatingPointError,
    ) as exc:
        print(f"Échec de l'audit des invariants : {exc}\n")
        return False

    print("  Intégration :")
    print(f"    Points intégrés       : {len(lambdas)}")
    print(f"    Lambda final          : {lambdas[-1]:.8f}")
    print(f"    Rayon minimum         : {audit.r_min:.8f} M")
    print(f"    Rayon final           : {audit.final_r:.8f} M")
    print(f"    k^r final             : {audit.final_kr:+.8e}")

    print("  Invariants :")
    print(f"    Dérive énergie        : {audit.max_energy_drift:.3e}")
    print(f"    Dérive moment Lz      : {audit.max_lz_drift:.3e}")
    print(f"    Résidu de nullité     : {audit.max_null_residual:.3e}")
    print(f"    Déviation theta       : {audit.max_theta_deviation:.3e}")
    print(f"    Maximum |k^theta|     : {audit.max_k_theta:.3e}")
    print(
        f"    Conformité invariants : "
        f"{'OUI' if audit.is_physically_valid else 'NON'}"
    )

    print(f"    Diagnostic            : {audit.diagnostic_message}")

    # --------------------------------------------------------
    # Qualification dynamique
    # --------------------------------------------------------

    capture_confirmed = _capture_confirmed(
        params,
        audit.final_r,
    )

    if capture_confirmed:
        dynamic_status = "CAPTURE CONFIRMÉE"
    elif audit.final_kr > 0.0 and audit.final_r > audit.r_min:
        dynamic_status = "TRAJECTOIRE SORTANTE"
    elif audit.final_kr < 0.0:
        dynamic_status = "TRAJECTOIRE ENCORE ENTRANTE"
    else:
        dynamic_status = "ÉTAT TERMINAL NON CLASSÉ"

    print(f"  Dynamique : {dynamic_status}")

    # --------------------------------------------------------
    # Mesure de déflexion et verdict
    # --------------------------------------------------------

    if regime == "capture":
        print(
            "  Déflexion : non mesurable dans le régime de capture attendu."
        )

        dynamic_ok = capture_confirmed

    elif regime == "critique":
        print(
            "  Déflexion : non concluante au seuil critique."
        )
        dynamic_ok = False

    else:
        dynamic_ok = bool(
            audit.final_kr > 0.0
            and audit.final_r > audit.r_min
        )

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
                    "Déflexion numérique non finie."
                )

            reference = _weak_field_reference(
                params,
                b,
            )

            print("  Déflexion :")
            print(f"    Numérique             : {delta:.10f} rad")
            print(f"    Numérique             : {np.degrees(delta):.8f} degrés")
            print(f"    Référence faible      : {reference:.10f} rad")
            print(f"    Écart                 : {delta - reference:+.8e} rad")

        except (
            GeodesicError,
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
        ) as exc:
            print(f"  Échec de mesure : {exc}")
            dynamic_ok = False

    passed = bool(
        audit.is_physically_valid
        and dynamic_ok
    )

    print(
        f"  Verdict du rayon : "
        f"{'CONFORME AUX CRITÈRES' if passed else 'NON CONFORME OU NON CONFIRMÉ'}"
    )
    print()

    return passed


# ============================================================
# PROTOCOLES EXPÉRIMENTAUX
# ============================================================

def run_schwarzschild_experiment() -> bool:

    params = KerrParameters(
        M=1.0,
        a=0.0,
    )

    print_header(params)

    critical_audit = audit_critical_threshold_behavior(
        params,
    )

    impacts = (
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

    table_ok = run_deflection_table(
        params,
        impacts,
        r_start=180.0,
        lambda_max=1000.0,
    )

    ray_ok = run_single_ray_audit(
        params,
        b=12.0,
        r_start=150.0,
        lambda_max=600.0,
    )

    return bool(
        critical_audit.passed
        and table_ok
        and ray_ok
    )


def run_kerr_experiment() -> bool:

    params = KerrParameters(
        M=1.0,
        a=0.8,
    )

    print_header(params)

    critical_audit = audit_critical_threshold_behavior(
        params,
    )

    impacts = (
        2.5,
        3.2,
        4.0,
        5.0,
        6.0,
        8.0,
        10.0,
        15.0,
        25.0,
    )

    table_ok = run_deflection_table(
        params,
        impacts,
        r_start=160.0,
        lambda_max=1000.0,
    )

    ray_ok = run_single_ray_audit(
        params,
        b=10.0,
        r_start=150.0,
        lambda_max=600.0,
    )

    return bool(
        critical_audit.passed
        and table_ok
        and ray_ok
    )


# ============================================================
# POINT D'ENTRÉE
# ============================================================

def main() -> None:

    print()
    print("=" * 80)
    print("  KERR NEUTRON OBSERVATORY")
    print("  Audit des géodésiques nulles équatoriales")
    print("=" * 80)
    print()

    print("=== 1. SCHWARZSCHILD ===")
    print()

    schwarzschild_ok = run_schwarzschild_experiment()

    print("=== 2. KERR — a = 0.8 M ===")
    print()

    kerr_ok = run_kerr_experiment()

    all_passed = (
        schwarzschild_ok
        and kerr_ok
    )

    print("=" * 80)
    print("  BILAN DE L'AUDIT")
    print("=" * 80)

    print(
        "  Schwarzschild : "
        f"{'CONFORME' if schwarzschild_ok else 'NON CONFORME'}"
    )

    print(
        "  Kerr          : "
        f"{'CONFORME' if kerr_ok else 'NON CONFORME'}"
    )

    print("-" * 80)

    if all_passed:
        print(
            "  VERDICT : critères numériques satisfaits "
            "dans les tolérances configurées."
        )
        print(
            "  La validation physique reste conditionnée "
            "à la vérification du contrat du propagateur."
        )
        print("=" * 80)
        sys.exit(0)

    print(
        "  VERDICT : au moins un critère n'a pas été satisfait "
        "ou confirmé."
    )
    print("=" * 80)

    sys.exit(1)


if __name__ == "__main__":
    main()
