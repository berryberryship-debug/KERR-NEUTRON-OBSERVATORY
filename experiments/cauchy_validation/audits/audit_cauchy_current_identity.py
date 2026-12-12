#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Comparaison de deux formulations de la dérivée seconde
de l'amplitude radiale.

Formule actuelle :
    A'' = (|psi'|² - W A² - A'²) / A

Identité issue du courant conservé :
    J = Im(conj(psi) psi')
    A'' = J²/A³ - W A

Trois profils Q sont comparés :
    - référence : fonction existante ;
    - courant local : J évalué à chaque point ;
    - courant médian : médiane du courant sur la solution.

Aucune modification des modules de calcul.
"""

from __future__ import annotations

import csv
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from kerr_radial import KerrParameters

from integrate_modes import (
    MODULE_VERSION,
    integrate_carter_radial,
    compute_conformal_factor_profile,
    DEFAULT_AMPLITUDE_FLOOR,
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

M = 1.0
A = 0.5

OMEGA = 0.8
ELL = 1
M_MODE = 1
MU = 0.0

N_POINTS = 57600

R_STAR_MIN = -35.0
R_STAR_MAX = 10.0

RTOL = 1e-11
ATOL = 1e-13

THETA = np.pi / 4.0


# ---------------------------------------------------------------------
# OUTILS
# ---------------------------------------------------------------------

def finite_number(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(result):
        return None

    return result


def transition_list(q, r, rstar, eps_minus, nonrep):
    """Extrait les changements de signe et interpole leurs positions."""

    transitions = []

    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)

    if not (
        len(q) == len(r) == len(rstar)
        == len(eps_minus) == len(nonrep)
    ):
        raise ValueError(
            "Les tableaux de transition doivent avoir la meme longueur."
        )

    for i in range(len(q) - 1):
        q0 = float(q[i])
        q1 = float(q[i + 1])

        if not (
            math.isfinite(q0)
            and math.isfinite(q1)
        ):
            continue

        if q0 == 0.0 or q1 == 0.0:
            continue

        if np.signbit(q0) == np.signbit(q1):
            continue

        denominator = q1 - q0

        if denominator == 0.0:
            continue

        fraction = -q0 / denominator

        if not (0.0 <= fraction <= 1.0):
            continue

        e0 = float(eps_minus[i])
        e1 = float(eps_minus[i + 1])

        if e0 <= 0.0 or e1 <= 0.0:
            log_eps = None
        else:
            log_eps = (
                math.log10(e0)
                + fraction * (
                    math.log10(e1) - math.log10(e0)
                )
            )

        root_rstar = (
            float(rstar[i])
            + fraction * float(rstar[i + 1] - rstar[i])
        )

        transitions.append({
            "number": len(transitions) + 1,
            "left_index": int(i),
            "right_index": int(i + 1),
            "sign_before": "+" if q0 > 0.0 else "-",
            "sign_after": "+" if q1 > 0.0 else "-",
            "fraction": finite_number(fraction),
            "log10_eps_minus": finite_number(log_eps),
            "r_star": finite_number(root_rstar),
            "q_left": finite_number(q0),
            "q_right": finite_number(q1),
            "left_nonrepresentable": bool(nonrep[i]),
            "right_nonrepresentable": bool(nonrep[i + 1]),
            "touches_nonrepresentable": bool(
                nonrep[i] or nonrep[i + 1]
            ),
            "r_plateau": bool(r[i] == r[i + 1]),
        })

    return transitions


def comparison_metrics(reference, alternative):
    """Compare deux profils Q finis."""

    reference = np.asarray(reference, dtype=np.float64)
    alternative = np.asarray(alternative, dtype=np.float64)

    mask = (
        np.isfinite(reference)
        & np.isfinite(alternative)
    )

    if not np.any(mask):
        return {
            "common_finite_points": 0,
            "max_absolute_difference": None,
            "rms_absolute_difference": None,
            "relative_error_median": None,
            "relative_error_p95": None,
            "relative_error_p99": None,
            "relative_error_max": None,
        }

    ref = reference[mask]
    alt = alternative[mask]

    difference = np.abs(ref - alt)

    local_scale = np.maximum(
        np.maximum(np.abs(ref), np.abs(alt)),
        1e-300,
    )

    relative = difference / local_scale

    return {
        "common_finite_points": int(np.count_nonzero(mask)),
        "max_absolute_difference": finite_number(
            np.max(difference)
        ),
        "rms_absolute_difference": finite_number(
            np.sqrt(np.mean(difference**2))
        ),
        "relative_error_median": finite_number(
            np.median(relative)
        ),
        "relative_error_p95": finite_number(
            np.percentile(relative, 95)
        ),
        "relative_error_p99": finite_number(
            np.percentile(relative, 99)
        ),
        "relative_error_max": finite_number(
            np.max(relative)
        ),
    }


def build_q_from_amplitude_second_derivative(
    second_amplitude,
    amplitude,
    first_amplitude,
    r,
    delta,
    a,
    mass,
    theta,
):
    """
    Reconstruit Q en conservant exactement la transformation
    géométrique utilisée par compute_conformal_factor_profile.
    """

    r = np.asarray(r, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)

    D = r**2 + a**2
    sigma = r**2 + a**2 * np.cos(theta)**2

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        dr_drstar = delta / D

        d2r_drstar2 = (
            delta
            * (
                (2.0 * r - 2.0 * mass) * D
                - 2.0 * r * delta
            )
            / D**3
        )

        f = D**(-0.5)

        df_dr = -r * D**(-1.5)

        d2f_dr2 = (
            (2.0 * r**2 - a**2)
            * D**(-2.5)
        )

        df_drstar = df_dr * dr_drstar

        d2f_drstar2 = (
            d2f_dr2 * dr_drstar**2
            + df_dr * d2r_drstar2
        )

        R_amp = amplitude * f

        dR_drstar = (
            first_amplitude * f
            + amplitude * df_drstar
        )

        d2R_drstar2 = (
            second_amplitude * f
            + 2.0 * first_amplitude * df_drstar
            + amplitude * d2f_drstar2
        )

        operator = (
            (D**2 / delta) * d2R_drstar2
            + 2.0 * r * dR_drstar
        )

        q = -operator / (sigma * R_amp)

    q = np.asarray(q, dtype=np.float64)
    q[~np.isfinite(q)] = np.nan

    return q


# ---------------------------------------------------------------------
# CALCUL
# ---------------------------------------------------------------------

def main():
    print("=== AUDIT DE L'IDENTITE DU COURANT ===")
    print("Module :", MODULE_VERSION)
    print(f"M={M} | a={A} | omega={OMEGA}")
    print(f"l={ELL} | m={M_MODE} | mu={MU}")
    print(f"Points : {N_POINTS}")
    print(f"rtol={RTOL} | atol={ATOL}")
    print()

    params = KerrParameters(M=M, a=A)

    result = integrate_carter_radial(
        params=params,
        omega=OMEGA,
        l=ELL,
        m=M_MODE,
        mu=MU,
        r_star_min=R_STAR_MIN,
        r_star_max=R_STAR_MAX,
        num_points=N_POINTS,
        rtol=RTOL,
        atol=ATOL,
    )

    q_reference, _ = compute_conformal_factor_profile(
        result,
        theta=THETA,
        hbar_over_m=1.0,
        include_angular_term=False,
    )

    q_reference = np.asarray(q_reference, dtype=np.float64)

    r = np.asarray(result.r_grid, dtype=np.float64)
    rstar = np.asarray(result.r_star_grid, dtype=np.float64)

    eps_minus = np.asarray(
        result.eps_minus_grid,
        dtype=np.float64,
    )

    eps_plus = np.asarray(
        result.eps_plus_grid,
        dtype=np.float64,
    )

    psi = np.asarray(result.psi, dtype=np.complex128)
    dpsi = np.asarray(result.dpsi_drstar, dtype=np.complex128)
    W = np.asarray(result.W_potential, dtype=np.float64)

    if not (
        len(r)
        == len(rstar)
        == len(psi)
        == len(dpsi)
        == len(W)
        == len(q_reference)
    ):
        raise RuntimeError("Les profils n'ont pas la même longueur.")

    amplitude = np.abs(psi)

    valid = (
        np.isfinite(amplitude)
        & (amplitude > DEFAULT_AMPLITUDE_FLOOR)
        & np.isfinite(W)
        & np.isfinite(dpsi.real)
        & np.isfinite(dpsi.imag)
    )

    if not np.all(valid):
        raise RuntimeError(
            "Des points invalides empêchent la comparaison complète."
        )

    # ------------------------------------------------------------
    # Dérivée première de l'amplitude.
    # ------------------------------------------------------------

    first_amplitude = (
        np.real(np.conj(psi) * dpsi)
        / amplitude
    )

    # ------------------------------------------------------------
    # Formulation actuelle de A''.
    # ------------------------------------------------------------

    second_psi = -W * psi

    second_amplitude_direct = (
        (
            np.abs(dpsi)**2
            + np.real(np.conj(psi) * second_psi)
            - first_amplitude**2
        )
        / amplitude
    )

    # ------------------------------------------------------------
    # Courant local et contrôle de sa conservation.
    # ------------------------------------------------------------

    current_local = np.imag(
        np.conj(psi) * dpsi
    )

    current_median = float(np.median(current_local))

    current_mean = float(np.mean(current_local))
    current_min = float(np.min(current_local))
    current_max = float(np.max(current_local))

    current_scale = abs(current_median)

    if current_scale <= np.finfo(np.float64).tiny:
        raise RuntimeError(
            "Le courant médian est trop petit pour définir "
            "la comparaison par courant constant."
        )

    current_max_deviation = float(
        np.max(np.abs(current_local - current_median))
    )

    current_relative_max_deviation = (
        current_max_deviation / current_scale
    )

    current_relative_range = (
        (current_max - current_min) / current_scale
    )

    # ------------------------------------------------------------
    # Deux formulations de A'' issues du courant.
    # ------------------------------------------------------------

    second_amplitude_current_local = (
        current_local**2 / amplitude**3
        - W * amplitude
    )

    second_amplitude_current_median = (
        current_median**2 / amplitude**3
        - W * amplitude
    )

    # ------------------------------------------------------------
    # Profil Q avec les trois formulations.
    # ------------------------------------------------------------

    delta = -eps_minus * eps_plus

    q_current_local = build_q_from_amplitude_second_derivative(
        second_amplitude_current_local,
        amplitude,
        first_amplitude,
        r,
        delta,
        A,
        M,
        THETA,
    )

    q_current_median = build_q_from_amplitude_second_derivative(
        second_amplitude_current_median,
        amplitude,
        first_amplitude,
        r,
        delta,
        A,
        M,
        THETA,
    )

    nonrepresentable = (
        (r == float(params.r_minus))
        & (eps_minus > 0.0)
    )

    # ------------------------------------------------------------
    # Comparaisons.
    # ------------------------------------------------------------

    metrics_local = comparison_metrics(
        q_reference,
        q_current_local,
    )

    metrics_median = comparison_metrics(
        q_reference,
        q_current_median,
    )

    metrics_local_median = comparison_metrics(
        q_current_local,
        q_current_median,
    )

    # Comparaison des dérivées secondes.
    d2_metrics_local = comparison_metrics(
        second_amplitude_direct,
        second_amplitude_current_local,
    )

    d2_metrics_median = comparison_metrics(
        second_amplitude_direct,
        second_amplitude_current_median,
    )

    print("=== COURANT RADIAL ===")
    print("Courant médian :", current_median)
    print("Courant moyen :", current_mean)
    print("Courant minimum :", current_min)
    print("Courant maximum :", current_max)
    print(
        "Écart relatif maximal au courant médian :",
        current_relative_max_deviation,
    )
    print(
        "Étendue relative du courant :",
        current_relative_range,
    )
    print()

    print("=== COMPARAISON DE A'' ===")
    print(
        "Direct / courant local :",
        d2_metrics_local,
    )
    print(
        "Direct / courant médian :",
        d2_metrics_median,
    )
    print()

    print("=== COMPARAISON DE Q ===")
    print(
        "Référence / courant local :",
        metrics_local,
    )
    print(
        "Référence / courant médian :",
        metrics_median,
    )
    print(
        "Courant local / courant médian :",
        metrics_local_median,
    )
    print()

    # ------------------------------------------------------------
    # Transitions.
    # ------------------------------------------------------------

    profiles = {
        "reference": q_reference,
        "current_local": q_current_local,
        "current_median": q_current_median,
    }

    transition_results = {}
    csv_rows = []

    for method, q in profiles.items():
        transitions = transition_list(
            q,
            r,
            rstar,
            eps_minus,
            nonrepresentable,
        )

        transition_results[method] = transitions

        print(f"=== TRANSITIONS : {method} ===")
        print("Nombre :", len(transitions))

        for t in transitions:
            print(
                f"{t['number']:02d} | "
                f"{t['sign_before']} -> {t['sign_after']} | "
                f"log10(eps-)={t['log10_eps_minus']} | "
                f"r*={t['r_star']} | "
                f"zone non représentable="
                f"{t['touches_nonrepresentable']}"
            )

            csv_rows.append({
                "method": method,
                **t,
            })

        print()

    # ------------------------------------------------------------
    # Comparaison des positions transition par transition.
    # ------------------------------------------------------------

    reference_transitions = transition_results["reference"]

    position_comparisons = []

    for alternative_name in (
        "current_local",
        "current_median",
    ):
        alternative_transitions = transition_results[
            alternative_name
        ]

        print(
            f"=== POSITIONS : reference vs {alternative_name} ==="
        )

        if len(alternative_transitions) != len(reference_transitions):
            print(
                "Nombre différent de transitions :",
                len(reference_transitions),
                "vs",
                len(alternative_transitions),
            )
            continue

        for ref, alt in zip(
            reference_transitions,
            alternative_transitions,
        ):
            if (
                ref["log10_eps_minus"] is None
                or alt["log10_eps_minus"] is None
            ):
                delta_log = None
            else:
                delta_log = (
                    alt["log10_eps_minus"]
                    - ref["log10_eps_minus"]
                )

            delta_rstar = (
                alt["r_star"] - ref["r_star"]
            )

            row = {
                "alternative": alternative_name,
                "transition": ref["number"],
                "delta_log10_eps_minus": finite_number(delta_log),
                "delta_r_star": finite_number(delta_rstar),
                "reference_log10_eps_minus": ref["log10_eps_minus"],
                "alternative_log10_eps_minus": alt["log10_eps_minus"],
                "reference_r_star": ref["r_star"],
                "alternative_r_star": alt["r_star"],
                "reference_sign": (
                    ref["sign_before"],
                    ref["sign_after"],
                ),
                "alternative_sign": (
                    alt["sign_before"],
                    alt["sign_after"],
                ),
            }

            position_comparisons.append(row)

            print(
                f"{ref['number']:02d} | "
                f"delta log10(eps-)={delta_log} | "
                f"delta r*={delta_rstar:+.9e}"
            )

        print()

    # ------------------------------------------------------------
    # Rapport.
    # ------------------------------------------------------------

    output_dir = (
        Path(__file__).resolve().parent
        / "results_cauchy_current_identity"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "module_version": str(MODULE_VERSION),
        "parameters": {
            "M": M,
            "a": A,
            "omega": OMEGA,
            "l": ELL,
            "m": M_MODE,
            "mu": MU,
            "points": N_POINTS,
            "rtol": RTOL,
            "atol": ATOL,
            "theta": THETA,
        },
        "current": {
            "median": finite_number(current_median),
            "mean": finite_number(current_mean),
            "minimum": finite_number(current_min),
            "maximum": finite_number(current_max),
            "max_relative_deviation_from_median": finite_number(
                current_relative_max_deviation
            ),
            "relative_range": finite_number(
                current_relative_range
            ),
        },
        "second_derivative_comparison": {
            "direct_vs_local_current": d2_metrics_local,
            "direct_vs_median_current": d2_metrics_median,
        },
        "Q_comparison": {
            "reference_vs_local_current": metrics_local,
            "reference_vs_median_current": metrics_median,
            "local_vs_median_current": metrics_local_median,
        },
        "transition_counts": {
            name: len(items)
            for name, items in transition_results.items()
        },
        "transitions": transition_results,
        "position_comparisons": position_comparisons,
        "interpretation_limit": (
            "L'identité du courant est équivalente à la formule "
            "directe pour une solution exacte de psi'' + W psi = 0 "
            "avec W réel. Cette comparaison évalue la stabilité "
            "numérique de la dérivée seconde de l'amplitude ; elle "
            "ne constitue pas une validation physique de Q."
        ),
    }

    json_path = output_dir / "current_identity_report.json"
    csv_path = output_dir / "current_identity_transitions.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    fields = [
        "method",
        "number",
        "left_index",
        "right_index",
        "sign_before",
        "sign_after",
        "fraction",
        "log10_eps_minus",
        "r_star",
        "q_left",
        "q_right",
        "left_nonrepresentable",
        "right_nonrepresentable",
        "touches_nonrepresentable",
        "r_plateau",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=== FICHIERS ===")
    print("JSON :", json_path)
    print("CSV  :", csv_path)
    print()
    print("AUDIT DE L'IDENTITE DU COURANT TERMINE")


if __name__ == "__main__":
    main()
