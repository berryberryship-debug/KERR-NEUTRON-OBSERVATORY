#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Audit de Q avec le courant fixé par la condition initiale."""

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

def finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return result if math.isfinite(result) else None


def relative_metrics(reference, candidate):
    """Calcule les écarts entre deux profils sur leurs points finis."""

    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)

    if reference.shape != candidate.shape:
        raise ValueError(
            "Les profils de comparaison doivent avoir la même forme."
        )

    mask = np.isfinite(reference) & np.isfinite(candidate)

    if not np.any(mask):
        return {
            "common_points": 0,
            "max_absolute": None,
            "rms_absolute": None,
            "relative_median": None,
            "relative_p95": None,
            "relative_p99": None,
            "relative_max": None,
        }

    ref = reference[mask]
    alt = candidate[mask]

    difference = np.abs(ref - alt)

    scale = np.maximum(
        np.maximum(np.abs(ref), np.abs(alt)),
        1e-300,
    )

    relative = difference / scale

    return {
        "common_points": int(np.count_nonzero(mask)),
        "max_absolute": finite(np.max(difference)),
        "rms_absolute": finite(np.sqrt(np.mean(difference**2))),
        "relative_median": finite(np.median(relative)),
        "relative_p95": finite(np.percentile(relative, 95)),
        "relative_p99": finite(np.percentile(relative, 99)),
        "relative_max": finite(np.max(relative)),
    }


def construct_q(
    second_amplitude,
    amplitude,
    first_amplitude,
    r,
    delta,
    theta,
):
    """Reconstruit Q avec la géométrie de l'opérateur existant."""

    second_amplitude = np.asarray(
        second_amplitude,
        dtype=np.float64,
    )
    amplitude = np.asarray(amplitude, dtype=np.float64)
    first_amplitude = np.asarray(first_amplitude, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)

    if not (
        second_amplitude.shape
        == amplitude.shape
        == first_amplitude.shape
        == r.shape
        == delta.shape
    ):
        raise ValueError(
            "Les tableaux de reconstruction de Q "
            "doivent avoir la même forme."
        )

    D = r**2 + A**2
    sigma = r**2 + A**2 * np.cos(theta)**2

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        dr_drstar = delta / D

        d2r_drstar2 = (
            delta
            * (
                (2.0 * r - 2.0 * M) * D
                - 2.0 * r * delta
            )
            / D**3
        )

        f = D**(-0.5)
        df_dr = -r * D**(-1.5)
        d2f_dr2 = (2.0 * r**2 - A**2) * D**(-2.5)

        df_drstar = df_dr * dr_drstar

        d2f_drstar2 = (
            d2f_dr2 * dr_drstar**2
            + df_dr * d2r_drstar2
        )

        R = amplitude * f

        dR = (
            first_amplitude * f
            + amplitude * df_drstar
        )

        d2R = (
            second_amplitude * f
            + 2.0 * first_amplitude * df_drstar
            + amplitude * d2f_drstar2
        )

        operator = D**2 / delta * d2R + 2.0 * r * dR
        q = -operator / (sigma * R)

    q = np.asarray(q, dtype=np.float64)
    q[~np.isfinite(q)] = np.nan

    return q


def find_transitions(q, rstar, eps_minus, r, r_minus):
    """
    Détecte les changements de signe et interpole leurs positions.

    Les plateaux radiaux et les transitions touchant une zone
    non représentable sont enregistrés séparément.
    """

    q = np.asarray(q, dtype=np.float64)
    rstar = np.asarray(rstar, dtype=np.float64)
    eps_minus = np.asarray(eps_minus, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)

    if not (
        len(q)
        == len(rstar)
        == len(eps_minus)
        == len(r)
    ):
        raise ValueError(
            "Les tableaux de transition doivent avoir "
            "la même longueur."
        )

    result = []

    nonrepresentable = (
        (r == r_minus)
        & (eps_minus > 0.0)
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

        if not 0.0 <= fraction <= 1.0:
            continue

        e0 = float(eps_minus[i])
        e1 = float(eps_minus[i + 1])

        if (
            not math.isfinite(e0)
            or not math.isfinite(e1)
            or e0 <= 0.0
            or e1 <= 0.0
        ):
            logeps = None
        else:
            logeps = (
                math.log10(e0)
                + fraction * (
                    math.log10(e1) - math.log10(e0)
                )
            )

        root_rstar = (
            float(rstar[i])
            + fraction * float(rstar[i + 1] - rstar[i])
        )

        plateau = bool(r[i] == r[i + 1])

        touches_nonrep = bool(
            nonrepresentable[i]
            or nonrepresentable[i + 1]
        )

        result.append({
            "number": len(result) + 1,
            "left_index": int(i),
            "right_index": int(i + 1),
            "sign_before": "+" if q0 > 0 else "-",
            "sign_after": "+" if q1 > 0 else "-",
            "log10_eps_minus": finite(logeps),
            "r_star": finite(root_rstar),
            "plateau_r": plateau,
            "touches_nonrepresentable": touches_nonrep,
        })

    return result


# ---------------------------------------------------------------------
# CALCUL
# ---------------------------------------------------------------------

def main():
    print("=== AUDIT DU COURANT INITIAL ===")
    print("Module :", MODULE_VERSION)
    print(f"M={M} | a={A} | omega={OMEGA}")
    print(f"l={ELL} | m={M_MODE} | mu={MU}")
    print(f"Points : {N_POINTS}")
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
    psi = np.asarray(result.psi, dtype=np.complex128)
    dpsi = np.asarray(result.dpsi_drstar, dtype=np.complex128)
    W = np.asarray(result.W_potential, dtype=np.float64)

    eps_minus = np.asarray(
        result.eps_minus_grid,
        dtype=np.float64,
    )
    eps_plus = np.asarray(
        result.eps_plus_grid,
        dtype=np.float64,
    )

    if not (
        len(r)
        == len(rstar)
        == len(psi)
        == len(dpsi)
        == len(W)
        == len(q_reference)
        == len(eps_minus)
        == len(eps_plus)
    ):
        raise RuntimeError(
            "Longueurs de profils incompatibles."
        )

    amplitude = np.abs(psi)

    valid = (
        np.isfinite(amplitude)
        & (amplitude > DEFAULT_AMPLITUDE_FLOOR)
        & np.isfinite(psi.real)
        & np.isfinite(psi.imag)
        & np.isfinite(dpsi.real)
        & np.isfinite(dpsi.imag)
        & np.isfinite(W)
        & np.isfinite(eps_minus)
        & np.isfinite(eps_plus)
    )

    if not np.all(valid):
        raise RuntimeError(
            "Des valeurs non finies ou des amplitudes sous le "
            "plancher admis empêchent la comparaison complète."
        )

    # ------------------------------------------------------------
    # Courant initial analytique.
    # ------------------------------------------------------------

    k_plus = float(
        OMEGA - M_MODE * params.omega_H_plus
    )

    phase_initial = -k_plus * R_STAR_MIN

    psi0_theoretical = np.exp(
        1j * phase_initial
    )

    dpsi0_theoretical = (
        -1j * k_plus * psi0_theoretical
    )

    J0_analytic = float(
        np.imag(
            np.conj(psi0_theoretical)
            * dpsi0_theoretical
        )
    )

    J0_sample = float(
        np.imag(
            np.conj(psi[0])
            * dpsi[0]
        )
    )

    if abs(J0_analytic) <= np.finfo(np.float64).tiny:
        raise RuntimeError(
            "Le courant initial analytique est trop petit "
            "pour définir une déviation relative."
        )

    # ------------------------------------------------------------
    # Courant intégré.
    # ------------------------------------------------------------

    current_local = np.imag(
        np.conj(psi) * dpsi
    )

    current_median = float(
        np.median(current_local)
    )

    current_mean = float(
        np.mean(current_local)
    )

    initial_difference = abs(
        J0_sample - J0_analytic
    )

    median_difference = abs(
        current_median - J0_analytic
    )

    max_current_deviation = float(
        np.max(
            np.abs(current_local - J0_analytic)
        )
    )

    relative_current_deviation = (
        max_current_deviation / abs(J0_analytic)
    )

    # ------------------------------------------------------------
    # Amplitude et dérivée première.
    # ------------------------------------------------------------

    first_amplitude = (
        np.real(np.conj(psi) * dpsi)
        / amplitude
    )

    # ------------------------------------------------------------
    # Trois expressions de A''.
    # ------------------------------------------------------------

    second_direct = (
        (
            np.abs(dpsi)**2
            - W * amplitude**2
            - first_amplitude**2
        )
        / amplitude
    )

    second_local = (
        current_local**2 / amplitude**3
        - W * amplitude
    )

    second_initial = (
        J0_analytic**2 / amplitude**3
        - W * amplitude
    )

    second_median = (
        current_median**2 / amplitude**3
        - W * amplitude
    )

    # ------------------------------------------------------------
    # Reconstruction de Q.
    # ------------------------------------------------------------

    delta = -eps_minus * eps_plus

    q_local = construct_q(
        second_local,
        amplitude,
        first_amplitude,
        r,
        delta,
        THETA,
    )

    q_initial = construct_q(
        second_initial,
        amplitude,
        first_amplitude,
        r,
        delta,
        THETA,
    )

    q_median = construct_q(
        second_median,
        amplitude,
        first_amplitude,
        r,
        delta,
        THETA,
    )

    # ------------------------------------------------------------
    # Mesures globales.
    # ------------------------------------------------------------

    print("=== COURANT ===")
    print("k_plus :", k_plus)
    print("J initial analytique :", J0_analytic)
    print("J au premier point intégré :", J0_sample)
    print("J médian :", current_median)
    print("J moyen :", current_mean)
    print("Écart initial / analytique :", initial_difference)
    print("Écart médiane / analytique :", median_difference)
    print(
        "Déviation relative maximale :",
        relative_current_deviation,
    )
    print()

    print("=== COMPARAISON DE Q ===")

    metrics_local = relative_metrics(
        q_reference,
        q_local,
    )

    metrics_initial = relative_metrics(
        q_reference,
        q_initial,
    )

    metrics_median = relative_metrics(
        q_reference,
        q_median,
    )

    print("Référence / courant local :", metrics_local)
    print("Référence / courant initial :", metrics_initial)
    print("Référence / courant médian :", metrics_median)
    print()

    # ------------------------------------------------------------
    # Transitions des quatre profils.
    # ------------------------------------------------------------

    profiles = {
        "reference": q_reference,
        "current_local": q_local,
        "current_initial": q_initial,
        "current_median": q_median,
    }

    transition_results = {}

    for name, profile in profiles.items():
        transitions = find_transitions(
            profile,
            rstar,
            eps_minus,
            r,
            float(params.r_minus),
        )

        transition_results[name] = transitions

        print(f"=== TRANSITIONS : {name} ===")
        print("Nombre :", len(transitions))

        for t in transitions:
            logeps_value = t["log10_eps_minus"]
            rstar_value = t["r_star"]

            logeps_text = (
                f"{logeps_value:.12f}"
                if logeps_value is not None
                else "indisponible"
            )

            rstar_text = (
                f"{rstar_value:.12f}"
                if rstar_value is not None
                else "indisponible"
            )

            print(
                f"{t['number']:02d} | "
                f"{t['sign_before']} -> {t['sign_after']} | "
                f"log10(eps-)={logeps_text} | "
                f"r*={rstar_text} | "
                f"plateau={t['plateau_r']} | "
                f"nonrep={t['touches_nonrepresentable']}"
            )

        print()

    # ------------------------------------------------------------
    # Déplacements par rapport à la référence.
    # ------------------------------------------------------------

    position_comparisons = []

    reference_transitions = transition_results["reference"]

    for name in (
        "current_initial",
        "current_median",
    ):
        alternative = transition_results[name]

        print(f"=== POSITIONS : reference / {name} ===")

        if len(reference_transitions) != len(alternative):
            print(
                "Nombre différent de transitions :",
                len(reference_transitions),
                "contre",
                len(alternative),
            )
            continue

        for ref, alt in zip(
            reference_transitions,
            alternative,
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

            if (
                ref["r_star"] is None
                or alt["r_star"] is None
            ):
                delta_rstar = None
            else:
                delta_rstar = (
                    alt["r_star"] - ref["r_star"]
                )

            row = {
                "method": name,
                "transition": ref["number"],
                "delta_log10_eps_minus": finite(delta_log),
                "delta_r_star": finite(delta_rstar),
            }

            position_comparisons.append(row)

            delta_log_text = (
                f"{delta_log:+.9e}"
                if delta_log is not None
                else "indisponible"
            )

            delta_rstar_text = (
                f"{delta_rstar:+.9e}"
                if delta_rstar is not None
                else "indisponible"
            )

            print(
                f"{ref['number']:02d} | "
                f"delta log10(eps-)={delta_log_text} | "
                f"delta r*={delta_rstar_text}"
            )

        print()

    # ------------------------------------------------------------
    # Exports.
    # ------------------------------------------------------------

    output_dir = (
        Path(__file__).resolve().parent
        / "results_cauchy_initial_current"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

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
            "k_plus": finite(k_plus),
            "analytic_initial": finite(J0_analytic),
            "integrated_first_sample": finite(J0_sample),
            "integrated_median": finite(current_median),
            "integrated_mean": finite(current_mean),
            "initial_absolute_difference": finite(initial_difference),
            "median_absolute_difference": finite(median_difference),
            "max_relative_deviation_from_initial": finite(
                relative_current_deviation
            ),
        },
        "Q_metrics": {
            "reference_vs_local": metrics_local,
            "reference_vs_initial": metrics_initial,
            "reference_vs_median": metrics_median,
        },
        "transition_counts": {
            name: len(items)
            for name, items in transition_results.items()
        },
        "transitions": transition_results,
        "position_comparisons": position_comparisons,
        "interpretation_limit": (
            "Le courant initial découle de la condition de phase "
            "du solveur. Sa conservation teste l'intégration d'une "
            "équation à potentiel réel, pas sa validité physique."
        ),
    }

    json_path = output_dir / "initial_current_report.json"
    csv_path = output_dir / "initial_current_transitions.csv"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    rows = []

    for method, transitions in transition_results.items():
        for transition in transitions:
            rows.append({
                "method": method,
                **transition,
            })

    fields = [
        "method",
        "number",
        "left_index",
        "right_index",
        "sign_before",
        "sign_after",
        "log10_eps_minus",
        "r_star",
        "plateau_r",
        "touches_nonrepresentable",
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
        writer.writerows(rows)

    print("=== FICHIERS ===")
    print("JSON :", json_path)
    print("CSV  :", csv_path)
    print("AUDIT DU COURANT INITIAL TERMINE")


if __name__ == "__main__":
    main()
