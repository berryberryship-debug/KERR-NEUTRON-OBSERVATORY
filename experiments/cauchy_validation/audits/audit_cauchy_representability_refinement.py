#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Audit de représentabilité radiale et de convergence des transitions.

Résolutions :
    7200, 14400, 28800, 57600

Paramètres conservés :
    M=1, a=0.5
    omega=0.8, l=1, m=1, mu=0
    r* de -35 à 10
    rtol=1e-11, atol=1e-13

Diagnostics :
    - points de r arrondis à r_minus malgré eps_minus > 0 ;
    - plateaux de r et longueur maximale ;
    - position des transitions interpolées de Q ;
    - relation des transitions avec les zones non représentables ;
    - convergence des positions entre résolutions ;
    - comparaison des profils normalisés ;
    - contrôle du Wronskien et de la monotonie de z.

Les transitions restent des estimations interpolées.
Aucune interprétation physique n'est déduite automatiquement.
"""

from __future__ import annotations

import csv
import json
import math
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import (
    MODULE_VERSION,
    integrate_carter_radial,
    compute_conformal_factor_profile,
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

RESOLUTIONS = (7200, 14400, 28800, 57600)

M = 1.0
A = 0.5

OMEGA = 0.8
ELL = 1
M_MODE = 1
MU = 0.0

R_STAR_MIN = -35.0
R_STAR_MAX = 10.0

RTOL = 1e-11
ATOL = 1e-13

Q_ZERO_TOLERANCE = 1e-12


# ---------------------------------------------------------------------
# UTILITAIRES
# ---------------------------------------------------------------------

def json_number(value):
    """Convertit un nombre en valeur JSON finie ou None."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(result):
        return None

    return result


def contiguous_segments(indices):
    """Compte les groupes contigus dans une suite d'indices."""
    indices = np.asarray(indices, dtype=int)

    if indices.size == 0:
        return 0

    return int(1 + np.count_nonzero(np.diff(indices) > 1))


def plateau_diagnostics(r):
    """
    Mesure les répétitions consécutives de r.

    plateau_steps :
        nombre de paires adjacentes égales.

    plateau_segments :
        nombre de groupes contigus de répétitions.

    plateau_samples :
        nombre de points impliqués dans au moins une répétition.
    """
    r = np.asarray(r, dtype=np.float64)

    if r.ndim != 1 or len(r) < 2:
        raise ValueError("Grille r invalide.")

    equal_steps = np.flatnonzero(np.diff(r) == 0.0)

    plateau_sample_mask = np.zeros(len(r), dtype=bool)

    if equal_steps.size:
        plateau_sample_mask[equal_steps] = True
        plateau_sample_mask[equal_steps + 1] = True

    if equal_steps.size:
        run_lengths = []
        run_length = 1
        previous = int(equal_steps[0])

        for current_value in equal_steps[1:]:
            current = int(current_value)

            if current == previous + 1:
                run_length += 1
            else:
                run_lengths.append(run_length)
                run_length = 1

            previous = current

        run_lengths.append(run_length)
        longest_run_steps = max(run_lengths)
    else:
        longest_run_steps = 0

    return {
        "plateau_steps": int(equal_steps.size),
        "plateau_segments": contiguous_segments(equal_steps),
        "plateau_samples": int(
            np.count_nonzero(plateau_sample_mask)
        ),
        "longest_plateau_steps": int(longest_run_steps),
        "longest_plateau_samples": (
            int(longest_run_steps + 1)
            if longest_run_steps
            else 0
        ),
        "plateau_step_indices": equal_steps,
        "plateau_sample_mask": plateau_sample_mask,
    }


def locate_transitions(result, q, nonrepresentable_mask):
    """
    Localise par interpolation linéaire les changements de signe de Q.

    Les positions sont estimées à partir des deux échantillons
    qui encadrent chaque changement de signe.
    """
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(result.r_grid, dtype=np.float64)
    rstar = np.asarray(result.r_star_grid, dtype=np.float64)
    eps = np.asarray(result.eps_minus_grid, dtype=np.float64)

    if not (
        len(q) == len(r) == len(rstar) == len(eps)
        == len(nonrepresentable_mask)
    ):
        raise ValueError(
            "Les profils Q, r, r* et eps_minus n'ont pas "
            "la même longueur."
        )

    transitions = []

    for i in range(len(q) - 1):
        q0 = float(q[i])
        q1 = float(q[i + 1])

        if not (math.isfinite(q0) and math.isfinite(q1)):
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

        log_eps0 = (
            math.log10(float(eps[i]))
            if eps[i] > 0.0
            else float("nan")
        )

        log_eps1 = (
            math.log10(float(eps[i + 1]))
            if eps[i + 1] > 0.0
            else float("nan")
        )

        log_eps_root = (
            log_eps0 + fraction * (log_eps1 - log_eps0)
            if math.isfinite(log_eps0)
            and math.isfinite(log_eps1)
            else float("nan")
        )

        rstar_root = (
            float(rstar[i])
            + fraction * float(rstar[i + 1] - rstar[i])
        )

        r_root = (
            float(r[i])
            + fraction * float(r[i + 1] - r[i])
        )

        left_nonrep = bool(nonrepresentable_mask[i])
        right_nonrep = bool(nonrepresentable_mask[i + 1])

        touches_nonrep = left_nonrep or right_nonrep

        plateau_bracket = bool(r[i] == r[i + 1])

        if plateau_bracket:
            zone = "dans_un_plateau_de_r"
        elif touches_nonrep:
            zone = "dans_ou_au_bord_de_la_zone_non_representable"
        else:
            zone = "avant_la_zone_non_representable"

        transitions.append({
            "number": int(len(transitions) + 1),
            "sign_before": "+" if q0 > 0 else "-",
            "sign_after": "+" if q1 > 0 else "-",
            "left_index": int(i),
            "right_index": int(i + 1),
            "fraction": json_number(fraction),
            "log10_eps_minus": json_number(log_eps_root),
            "r_star": json_number(rstar_root),
            "r_interpolated": json_number(r_root),
            "r_left": json_number(r[i]),
            "r_right": json_number(r[i + 1]),
            "left_nonrepresentable": left_nonrep,
            "right_nonrepresentable": right_nonrep,
            "touches_nonrepresentable_zone": touches_nonrep,
            "plateau_bracket": plateau_bracket,
            "zone": zone,
        })

    return transitions


# ---------------------------------------------------------------------
# AUDIT D'UNE RÉSOLUTION
# ---------------------------------------------------------------------

def run_resolution(params, n_points, reference=None):
    started = time.perf_counter()

    result = integrate_carter_radial(
        params=params,
        omega=OMEGA,
        l=ELL,
        m=M_MODE,
        mu=MU,
        r_star_min=R_STAR_MIN,
        r_star_max=R_STAR_MAX,
        num_points=n_points,
        rtol=RTOL,
        atol=ATOL,
    )

    q, omega_sq = compute_conformal_factor_profile(result)

    elapsed = time.perf_counter() - started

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
    q = np.asarray(q, dtype=np.float64)

    if len(r) != n_points:
        raise RuntimeError(
            f"{n_points} points demandés, {len(r)} obtenus."
        )

    r_minus = float(params.r_minus)

    # Un point est non représentable distinctement par rapport à
    # l'horizon interne lorsque r est arrondi exactement à r_minus
    # alors que l'offset logarithmique conserve eps_minus > 0.
    nonrepresentable_mask = (
        (r == r_minus)
        & (eps_minus > 0.0)
    )

    horizon_equal_mask = (r == r_minus)

    nonrep_indices = np.flatnonzero(nonrepresentable_mask)

    plateau = plateau_diagnostics(r)

    transitions = locate_transitions(
        result,
        q,
        nonrepresentable_mask,
    )

    finite_q = np.isfinite(q)

    if not np.any(finite_q):
        raise RuntimeError("Le profil Q ne contient aucune valeur finie.")

    q_finite = q[finite_q]

    q_positive = int(np.count_nonzero(q_finite > 0.0))
    q_negative = int(np.count_nonzero(q_finite < 0.0))
    q_near_zero = int(
        np.count_nonzero(
            np.abs(q_finite) <= Q_ZERO_TOLERANCE
        )
    )

    q_scale = float(np.max(np.abs(q_finite)))

    if not math.isfinite(q_scale) or q_scale == 0.0:
        raise RuntimeError("Normalisation du profil Q impossible.")

    q_normalized = q / q_scale

    # Comparaison des profils sur la grille de référence 7200.
    if reference is None:
        profile_max_diff = 0.0
        profile_rms_diff = 0.0
        reference_data = {
            "r_star": rstar.copy(),
            "q_normalized": q_normalized.copy(),
        }
    else:
        ref_grid = reference["r_star"]
        ref_q = reference["q_normalized"]

        current_interp = np.interp(
            ref_grid,
            rstar[finite_q],
            q_normalized[finite_q],
        )

        difference = current_interp - ref_q

        profile_max_diff = float(
            np.max(np.abs(difference))
        )

        profile_rms_diff = float(
            np.sqrt(np.mean(difference**2))
        )

        reference_data = reference

    # Monotonie de z.
    z_grid = getattr(result, "z_grid", None)

    if z_grid is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            z_grid = np.log(eps_minus) - np.log(eps_plus)

    z_grid = np.asarray(z_grid, dtype=np.float64)

    z_monotone = bool(
        len(z_grid) == len(r)
        and np.all(np.isfinite(z_grid))
        and np.all(np.diff(z_grid) < 0.0)
    )

    # Diagnostics fournis directement par la structure locale,
    # s'ils existent dans cette version du module.
    stored_nonrep = getattr(
        result,
        "r_grid_nonrepresentable_points",
        None,
    )

    stored_plateau_steps = getattr(
        result,
        "r_grid_non_strict_steps",
        None,
    )

    wronskian = json_number(
        getattr(result, "wronskian_drift", float("nan"))
    )

    report = {
        "resolution": int(n_points),
        "elapsed_seconds": json_number(elapsed),
        "points_obtained": int(len(r)),
        "r_minus": json_number(r_minus),
        "r_min": json_number(np.min(r)),
        "r_max": json_number(np.max(r)),

        "nonrepresentable_points": int(
            np.count_nonzero(nonrepresentable_mask)
        ),
        "nonrepresentable_fraction": json_number(
            np.mean(nonrepresentable_mask)
        ),
        "r_equal_horizon_points": int(
            np.count_nonzero(horizon_equal_mask)
        ),
        "first_nonrepresentable_index": (
            int(nonrep_indices[0])
            if nonrep_indices.size
            else None
        ),
        "last_nonrepresentable_index": (
            int(nonrep_indices[-1])
            if nonrep_indices.size
            else None
        ),
        "nonrepresentable_segments": contiguous_segments(
            nonrep_indices
        ),

        "plateau_steps": plateau["plateau_steps"],
        "plateau_segments": plateau["plateau_segments"],
        "plateau_samples": plateau["plateau_samples"],
        "longest_plateau_steps": plateau["longest_plateau_steps"],
        "longest_plateau_samples": plateau["longest_plateau_samples"],

        "stored_nonrepresentable_points": (
            int(stored_nonrep)
            if stored_nonrep is not None
            else None
        ),
        "stored_plateau_steps": (
            int(stored_plateau_steps)
            if stored_plateau_steps is not None
            else None
        ),

        "q_positive": q_positive,
        "q_negative": q_negative,
        "q_near_zero": q_near_zero,
        "transitions_count": int(len(transitions)),

        # Correction : le libellé doit correspondre exactement
        # à la valeur attribuée dans locate_transitions().
        "transitions_before_nonrepresentable_zone": sum(
            t["zone"] == "avant_la_zone_non_representable"
            for t in transitions
        ),

        "transitions_touching_nonrepresentable_zone": sum(
            t["touches_nonrepresentable_zone"]
            for t in transitions
        ),
        "transitions_on_r_plateau": sum(
            t["plateau_bracket"]
            for t in transitions
        ),

        "wronskian_relative_drift": wronskian,
        "wronskian_relative_defined": bool(
            getattr(result, "wronskian_relative_defined", False)
        ),
        "high_quality_flag": bool(
            getattr(result, "is_high_quality", False)
        ),
        "z_strictly_decreasing": z_monotone,

        "profile_normalized_max_difference": json_number(
            profile_max_diff
        ),
        "profile_normalized_rms_difference": json_number(
            profile_rms_diff
        ),

        "transitions": transitions,
    }

    return report, reference_data


# ---------------------------------------------------------------------
# EXÉCUTION
# ---------------------------------------------------------------------

def main():
    params = KerrParameters(M=M, a=A)

    print("=== AUDIT DE REPRÉSENTABILITÉ RADIALE ===")
    print(f"Module integrate_modes : {MODULE_VERSION}")
    print(f"M={M} | a={A} | chi={A/M}")
    print(
        f"omega={OMEGA} | l={ELL} | m={M_MODE} | mu={MU}"
    )
    print(f"r* : {R_STAR_MIN} à {R_STAR_MAX}")
    print(f"rtol={RTOL} | atol={ATOL}")
    print(f"Résolutions : {RESOLUTIONS}")
    print()

    reports = []
    csv_rows = []
    reference = None
    previous_transitions = None

    for n_points in RESOLUTIONS:
        print(f"=== RÉSOLUTION : {n_points} ===")

        report, reference = run_resolution(
            params,
            n_points,
            reference=reference,
        )

        transitions = report["transitions"]

        # Écarts de position par rapport à la résolution précédente.
        if previous_transitions is not None:
            if len(previous_transitions) == len(transitions):
                for current, previous in zip(
                    transitions,
                    previous_transitions,
                ):
                    old_log = previous["log10_eps_minus"]
                    new_log = current["log10_eps_minus"]

                    old_rs = previous["r_star"]
                    new_rs = current["r_star"]

                    current["delta_log10_eps_from_previous"] = (
                        json_number(new_log - old_log)
                        if old_log is not None and new_log is not None
                        else None
                    )

                    current["delta_r_star_from_previous"] = (
                        json_number(new_rs - old_rs)
                        if old_rs is not None and new_rs is not None
                        else None
                    )
            else:
                print(
                    "ATTENTION : le nombre de transitions diffère "
                    "de la résolution précédente."
                )

        print(f"Temps : {report['elapsed_seconds']:.3f} s")
        print(
            "Points non représentables : "
            f"{report['nonrepresentable_points']}"
        )
        print(
            "Fraction non représentable : "
            f"{100.0 * report['nonrepresentable_fraction']:.6f} %"
        )
        print(
            "Points arrondis à r_minus : "
            f"{report['r_equal_horizon_points']}"
        )
        print(
            "Première position non représentable : "
            f"{report['first_nonrepresentable_index']}"
        )
        print(
            "Plateaux : "
            f"{report['plateau_steps']} pas répétés | "
            f"{report['plateau_segments']} segments | "
            f"{report['plateau_samples']} points concernés"
        )
        print(
            "Plus long plateau : "
            f"{report['longest_plateau_samples']} points"
        )

        print(
            "Q positifs : "
            f"{report['q_positive']} | "
            f"Q négatifs : {report['q_negative']} | "
            f"proches de zéro : {report['q_near_zero']}"
        )
        print(f"Transitions : {report['transitions_count']}")
        print(
            "Transitions avant zone non représentable : "
            f"{report['transitions_before_nonrepresentable_zone']}"
        )
        print(
            "Transitions touchant cette zone : "
            f"{report['transitions_touching_nonrepresentable_zone']}"
        )
        print(
            "Transitions sur un plateau de r : "
            f"{report['transitions_on_r_plateau']}"
        )
        print(
            "Wronskien relatif : "
            f"{report['wronskian_relative_drift']}"
        )
        print(
            "Wronskien relatif défini : "
            f"{report['wronskian_relative_defined']}"
        )
        print(f"Indicateur qualité : {report['high_quality_flag']}")
        print(f"Monotonie z : {report['z_strictly_decreasing']}")
        print(
            "Écart profil normalisé maximal : "
            f"{report['profile_normalized_max_difference']}"
        )
        print(
            "Écart profil normalisé RMS : "
            f"{report['profile_normalized_rms_difference']}"
        )

        print("--- TRANSITIONS ---")

        for transition in transitions:
            delta_log = transition.get(
                "delta_log10_eps_from_previous"
            )
            delta_rs = transition.get(
                "delta_r_star_from_previous"
            )

            print(
                f"{transition['number']:02d} | "
                f"{transition['sign_before']} -> "
                f"{transition['sign_after']} | "
                f"log10(eps-)={transition['log10_eps_minus']} | "
                f"r*={transition['r_star']} | "
                f"zone={transition['zone']} | "
                f"plateau={transition['plateau_bracket']}"
            )

            if delta_log is not None:
                print(
                    f"     déplacement : "
                    f"delta log10(eps-)={delta_log:+.9e} | "
                    f"delta r*={delta_rs:+.9e}"
                )

            csv_rows.append({
                "resolution": n_points,
                "transition": transition["number"],
                "sign_before": transition["sign_before"],
                "sign_after": transition["sign_after"],
                "left_index": transition["left_index"],
                "right_index": transition["right_index"],
                "fraction": transition["fraction"],
                "log10_eps_minus": transition["log10_eps_minus"],
                "r_star": transition["r_star"],
                "r_interpolated": transition["r_interpolated"],
                "left_nonrepresentable": transition[
                    "left_nonrepresentable"
                ],
                "right_nonrepresentable": transition[
                    "right_nonrepresentable"
                ],
                "touches_nonrepresentable_zone": transition[
                    "touches_nonrepresentable_zone"
                ],
                "plateau_bracket": transition["plateau_bracket"],
                "zone": transition["zone"],
                "delta_log10_eps_from_previous": transition.get(
                    "delta_log10_eps_from_previous"
                ),
                "delta_r_star_from_previous": transition.get(
                    "delta_r_star_from_previous"
                ),
            })

        print()

        reports.append(report)
        previous_transitions = transitions

    # -----------------------------------------------------------------
    # BILAN
    # -----------------------------------------------------------------

    transition_counts = [
        report["transitions_count"]
        for report in reports
    ]

    stable_count = (
        len(set(transition_counts)) == 1
    )

    print("=== BILAN FINAL ===")
    print("Nombre de transitions :", transition_counts)
    print("Nombre stable :", stable_count)
    print()

    output_dir = (
        Path(__file__).resolve().parent
        / "results_cauchy_representability_refinement"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    json_path = output_dir / "representability_refinement_report.json"
    csv_path = output_dir / "representability_transitions.csv"

    complete_report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "module_version": str(MODULE_VERSION),
        "parameters": {
            "M": M,
            "a": A,
            "chi": A / M,
            "omega": OMEGA,
            "l": ELL,
            "m": M_MODE,
            "mu": MU,
            "r_star_min": R_STAR_MIN,
            "r_star_max": R_STAR_MAX,
            "rtol": RTOL,
            "atol": ATOL,
            "q_zero_tolerance": Q_ZERO_TOLERANCE,
        },
        "resolutions": list(RESOLUTIONS),
        "transition_counts": transition_counts,
        "transition_count_stable": bool(stable_count),
        "results": reports,
        "interpretation_limit": (
            "Les transitions sont des estimations interpolées. "
            "La stabilité numérique ne démontre pas leur signification "
            "physique. Les points non représentables et les plateaux "
            "de r doivent être considérés séparément."
        ),
    }

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            complete_report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    csv_fields = [
        "resolution",
        "transition",
        "sign_before",
        "sign_after",
        "left_index",
        "right_index",
        "fraction",
        "log10_eps_minus",
        "r_star",
        "r_interpolated",
        "left_nonrepresentable",
        "right_nonrepresentable",
        "touches_nonrepresentable_zone",
        "plateau_bracket",
        "zone",
        "delta_log10_eps_from_previous",
        "delta_r_star_from_previous",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=csv_fields,
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("JSON :", json_path)
    print("CSV  :", csv_path)
    print()
    print("AUDIT TERMINE")


if __name__ == "__main__":
    main()
