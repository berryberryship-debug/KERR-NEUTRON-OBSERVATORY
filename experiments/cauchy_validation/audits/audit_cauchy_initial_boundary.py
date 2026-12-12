#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Sensibilité des transitions à la position de la condition initiale."""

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

M = 1.0
A = 0.5
OMEGA = 0.8
ELL = 1
M_MODE = 1
MU = 0.0

R_STAR_MAX = 10.0
STARTS = (-25.0, -35.0, -45.0)
REFERENCE_START = -35.0

COMMON_MIN = -10.0

# 57 600 intervalles sur [-35, 10].
REFERENCE_STEP = 45.0 / 57600.0

RTOL = 1e-11
ATOL = 1e-13
THETA = np.pi / 4.0

GRID_ALIGNMENT_ATOL = 1e-10


# ---------------------------------------------------------------------
# OUTILS
# ---------------------------------------------------------------------

def finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return result if math.isfinite(result) else None


def point_count(start):
    """Calcule le nombre de points en conservant le pas de référence."""

    intervals_float = (
        (R_STAR_MAX - start) / REFERENCE_STEP
    )

    intervals = int(round(intervals_float))

    reconstructed_length = intervals * REFERENCE_STEP
    expected_length = R_STAR_MAX - start

    if not math.isclose(
        reconstructed_length,
        expected_length,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            f"Grille incompatible avec le pas pour départ {start}."
        )

    return intervals + 1


def common_slice_indices(start):
    """
    Retourne les indices de l'intervalle commun.

    Les bornes doivent être exactement alignées, à la tolérance
    numérique indiquée, sur le pas de grille de référence.
    """

    start_offset = (
        (COMMON_MIN - start) / REFERENCE_STEP
    )

    end_offset = (
        (R_STAR_MAX - start) / REFERENCE_STEP
    )

    first_index = int(round(start_offset))
    last_index = int(round(end_offset))

    if not math.isclose(
        start_offset,
        first_index,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"La borne COMMON_MIN n'est pas alignée "
            f"sur la grille pour le départ {start}."
        )

    if not math.isclose(
        end_offset,
        last_index,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"La borne R_STAR_MAX n'est pas alignée "
            f"sur la grille pour le départ {start}."
        )

    if first_index < 0 or last_index < first_index:
        raise ValueError(
            f"Indices de grille invalides pour le départ {start}."
        )

    return first_index, last_index + 1


def profile_metrics(reference, candidate):
    """Compare deux profils sur leurs points communs finis."""

    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)

    if reference.shape != candidate.shape:
        raise ValueError(
            "Les profils comparés doivent avoir la même forme."
        )

    mask = (
        np.isfinite(reference)
        & np.isfinite(candidate)
    )

    if not np.any(mask):
        raise RuntimeError("Aucun point commun fini.")

    ref = reference[mask]
    alt = candidate[mask]

    diff = np.abs(alt - ref)

    scale = np.maximum(
        np.maximum(np.abs(ref), np.abs(alt)),
        1e-300,
    )

    relative = diff / scale
    ref_scale = max(float(np.max(np.abs(ref))), 1e-300)

    with np.errstate(
        over="ignore",
        invalid="ignore",
    ):
        rms_absolute = np.sqrt(np.mean(diff**2))
        rms_normalized = rms_absolute / ref_scale

    return {
        "common_points": int(np.count_nonzero(mask)),
        "max_absolute_difference": finite(np.max(diff)),
        "rms_absolute_difference": finite(rms_absolute),
        "rms_difference_normalized": finite(rms_normalized),
        "relative_median": finite(np.median(relative)),
        "relative_p95": finite(np.percentile(relative, 95)),
        "relative_p99": finite(np.percentile(relative, 99)),
        "relative_max": finite(np.max(relative)),
    }


def locate_transitions(q, rstar, eps_minus, r, r_minus):
    """
    Localise les changements de signe de Q.

    Enregistre les plateaux radiaux et les transitions touchant
    une zone non représentable.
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

    transitions = []

    nonrep = (
        (r == r_minus)
        & np.isfinite(eps_minus)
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

        if not math.isfinite(denominator) or denominator == 0.0:
            continue

        fraction = -q0 / denominator

        if not (
            math.isfinite(fraction)
            and 0.0 <= fraction <= 1.0
        ):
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

        transitions.append({
            "number": len(transitions) + 1,
            "sign_before": "+" if q0 > 0.0 else "-",
            "sign_after": "+" if q1 > 0.0 else "-",
            "log10_eps_minus": finite(logeps),
            "r_star": finite(root_rstar),
            "plateau_r": bool(r[i] == r[i + 1]),
            "touches_nonrepresentable": bool(
                nonrep[i] or nonrep[i + 1]
            ),
            "left_index": int(i),
            "right_index": int(i + 1),
        })

    return transitions


# ---------------------------------------------------------------------
# SIMULATION D'UN CAS
# ---------------------------------------------------------------------

def run_case(start, params):
    n_points = point_count(start)

    print(
        f"=== DÉPART r*={start:g} | "
        f"points={n_points} ==="
    )

    begin = time.perf_counter()

    result = integrate_carter_radial(
        params=params,
        omega=OMEGA,
        l=ELL,
        m=M_MODE,
        mu=MU,
        r_star_min=start,
        r_star_max=R_STAR_MAX,
        num_points=n_points,
        rtol=RTOL,
        atol=ATOL,
    )

    q, _ = compute_conformal_factor_profile(
        result,
        theta=THETA,
        hbar_over_m=1.0,
        include_angular_term=False,
    )

    elapsed = time.perf_counter() - begin

    rstar = np.asarray(
        result.r_star_grid,
        dtype=np.float64,
    )

    q = np.asarray(q, dtype=np.float64)

    r = np.asarray(
        result.r_grid,
        dtype=np.float64,
    )

    eps = np.asarray(
        result.eps_minus_grid,
        dtype=np.float64,
    )

    psi = np.asarray(
        result.psi,
        dtype=np.complex128,
    )

    dpsi = np.asarray(
        result.dpsi_drstar,
        dtype=np.complex128,
    )

    if not (
        len(rstar)
        == len(q)
        == len(r)
        == len(eps)
        == len(psi)
        == len(dpsi)
        == n_points
    ):
        raise RuntimeError(
            "Les profils produits par le solveur "
            "ne correspondent pas au nombre de points demandé."
        )

    if not np.all(np.isfinite(rstar)):
        raise RuntimeError(
            "La grille r* contient des valeurs non finies."
        )

    if not np.all(np.diff(rstar) > 0.0):
        raise RuntimeError(
            "La grille r* doit être strictement croissante."
        )

    if not (
        math.isclose(
            float(rstar[0]),
            float(start),
            rel_tol=0.0,
            abs_tol=GRID_ALIGNMENT_ATOL,
        )
        and math.isclose(
            float(rstar[-1]),
            float(R_STAR_MAX),
            rel_tol=0.0,
            abs_tol=GRID_ALIGNMENT_ATOL,
        )
    ):
        raise RuntimeError(
            "Les bornes de la grille produite "
            "ne correspondent pas aux bornes demandées."
        )

    # ------------------------------------------------------------
    # Courant et condition initiale.
    # ------------------------------------------------------------

    current = np.imag(
        np.conj(psi) * dpsi
    )

    if not np.all(np.isfinite(current)):
        raise RuntimeError(
            "Le courant intégré contient des valeurs non finies."
        )

    k_plus = float(
        OMEGA - M_MODE * params.omega_H_plus
    )

    j_initial = -k_plus

    if (
        not math.isfinite(j_initial)
        or abs(j_initial) <= np.finfo(np.float64).tiny
    ):
        raise RuntimeError(
            "Le courant initial analytique est trop petit "
            "pour calculer une dérive relative."
        )

    current_drift = float(
        np.max(np.abs(current - j_initial))
        / abs(j_initial)
    )

    print(f"Temps : {elapsed:.3f} s")
    print("Courant initial analytique :", j_initial)
    print(
        "Dérive relative maximale du courant :",
        current_drift,
    )
    print("Q fini :", int(np.count_nonzero(np.isfinite(q))))
    print()

    return {
        "start": float(start),
        "points": int(n_points),
        "elapsed_seconds": finite(elapsed),
        "r_star": rstar,
        "q": q,
        "r": r,
        "eps_minus": eps,
        "current_drift": finite(current_drift),
    }


# ---------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ---------------------------------------------------------------------

def main():
    params = KerrParameters(M=M, a=A)

    print("=== AUDIT DE LA FRONTIÈRE INITIALE ===")
    print("Module :", MODULE_VERSION)
    print(f"M={M} | a={A} | omega={OMEGA}")
    print(f"l={ELL} | m={M_MODE} | mu={MU}")
    print("Départs :", STARTS)
    print("Intervalle commun :", COMMON_MIN, "à", R_STAR_MAX)
    print("Pas de grille :", REFERENCE_STEP)
    print()

    if REFERENCE_START not in STARTS:
        raise RuntimeError(
            "Le départ de référence doit appartenir à STARTS."
        )

    cases = {}

    for start in STARTS:
        cases[start] = run_case(start, params)

    reference = cases[REFERENCE_START]

    # ------------------------------------------------------------
    # Extraction directe de la grille commune.
    # ------------------------------------------------------------

    reference_first, reference_stop = common_slice_indices(
        REFERENCE_START
    )

    common_grid = reference["r_star"][
        reference_first:reference_stop
    ]

    common_r = reference["r"][
        reference_first:reference_stop
    ]

    common_eps = reference["eps_minus"][
        reference_first:reference_stop
    ]

    if len(common_grid) < 100:
        raise RuntimeError(
            "Intervalle commun insuffisant."
        )

    if len(common_grid) != len(common_r) or len(common_grid) != len(common_eps):
        raise RuntimeError(
            "Les tableaux géométriques de référence "
            "ne sont pas alignés."
        )

    q_common = {}
    current_metrics = {}

    for start, case in cases.items():
        first_index, stop_index = common_slice_indices(start)

        case_grid = case["r_star"][
            first_index:stop_index
        ]

        case_r = case["r"][
            first_index:stop_index
        ]

        case_eps = case["eps_minus"][
            first_index:stop_index
        ]

        if len(case_grid) != len(common_grid):
            raise RuntimeError(
                f"Nombre de points communs différent pour le départ {start}."
            )

        if not np.allclose(
            case_grid,
            common_grid,
            rtol=0.0,
            atol=GRID_ALIGNMENT_ATOL,
        ):
            raise RuntimeError(
                f"Grilles r* non alignées pour le départ {start}."
            )

        if not np.allclose(
            case_r,
            common_r,
            rtol=0.0,
            atol=GRID_ALIGNMENT_ATOL,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"Profils r non identiques sur l'intervalle commun "
                f"pour le départ {start}."
            )

        if not np.allclose(
            case_eps,
            common_eps,
            rtol=0.0,
            atol=GRID_ALIGNMENT_ATOL,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"Profils eps_minus non identiques sur l'intervalle "
                f"commun pour le départ {start}."
            )

        q_common[start] = case["q"][
            first_index:stop_index
        ]

        current_metrics[start] = {
            "relative_max_drift": case["current_drift"]
        }

    q_reference = q_common[REFERENCE_START]

    # ------------------------------------------------------------
    # Géométrie commune.
    # ------------------------------------------------------------

    r_minus = float(params.r_minus)

    transition_results = {}
    profile_results = {}
    position_results = []

    # ------------------------------------------------------------
    # Transitions et comparaison des profils.
    # ------------------------------------------------------------

    for start in STARTS:
        q = q_common[start]

        transition_results[start] = locate_transitions(
            q,
            common_grid,
            common_eps,
            common_r,
            r_minus,
        )

        profile_results[start] = profile_metrics(
            q_reference,
            q,
        )

        print(
            f"=== DÉPART {start:g} : "
            f"{len(transition_results[start])} transitions ==="
        )

        print(
            "Écart profil relatif médian :",
            profile_results[start].get("relative_median"),
        )

        print(
            "Écart profil relatif p95 :",
            profile_results[start].get("relative_p95"),
        )

        print(
            "Écart profil RMS normalisé :",
            profile_results[start].get(
                "rms_difference_normalized"
            ),
        )

        for t in transition_results[start]:
            print(
                f"{t['number']:02d} | "
                f"{t['sign_before']} -> {t['sign_after']} | "
                f"log10(eps-)={t['log10_eps_minus']} | "
                f"r*={t['r_star']} | "
                f"plateau={t['plateau_r']} | "
                f"nonrep={t['touches_nonrepresentable']}"
            )

        print()

    # ------------------------------------------------------------
    # Déplacements par rapport au départ de référence.
    # ------------------------------------------------------------

    reference_transitions = transition_results[REFERENCE_START]

    for start in STARTS:
        if start == REFERENCE_START:
            continue

        other = transition_results[start]

        print(
            f"=== DÉPLACEMENTS : {start:g} vs "
            f"{REFERENCE_START:g} ==="
        )

        if len(other) != len(reference_transitions):
            print(
                "Nombre différent de transitions :",
                len(other),
                "contre",
                len(reference_transitions),
            )
            continue

        for base, candidate in zip(
            reference_transitions,
            other,
        ):
            if (
                base["log10_eps_minus"] is None
                or candidate["log10_eps_minus"] is None
            ):
                dlog = None
            else:
                dlog = (
                    candidate["log10_eps_minus"]
                    - base["log10_eps_minus"]
                )

            if (
                base["r_star"] is None
                or candidate["r_star"] is None
            ):
                drs = None
            else:
                drs = (
                    candidate["r_star"] - base["r_star"]
                )

            same_orientation = (
                base["sign_before"] == candidate["sign_before"]
                and base["sign_after"] == candidate["sign_after"]
            )

            row = {
                "start": float(start),
                "transition": base["number"],
                "delta_log10_eps_minus": finite(dlog),
                "delta_r_star": finite(drs),
                "reference_log10_eps_minus": base[
                    "log10_eps_minus"
                ],
                "candidate_log10_eps_minus": candidate[
                    "log10_eps_minus"
                ],
                "reference_r_star": base["r_star"],
                "candidate_r_star": candidate["r_star"],
                "same_sign_orientation": same_orientation,
            }

            position_results.append(row)

            dlog_text = (
                f"{dlog:+.9e}"
                if dlog is not None
                else "indisponible"
            )

            drs_text = (
                f"{drs:+.9e}"
                if drs is not None
                else "indisponible"
            )

            print(
                f"{base['number']:02d} | "
                f"delta log10(eps-)={dlog_text} | "
                f"delta r*={drs_text} | "
                f"même alternance={same_orientation}"
            )

        print()

    # ------------------------------------------------------------
    # EXPORT
    # ------------------------------------------------------------

    output_dir = (
        Path(__file__).resolve().parent
        / "results_cauchy_initial_boundary"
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
            "rtol": RTOL,
            "atol": ATOL,
            "theta": THETA,
            "common_interval": [
                COMMON_MIN,
                R_STAR_MAX,
            ],
            "reference_step": REFERENCE_STEP,
            "reference_start": REFERENCE_START,
            "common_grid_points": int(len(common_grid)),
            "grid_alignment_atol": GRID_ALIGNMENT_ATOL,
        },
        "cases": {
            str(start): {
                "points": case["points"],
                "elapsed_seconds": case["elapsed_seconds"],
                "current_relative_max_drift": case["current_drift"],
                "transitions": transition_results[start],
                "profile_comparison_to_reference": profile_results[start],
                "current_metrics": current_metrics[start],
            }
            for start, case in cases.items()
        },
        "position_comparisons": position_results,
        "interpretation_limit": (
            "Ce test évalue la sensibilité des résultats à la position "
            "finie où la condition asymptotique entrante est imposée. "
            "Il ne démontre pas à lui seul la validité physique du "
            "potentiel radial."
        ),
    }

    json_path = output_dir / "initial_boundary_report.json"
    csv_path = output_dir / "initial_boundary_transitions.csv"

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

    for start in STARTS:
        for item in transition_results[start]:
            rows.append({
                "start": start,
                **item,
            })

    fields = [
        "start",
        "number",
        "sign_before",
        "sign_after",
        "log10_eps_minus",
        "r_star",
        "plateau_r",
        "touches_nonrepresentable",
        "left_index",
        "right_index",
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

    print("=== BILAN FINAL ===")

    for start in STARTS:
        print(
            f"Départ {start:g} : "
            f"{len(transition_results[start])} transitions"
        )

    print()
    print("JSON :", json_path)
    print("CSV  :", csv_path)
    print("AUDIT DE LA FRONTIÈRE INITIALE TERMINÉ")


if __name__ == "__main__":
    main()
