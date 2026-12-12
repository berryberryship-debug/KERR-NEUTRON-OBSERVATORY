#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Audit des termes numériques de l'opérateur construisant Q."""

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import integrate_modes as im
from integrate_modes import (
    integrate_carter_radial,
    compute_conformal_factor_profile,
)
from kerr_radial import KerrParameters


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


def safe(value):
    """Convertit les valeurs numériques pour JSON."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def cancellation_ratio(terms):
    """Mesure la compensation entre plusieurs termes."""
    terms = [float(x) for x in terms]

    denominator = sum(abs(x) for x in terms)
    numerator = abs(sum(terms))

    if denominator == 0.0:
        return None

    return safe(numerator / denominator)


def main():
    params = KerrParameters(M=M, a=A)

    print("=== AUDIT DE L'OPERATEUR RADIAL ===")
    print(f"M={M} | a={A} | omega={OMEGA}")
    print(f"l={ELL} | m={M_MODE} | mu={MU}")
    print(f"Points : {N_POINTS}")
    print(f"rtol={RTOL} | atol={ATOL}")
    print()

    res = integrate_carter_radial(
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

    q_reference, omega_sq = compute_conformal_factor_profile(
        res,
        theta=THETA,
        hbar_over_m=1.0,
        include_angular_term=False,
    )

    r = np.asarray(res.r_grid, dtype=np.float64)
    rstar = np.asarray(res.r_star_grid, dtype=np.float64)
    eps_m = np.asarray(res.eps_minus_grid, dtype=np.float64)
    eps_p = np.asarray(res.eps_plus_grid, dtype=np.float64)
    psi = np.asarray(res.psi, dtype=np.complex128)
    dpsi = np.asarray(res.dpsi_drstar, dtype=np.complex128)
    W = np.asarray(res.W_potential, dtype=np.float64)
    q_reference = np.asarray(q_reference, dtype=np.float64)

    a = float(params.a)
    mass = float(params.M)
    r_minus = float(params.r_minus)
    r_plus = float(params.r_plus)

    # ------------------------------------------------------------
    # Reproduction indépendante, étape par étape, de l'opérateur.
    # ------------------------------------------------------------

    delta = -eps_m * eps_p
    D = r**2 + a**2
    sigma = r**2 + a**2 * np.cos(THETA)**2

    amplitude = np.abs(psi)
    amplitude_valid = (
        np.isfinite(amplitude)
        & (amplitude > im.DEFAULT_AMPLITUDE_FLOOR)
    )

    Aamp = np.full(len(r), np.nan, dtype=np.float64)
    Aamp[amplitude_valid] = amplitude[amplitude_valid]

    d2psi = -W * psi

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        dA_numerator_1 = np.abs(dpsi)**2
        dA_numerator_2 = np.real(np.conj(psi) * d2psi)

        dA_drstar = (
            np.real(np.conj(psi) * dpsi) / Aamp
        )

        dA_numerator_3 = -(dA_drstar**2)

        d2A_numerator = (
            dA_numerator_1
            + dA_numerator_2
            + dA_numerator_3
        )

        d2A_drstar2 = d2A_numerator / Aamp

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

        Ramp = Aamp * f

        dR_term_1 = d2A_drstar2 * f
        dR_term_2 = 2.0 * dA_drstar * df_drstar
        dR_term_3 = Aamp * d2f_drstar2

        dR_drstar = (
            dA_drstar * f
            + Aamp * df_drstar
        )

        d2R_drstar2 = (
            dR_term_1
            + dR_term_2
            + dR_term_3
        )

        operator_term_1 = (
            D**2 / delta
        ) * d2R_drstar2

        operator_term_2 = (
            2.0 * r * dR_drstar
        )

        operator_numerator = (
            operator_term_1 + operator_term_2
        )

        box_R_over_R = (
            operator_numerator / (sigma * Ramp)
        )

        q_reconstructed = -box_R_over_R

    q_reconstructed[~np.isfinite(q_reconstructed)] = np.nan

    # ------------------------------------------------------------
    # Vérification de la reproduction du résultat public.
    # ------------------------------------------------------------

    common_finite = (
        np.isfinite(q_reference)
        & np.isfinite(q_reconstructed)
    )

    if np.any(common_finite):
        q_abs_difference = np.abs(
            q_reference[common_finite]
            - q_reconstructed[common_finite]
        )

        q_relative_difference = (
            q_abs_difference
            / np.maximum(
                np.abs(q_reference[common_finite]),
                1e-300,
            )
        )

        max_q_abs_difference = float(
            np.max(q_abs_difference)
        )

        max_q_relative_difference = float(
            np.max(q_relative_difference)
        )
    else:
        raise RuntimeError(
            "Aucune valeur commune finie pour comparer les profils Q."
        )

    # ------------------------------------------------------------
    # Repérage des changements de signe.
    # ------------------------------------------------------------

    transition_indices = np.flatnonzero(
        np.isfinite(q_reference[:-1])
        & np.isfinite(q_reference[1:])
        & (
            np.signbit(q_reference[:-1])
            != np.signbit(q_reference[1:])
        )
    )

    nonrep = (r == r_minus) & (eps_m > 0.0)

    print("=== CONTROLES GLOBAUX ===")
    print("Transitions :", len(transition_indices))
    print("Points non représentables :", int(np.count_nonzero(nonrep)))
    print("Première position non représentable :", (
        int(np.flatnonzero(nonrep)[0])
        if np.any(nonrep)
        else None
    ))
    print("Q fini :", int(np.count_nonzero(np.isfinite(q_reference))))
    print("Reproduction Q, écart absolu maximal :", max_q_abs_difference)
    print("Reproduction Q, erreur relative maximale :", max_q_relative_difference)
    print()

    if len(transition_indices) != 8:
        print(
            "ATTENTION : le nombre de transitions diffère "
            "des huit transitions de référence."
        )

    # ------------------------------------------------------------
    # Décomposition de chaque intervalle de transition.
    # ------------------------------------------------------------

    endpoint_records = []
    transition_records = []
    csv_rows = []

    def sample_record(index, transition_number, side):
        rv = float(r[index])
        em = float(eps_m[index])
        ep = float(eps_p[index])

        delta_offset = float(delta[index])
        delta_from_r = float(params.delta(rv))

        ulp_r = float(np.spacing(rv))

        eps_over_ulp = (
            em / ulp_r
            if ulp_r > 0.0
            else float("inf")
        )

        dA_terms = [
            dA_numerator_1[index],
            dA_numerator_2[index],
            dA_numerator_3[index],
        ]

        dR_terms = [
            dR_term_1[index],
            dR_term_2[index],
            dR_term_3[index],
        ]

        op_terms = [
            operator_term_1[index],
            operator_term_2[index],
        ]

        record = {
            "transition": int(transition_number),
            "side": side,
            "index": int(index),
            "r_star": safe(rstar[index]),
            "z": safe(res.z_grid[index]),
            "r": safe(rv),
            "r_minus": safe(r_minus),
            "r_equals_r_minus": bool(rv == r_minus),
            "eps_minus": safe(em),
            "log10_eps_minus": safe(math.log10(em) if em > 0 else float("nan")),
            "eps_minus_over_ulp_r": safe(eps_over_ulp),
            "ulp_r": safe(ulp_r),
            "nonrepresentable_interior": bool(nonrep[index]),
            "delta_from_offsets": safe(delta_offset),
            "delta_from_r": safe(delta_from_r),
            "delta_from_r_is_zero": bool(delta_from_r == 0.0),
            "D_r2_plus_a2": safe(D[index]),
            "sigma": safe(sigma[index]),
            "W": safe(W[index]),
            "amplitude": safe(amplitude[index]),
            "dA_drstar": safe(dA_drstar[index]),
            "d2A_drstar2": safe(d2A_drstar2[index]),
            "d2A_numerator_term_1": safe(dA_terms[0]),
            "d2A_numerator_term_2": safe(dA_terms[1]),
            "d2A_numerator_term_3": safe(dA_terms[2]),
            "d2A_cancellation_ratio": cancellation_ratio(dA_terms),
            "dr_drstar": safe(dr_drstar[index]),
            "d2r_drstar2": safe(d2r_drstar2[index]),
            "R_amplitude": safe(Ramp[index]),
            "dR_drstar": safe(dR_drstar[index]),
            "d2R_drstar2": safe(d2R_drstar2[index]),
            "d2R_term_1": safe(dR_terms[0]),
            "d2R_term_2": safe(dR_terms[1]),
            "d2R_term_3": safe(dR_terms[2]),
            "d2R_cancellation_ratio": cancellation_ratio(dR_terms),
            "operator_term_1": safe(op_terms[0]),
            "operator_term_2": safe(op_terms[1]),
            "operator_numerator": safe(operator_numerator[index]),
            "operator_cancellation_ratio": cancellation_ratio(op_terms),
            "box_R_over_R": safe(box_R_over_R[index]),
            "Q": safe(q_reference[index]),
            "Q_reconstructed": safe(q_reconstructed[index]),
        }

        endpoint_records.append(record)
        return record

    for number, left_index in enumerate(
        transition_indices,
        start=1,
    ):
        i = int(left_index)
        j = i + 1

        q0 = float(q_reference[i])
        q1 = float(q_reference[j])

        fraction = -q0 / (q1 - q0)

        log_eps_0 = math.log10(float(eps_m[i]))
        log_eps_1 = math.log10(float(eps_m[j]))

        root_log_eps = (
            log_eps_0
            + fraction * (log_eps_1 - log_eps_0)
        )

        root_rstar = (
            float(rstar[i])
            + fraction * float(rstar[j] - rstar[i])
        )

        plateau_bracket = bool(r[i] == r[j])
        touches_nonrep = bool(nonrep[i] or nonrep[j])

        if touches_nonrep:
            classification = "zone_non_representable"
        elif plateau_bracket:
            classification = "plateau_r_avant_zone_non_representable"
        else:
            classification = "sans_plateau_et_representable"

        left_record = sample_record(i, number, "gauche")
        right_record = sample_record(j, number, "droite")

        transition = {
            "number": int(number),
            "sign_before": "+" if q0 > 0 else "-",
            "sign_after": "+" if q1 > 0 else "-",
            "left_index": i,
            "right_index": j,
            "interpolation_fraction": safe(fraction),
            "estimated_log10_eps_minus": safe(root_log_eps),
            "estimated_r_star": safe(root_rstar),
            "plateau_bracket": plateau_bracket,
            "touches_nonrepresentable_zone": touches_nonrep,
            "classification": classification,
            "left": left_record,
            "right": right_record,
        }

        transition_records.append(transition)

        print(
            f"=== TRANSITION {number:02d} "
            f"{transition['sign_before']} -> {transition['sign_after']} ==="
        )
        print(
            "log10(eps-) estimé :",
            f"{root_log_eps:.12f}",
        )
        print(
            "r* estimé :",
            f"{root_rstar:.12f}",
        )
        print("Intervalle sur plateau de r :", plateau_bracket)
        print("Touche la zone non représentable :", touches_nonrep)
        print("Classement :", classification)

        for label, rec in (
            ("GAUCHE", left_record),
            ("DROITE", right_record),
        ):
            print(f"  -- {label} --")
            print(
                "  r / r_minus :",
                rec["r"],
                "/",
                rec["r_minus"],
            )
            print(
                "  eps_minus / ulp(r) :",
                rec["eps_minus_over_ulp_r"],
            )
            print(
                "  Delta offsets :",
                rec["delta_from_offsets"],
            )
            print(
                "  Delta reconstruit depuis r :",
                rec["delta_from_r"],
            )
            print(
                "  W :",
                rec["W"],
            )
            print(
                "  d2A cancellation ratio :",
                rec["d2A_cancellation_ratio"],
            )
            print(
                "  d2R cancellation ratio :",
                rec["d2R_cancellation_ratio"],
            )
            print(
                "  Opérateur cancellation ratio :",
                rec["operator_cancellation_ratio"],
            )
            print(
                "  Terme opérateur 1 :",
                rec["operator_term_1"],
            )
            print(
                "  Terme opérateur 2 :",
                rec["operator_term_2"],
            )
            print(
                "  Q :",
                rec["Q"],
            )

        print()

        for rec in (left_record, right_record):
            csv_rows.append(rec)

    # ------------------------------------------------------------
    # Comptages non ambigus.
    # ------------------------------------------------------------

    count_without_plateau = sum(
        not item["plateau_bracket"]
        for item in transition_records
    )

    count_on_plateau = sum(
        item["plateau_bracket"]
        for item in transition_records
    )

    count_touching_nonrep = sum(
        item["touches_nonrepresentable_zone"]
        for item in transition_records
    )

    count_representable_without_nonrep = sum(
        not item["touches_nonrepresentable_zone"]
        for item in transition_records
    )

    print("=== BILAN DES TRANSITIONS ===")
    print("Sans plateau :", count_without_plateau)
    print("Sur plateau de r :", count_on_plateau)
    print("Touchant la zone non représentable :", count_touching_nonrep)
    print(
        "Sans contact avec la zone non représentable :",
        count_representable_without_nonrep,
    )
    print()

    output_dir = (
        Path(__file__).resolve().parent
        / "results_cauchy_operator_terms"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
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
            "include_angular_term": False,
        },
        "r_minus": safe(r_minus),
        "r_plus": safe(r_plus),
        "machine_spacing_at_r_minus": safe(np.spacing(r_minus)),
        "transition_count": int(len(transition_records)),
        "q_reconstruction_max_abs_difference": safe(
            max_q_abs_difference
        ),
        "q_reconstruction_max_relative_difference": safe(
            max_q_relative_difference
        ),
        "transition_counts": {
            "without_r_plateau": int(count_without_plateau),
            "on_r_plateau": int(count_on_plateau),
            "touching_nonrepresentable_zone": int(count_touching_nonrep),
            "not_touching_nonrepresentable_zone": int(
                count_representable_without_nonrep
            ),
        },
        "transitions": transition_records,
        "interpretation_limit": (
            "Cet audit examine le conditionnement numérique des termes "
            "de l'opérateur utilisé pour construire Q. Il ne démontre "
            "pas à lui seul la validité physique de cette construction."
        ),
    }

    json_path = output_dir / "operator_terms_report.json"
    csv_path = output_dir / "operator_terms_endpoints.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    fields = list(csv_rows[0].keys()) if csv_rows else []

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

    print("JSON :", json_path)
    print("CSV  :", csv_path)
    print("AUDIT DE L'OPERATEUR TERMINE")


if __name__ == "__main__":
    main()
