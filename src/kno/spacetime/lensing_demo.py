#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Expérience : lentille gravitationnelle autour d'un objet de Kerr

Rôle
----
Démonstration et validation de la propagation des rayons nuls.
Ne fait pas partie du noyau physique ; sert de banc d'essai
avant de connecter les sondes A/B/C.
"""

from __future__ import annotations

import sys
from typing import List, Tuple

import numpy as np

from kno.spacetime.kerr import KerrParameters, outer_horizon_radius
from kno.propagation.null_geodesics import (
    compute_deflection,
    weak_field_deflection,
    make_ray_from_impact_parameter,
    integrate_null_geodesic,
    GeodesicError,
)


def print_header(params: KerrParameters) -> None:
    r_plus = outer_horizon_radius(params)
    print("=" * 64)
    print("  KERR NEUTRON OBSERVATORY — Lentille gravitationnelle")
    print("=" * 64)
    print(f"  Masse M          = {params.M}")
    print(f"  Spin a           = {params.a}")
    print(f"  χ = a/M          = {params.dimensionless_spin:.4f}")
    print(f"  Horizon r₊       = {r_plus:.6f}")
    print("=" * 64)
    print()


def run_deflection_table(
    params: KerrParameters,
    impact_parameters: List[float] | None = None,
    r_start: float = 180.0,
) -> None:
    """Affiche un tableau de déflexions pour une série de paramètres d'impact."""
    if impact_parameters is None:
        impact_parameters = [4.5, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0]

    print(f"{'b':>8}  {'δ (rad)':>10}  {'δ (°)':>9}  {'4M/b + O2':>11}  {'statut':>10}")
    print("-" * 58)

    for b in impact_parameters:
        delta = compute_deflection(
            params,
            b,
            r_start=r_start,
            lambda_max=800.0,
            use_higher_order_correction=True,
        )

        if np.isfinite(delta):
            analytic = weak_field_deflection(params.M, b) if params.a == 0.0 else float("nan")
            status = "OK"
            print(
                f"{b:8.1f}  {delta:10.5f}  {np.degrees(delta):9.3f}  "
                f"{analytic:11.5f}  {status:>10}"
            )
        else:
            print(f"{b:8.1f}  {'—':>10}  {'—':>9}  {'—':>11}  {'capturé':>10}")

    print()


def run_single_ray_info(
    params: KerrParameters,
    b: float = 10.0,
    r_start: float = 150.0,
) -> None:
    """Informations détaillées sur un rayon unique."""
    print(f"--- Rayon unique  b = {b}  r_start = {r_start} ---")
    try:
        ray = make_ray_from_impact_parameter(params, b, r_start=r_start)
        print(f"  Position initiale : r = {ray.position[1]:.3f}, θ = {ray.position[2]:.4f}")
        print(f"  k^r (entrant)     : {ray.wave_vector[1]:.6e}")
        print(f"  k^t               : {ray.wave_vector[0]:.6e}")
        print(f"  k^φ               : {ray.wave_vector[3]:.6e}")

        lambdas, traj = integrate_null_geodesic(
            params, ray, lambda_max=600.0, max_step=0.4
        )
        print(f"  Points intégrés   : {len(lambdas)}")
        print(f"  r final           : {traj[-1, 1]:.3f}")
        print(f"  Δφ                : {traj[-1, 3] - traj[0, 3]:.5f} rad")
        print(f"  Déflexion δ       : {(traj[-1, 3] - traj[0, 3] - np.pi):.5f} rad")
    except GeodesicError as exc:
        print(f"  Erreur : {exc}")
    print()


def main() -> None:
    # --- Schwarzschild ---
    params_sch = KerrParameters(M=1.0, a=0.0)
    print_header(params_sch)
    run_deflection_table(params_sch)
    run_single_ray_info(params_sch, b=12.0)

    # --- Kerr en rotation ---
    params_kerr = KerrParameters(M=1.0, a=0.8)
    print_header(params_kerr)
    run_deflection_table(
        params_kerr,
        impact_parameters=[5.0, 6.0, 8.0, 10.0, 15.0, 25.0],
        r_start=160.0,
    )

    print("Démonstration terminée.")


if __name__ == "__main__":
    main()
