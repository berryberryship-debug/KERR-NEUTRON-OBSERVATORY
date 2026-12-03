#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Expérience : lentille gravitationnelle autour d'un objet de Kerr.

Rôle
----
Banc d'essai et de validation de la propagation des géodésiques
nulles avant connexion aux sondes A/B/C.

Ce module ne contient aucune nouvelle loi physique :
il orchestre les interfaces existantes de

    kno.spacetime.kerr
    kno.propagation.null_geodesics

et sépare explicitement :

    - résultat numérique ;
    - référence analytique faible champ ;
    - échec de propagation.

Limitation actuelle
-------------------
Le propagateur utilisé est spécialisé aux rayons équatoriaux.
Cette expérience ne constitue donc pas encore une simulation
générale de lentille gravitationnelle tridimensionnelle dans Kerr.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from kno.propagation.null_geodesics import (
    GeodesicError,
    compute_deflection,
    integrate_null_geodesic,
    make_ray_from_impact_parameter,
    weak_field_deflection,
)
from kno.spacetime.kerr import (
    KerrParameters,
    outer_horizon_radius,
)


def print_header(params: KerrParameters) -> None:
    """
    Affiche les paramètres de la géométrie étudiée.
    """
    r_plus = outer_horizon_radius(params)

    print("=" * 72)
    print("  KERR NEUTRON OBSERVATORY — Lentille gravitationnelle")
    print("=" * 72)
    print(f"  Masse M          = {params.M}")
    print(f"  Spin a           = {params.a}")
    print(f"  χ = a/M          = {params.dimensionless_spin:.6f}")
    print(f"  Horizon r+       = {r_plus:.8f}")
    print("=" * 72)
    print()


def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float] | None = None,
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> None:
    """
    Affiche les déflexions numériques pour une série de b.

    Pour Schwarzschild (a=0), la référence faible champ est
    affichée séparément.

    Un rayon qui ne ressort pas ou qui ne retrouve pas une
    région suffisamment asymptotique est signalé comme échec
    de propagation, et non comme une valeur numérique nulle.
    """
    if impact_parameters is None:
        impact_parameters = (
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
        f"{'δ num. (rad)':>14}  "
        f"{'δ num. (°)':>12}  "
        f"{'réf. faible':>14}  "
        f"{'statut':>12}"
    )
    print("-" * 72)

    for b in impact_parameters:
        b = float(b)

        try:
            delta = compute_deflection(
                params,
                b,
                r_start=r_start,
                lambda_max=lambda_max,
            )

            if params.a == 0.0:
                reference = weak_field_deflection(
                    params.M,
                    b,
                )
                reference_text = f"{reference:14.8f}"
            else:
                reference_text = f"{'—':>14}"

            print(
                f"{b:8.2f}  "
                f"{delta:14.8f}  "
                f"{np.degrees(delta):12.6f}  "
                f"{reference_text}  "
                f"{'OK':>12}"
            )

        except GeodesicError as exc:
            print(
                f"{b:8.2f}  "
                f"{'—':>14}  "
                f"{'—':>12}  "
                f"{'—':>14}  "
                f"{'ÉCHEC':>12}"
            )
            print(
                f"           raison : {exc}"
            )

    print()


def run_single_ray_info(
    params: KerrParameters,
    *,
    b: float = 10.0,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> None:
    """
    Affiche les informations détaillées d'un rayon.
    """
    print(
        f"--- Rayon unique : b = {b:g}, "
        f"r_start = {r_start:g} ---"
    )

    try:
        ray = make_ray_from_impact_parameter(
            params,
            b,
            r_start=r_start,
        )

        print(
            f"  Position initiale : "
            f"r = {ray.position[1]:.6f}, "
            f"theta = {ray.position[2]:.6f}"
        )

        print(
            f"  k^r (entrant)     : "
            f"{ray.wave_vector[1]:.8e}"
        )

        print(
            f"  k^t               : "
            f"{ray.wave_vector[0]:.8e}"
        )

        print(
            f"  k^phi             : "
            f"{ray.wave_vector[3]:.8e}"
        )

        lambdas, trajectory = integrate_null_geodesic(
            params,
            ray,
            lambda_max=lambda_max,
            max_step=0.4,
            rtol=1e-8,
            atol=1e-8,
        )

        delta_phi = (
            trajectory[-1, 3]
            - trajectory[0, 3]
        )

        delta = delta_phi - np.pi

        print(
            f"  Points intégrés   : "
            f"{len(lambdas)}"
        )

        print(
            f"  λ final            : "
            f"{lambdas[-1]:.8f}"
        )

        print(
            f"  r final             : "
            f"{trajectory[-1, 1]:.8f}"
        )

        print(
            f"  k^r final           : "
            f"{trajectory[-1, 5]:.8e}"
        )

        print(
            f"  Δphi                : "
            f"{delta_phi:.8f} rad"
        )

        print(
            f"  Déflexion δ         : "
            f"{delta:.8f} rad"
        )

        if params.a == 0.0:
            reference = weak_field_deflection(
                params.M,
                b,
            )

            print(
                f"  Référence faible    : "
                f"{reference:.8f} rad"
            )

            print(
                f"  Écart numérique     : "
                f"{delta - reference:+.8e} rad"
            )

    except GeodesicError as exc:
        print(
            f"  Échec de propagation : {exc}"
        )

    print()


def run_schwarzschild_experiment() -> None:
    """
    Expérience de référence a=0.
    """
    params = KerrParameters(
        M=1.0,
        a=0.0,
    )

    print_header(params)

    run_deflection_table(
        params,
        r_start=180.0,
        lambda_max=1000.0,
    )

    run_single_ray_info(
        params,
        b=12.0,
        r_start=150.0,
        lambda_max=600.0,
    )


def run_kerr_experiment() -> None:
    """
    Expérience avec rotation a=0.8M.

    La comparaison avec la formule faible champ de Schwarzschild
    n'est volontairement pas affichée ici : cette formule n'est
    pas une référence analytique directe pour le cas Kerr rotatif.
    """
    params = KerrParameters(
        M=1.0,
        a=0.8,
    )

    print_header(params)

    run_deflection_table(
        params,
        impact_parameters=(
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

    run_single_ray_info(
        params,
        b=10.0,
        r_start=150.0,
        lambda_max=600.0,
    )


def main() -> None:
    """
    Point d'entrée du banc d'essai.
    """
    print()
    print("KERR NEUTRON OBSERVATORY")
    print("Banc d'essai — géodésiques nulles")
    print()

    print("=== 1. Référence Schwarzschild ===")
    print()
    run_schwarzschild_experiment()

    print("=== 2. Kerr en rotation ===")
    print()
    run_kerr_experiment()

    print("=" * 72)
    print("Démonstration terminée.")
    print("=" * 72)


if __name__ == "__main__":
    main()
