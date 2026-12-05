
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lensing_demo.py
===============

KERR_NEUTRON_OBSERVATORY
Expérience : lentille gravitationnelle autour d'un objet de Kerr.

Rôle
----
Banc d'essai de la propagation des géodésiques nulles.

Interfaces utilisées :

    kno.spacetime.kerr_metric
    kno.propagation.null_geodesics

Le module distingue :

    - les paramètres géométriques ;
    - les états intégrés ;
    - les déflexions numériques ;
    - les références analytiques faible champ ;
    - les échecs de propagation ou de mesure.

Périmètre
---------
Le propagateur est spécialisé aux rayons équatoriaux.

Cette expérience ne constitue pas une simulation générale
de lentille gravitationnelle tridimensionnelle dans Kerr.

Convention
----------
Coordonnées : (t, r, theta, phi)
Signature   : (-, +, +, +)
Unités      : G = c = 1

Important
---------
Une trajectoire intégrée avec succès n'est pas nécessairement
suffisamment asymptotique pour permettre une mesure fiable
de la déflexion.

La mesure est confiée à compute_deflection().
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
# VALIDATION
# ============================================================

def _validate_parameters(params: KerrParameters) -> None:
    """Vérifie les paramètres de la géométrie de Kerr."""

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
            "Le paramètre de rotation doit satisfaire |a| <= M."
        )


def _validate_positive_finite(
    value: float,
    name: str,
) -> float:
    """Valide un paramètre numérique strictement positif."""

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
    """Valide les paramètres nécessaires à un rayon."""

    _validate_parameters(params)

    b = _validate_positive_finite(b, "b")
    r_start = _validate_positive_finite(r_start, "r_start")
    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

    r_plus = float(outer_horizon_radius(params))

    if r_start <= r_plus:
        raise ValueError(
            "Le rayon initial doit être situé à l'extérieur "
            "de l'horizon externe."
        )

    return b, r_start, lambda_max


def _validate_trajectory(
    lambdas,
    trajectory,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vérifie les dimensions et la finitude des résultats
    du propagateur.

    Convention attendue :

        trajectory[:, 0:4] = coordonnées
        trajectory[:, 4:8] = quadrivecteur d'onde
    """

    lam = np.asarray(lambdas, dtype=float)
    states = np.asarray(trajectory, dtype=float)

    if lam.ndim != 1:
        raise GeodesicError(
            "Le paramètre affine doit être un tableau 1D."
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
            "Les dimensions de lambdas et trajectory diffèrent."
        )

    if not np.all(np.isfinite(lam)):
        raise GeodesicError(
            "Le paramètre affine contient des valeurs non finies."
        )

    if not np.all(np.isfinite(states)):
        raise GeodesicError(
            "La trajectoire contient des valeurs non finies."
        )

    if np.any(np.diff(lam) < 0.0):
        raise GeodesicError(
            "Le paramètre affine n'est pas monotone."
        )

    return lam, states


# ============================================================
# AFFICHAGE
# ============================================================

def print_header(params: KerrParameters) -> None:
    """Affiche les paramètres de la géométrie étudiée."""

    _validate_parameters(params)

    r_plus = float(
        outer_horizon_radius(params)
    )

    print("=" * 72)
    print("  KERR NEUTRON OBSERVATORY — Lentille gravitationnelle")
    print("=" * 72)

    print(f"  Masse M          = {params.M}")
    print(f"  Spin a           = {params.a}")
    print(
        f"  χ = a/M          = "
        f"{params.dimensionless_spin:.6f}"
    )
    print(f"  Horizon r+       = {r_plus:.8f}")

    print("=" * 72)
    print()


def _is_schwarzschild(
    params: KerrParameters,
) -> bool:
    """Indique si le paramètre de rotation est nul."""

    return float(params.a) == 0.0


def _format_number(
    value: float,
    precision: int = 8,
) -> str:
    """Formate une valeur numérique finie."""

    value = float(value)

    if not np.isfinite(value):
        return "—"

    return f"{value:.{precision}f}"


# ============================================================
# TABLEAU DE DEFLEXION
# ============================================================

def run_deflection_table(
    params: KerrParameters,
    impact_parameters: Sequence[float] | None = None,
    *,
    r_start: float = 180.0,
    lambda_max: float = 1000.0,
) -> None:
    """
    Affiche les déflexions numériques pour une série
    de paramètres d'impact.

    La référence faible champ est affichée uniquement
    pour Schwarzschild.

    Chaque mesure est traitée indépendamment.
    """

    _validate_parameters(params)

    r_start = _validate_positive_finite(
        r_start,
        "r_start",
    )

    lambda_max = _validate_positive_finite(
        lambda_max,
        "lambda_max",
    )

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

    for impact_parameter in impact_parameters:

        try:
            b = _validate_positive_finite(
                impact_parameter,
                "paramètre d'impact",
            )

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
                    "La déflexion calculée n'est pas finie."
                )

            if _is_schwarzschild(params):

                reference = float(
                    weak_field_deflection(
                        params.M,
                        b,
                    )
                )

                if not np.isfinite(reference):
                    raise GeodesicError(
                        "La référence faible champ n'est pas finie."
                    )

                reference_text = (
                    f"{reference:14.8f}"
                )

            else:
                reference_text = f"{'—':>14}"

            print(
                f"{b:8.2f}  "
                f"{delta:14.8f}  "
                f"{np.degrees(delta):12.6f}  "
                f"{reference_text}  "
                f"{'OK':>12}"
            )

        except (
            GeodesicError,
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
        ) as exc:

            try:
                b_value = float(impact_parameter)

                if np.isfinite(b_value):
                    b_text = f"{b_value:8.2f}"
                else:
                    b_text = f"{'INVALIDE':>8}"

            except (
                ValueError,
                TypeError,
                OverflowError,
            ):
                b_text = f"{'INVALIDE':>8}"

            print(
                f"{b_text}  "
                f"{'—':>14}  "
                f"{'—':>12}  "
                f"{'—':>14}  "
                f"{'ÉCHEC':>12}"
            )

            print(
                f"           raison : {exc}"
            )

    print()


# ============================================================
# RAYON UNIQUE
# ============================================================

def run_single_ray_info(
    params: KerrParameters,
    *,
    b: float = 10.0,
    r_start: float = 150.0,
    lambda_max: float = 600.0,
) -> None:
    """
    Affiche les informations détaillées d'un rayon.

    L'intégration de diagnostic et la mesure de déflexion
    sont deux opérations distinctes.

    compute_deflection() effectue sa propre intégration.
    """

    try:
        b, r_start, lambda_max = _validate_ray_parameters(
            params,
            b,
            r_start,
            lambda_max,
        )

    except (ValueError, TypeError) as exc:
        print(
            f"Paramètres du rayon invalides : {exc}"
        )
        print()
        return

    print(
        f"--- Rayon unique : b = {b:g}, "
        f"r_start = {r_start:g} ---"
    )

    # --------------------------------------------------------
    # Construction du rayon
    # --------------------------------------------------------

    try:
        ray = make_ray_from_impact_parameter(
            params,
            b,
            r_start=r_start,
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:

        print(
            f"  Construction impossible : {exc}"
        )
        print()
        return

    print(
        f"  Position initiale : "
        f"r = {ray.position[1]:.6f}, "
        f"theta = {ray.position[2]:.6f}"
    )

    print(
        f"  k^r initial       : "
        f"{ray.wave_vector[1]:.8e}"
    )

    print(
        f"  k^t initial       : "
        f"{ray.wave_vector[0]:.8e}"
    )

    print(
        f"  k^phi initial     : "
        f"{ray.wave_vector[3]:.8e}"
    )

    # --------------------------------------------------------
    # Intégration de diagnostic
    # --------------------------------------------------------

    try:
        lambdas, trajectory = integrate_null_geodesic(
            params,
            ray,
            lambda_max=lambda_max,
            max_step=0.4,
            rtol=1e-8,
            atol=1e-8,
        )

        lambdas, trajectory = _validate_trajectory(
            lambdas,
            trajectory,
        )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"  Échec d'intégration : {exc}"
        )
        print()
        return

    final_state = trajectory[-1]

    print()
    print("  Résultat de l'intégration de diagnostic")
    print("  ---------------------------------------")

    print(
        f"  Points intégrés   : {len(lambdas)}"
    )

    print(
        f"  λ final           : "
        f"{lambdas[-1]:.8f}"
    )

    print(
        f"  r final           : "
        f"{final_state[1]:.8f}"
    )

    print(
        f"  theta final       : "
        f"{final_state[2]:.8f}"
    )

    print(
        f"  phi final         : "
        f"{final_state[3]:.8f}"
    )

    print(
        f"  k^r final         : "
        f"{final_state[5]:.8e}"
    )

    if final_state[5] > 0.0:
        print("  Direction finale  : sortante")

    elif final_state[5] < 0.0:
        print("  Direction finale  : entrante")

    else:
        print("  Direction finale  : radiale nulle")

    # --------------------------------------------------------
    # Mesure indépendante de déflexion
    # --------------------------------------------------------

    print()
    print("  Mesure indépendante de déflexion")
    print("  --------------------------------")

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
                "La déflexion n'est pas finie."
            )

        print(
            f"  Déflexion numérique : "
            f"{delta:.10f} rad"
        )

        print(
            f"  Déflexion numérique : "
            f"{np.degrees(delta):.8f} degrés"
        )

        if _is_schwarzschild(params):

            reference = float(
                weak_field_deflection(
                    params.M,
                    b,
                )
            )

            if not np.isfinite(reference):
                raise GeodesicError(
                    "Référence faible champ non finie."
                )

            print(
                f"  Référence faible     : "
                f"{reference:.10f} rad"
            )

            print(
                f"  Écart numérique      : "
                f"{delta - reference:+.8e} rad"
            )

        else:
            print(
                "  Référence faible     : "
                "non calculée pour Kerr rotatif"
            )

    except (
        GeodesicError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
    ) as exc:

        print(
            f"  Mesure indisponible : {exc}"
        )

    print()


# ============================================================
# EXPERIENCES
# ============================================================

def run_schwarzschild_experiment() -> None:
    """Expérience de référence Schwarzschild : a = 0."""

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
    Expérience Kerr avec rotation a = 0.8 M.

    La référence faible champ Schwarzschild n'est pas utilisée
    comme référence analytique du cas rotatif.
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


# ============================================================
# POINT D'ENTREE
# ============================================================

def main() -> None:
    """Point d'entrée du banc d'essai."""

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
