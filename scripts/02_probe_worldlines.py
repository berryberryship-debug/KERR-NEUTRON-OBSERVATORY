
cd ~/projets/KERR-NEUTRON-OBSERVATORY || exit 1
mkdir -p scripts

cat > scripts/02_probe_worldlines.py <<'PY'
#!/usr/bin/env python3
"""
KERR-NEUTRON-OBSERVATORY
Script 02 — Préparation et validation des conditions initiales
des lignes d'univers des sondes A, B et de l'observateur C.

Ce script :
- charge la configuration du Script 01 ;
- construit le fond géométrique Kerr ;
- convertit r/M en distance géométrique r ;
- vérifie que chaque position est à l'extérieur de l'horizon ;
- vérifie la normalisation temporelle g(mu,nu) u^mu u^nu = -1 ;
- vérifie que les quadrivitesses sont orientées vers le futur ;
- exporte un manifeste JSON des conditions initiales.

Il n'intègre pas les géodésiques.
Il ne modélise pas encore la perturbation de l'étoile à neutrons.
Il ne calcule aucune décohérence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPT_01 = ROOT / "scripts" / "01_experiment_configuration.py"

sys.path.insert(0, str(SRC))

from kno.spacetime.kerr_metric import KerrParameters, metric


class WorldlinePreparationError(RuntimeError):
    """Erreur de configuration ou de cohérence des conditions initiales."""


def load_script_01():
    """Charge le Script 01 même si son nom commence par un chiffre."""
    if not SCRIPT_01.is_file():
        raise WorldlinePreparationError(
            f"Script 01 introuvable : {SCRIPT_01}"
        )

    spec = importlib.util.spec_from_file_location(
        "kno_experiment_configuration",
        SCRIPT_01,
    )

    if spec is None or spec.loader is None:
        raise WorldlinePreparationError(
            "Impossible de charger le module de configuration."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_black_hole_config(config: Any, config_module: Any):
    """
    Repère l'objet BlackHoleConfig dans ExperimentConfig.
    Évite de supposer le nom de son attribut parent.
    """
    black_hole_type = config_module.BlackHoleConfig

    for field in fields(config):
        value = getattr(config, field.name)
        if isinstance(value, black_hole_type):
            return value

    raise WorldlinePreparationError(
        "Aucun objet BlackHoleConfig trouvé dans ExperimentConfig."
    )


def finite_vector(values, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)

    if vector.shape != (4,):
        raise WorldlinePreparationError(
            f"{name} doit contenir exactement quatre composantes."
        )

    if not np.all(np.isfinite(vector)):
        raise WorldlinePreparationError(
            f"{name} contient une valeur non finie."
        )

    return vector


def prepare_worldline(
    name: str,
    initial_state: Any,
    params: KerrParameters,
    mass_geometric_m: float,
    horizon_radius_m: float,
    normalization_tolerance: float,
) -> dict[str, Any]:

    position_dimensionless = finite_vector(
        initial_state.position,
        f"{name}.position",
    )

    four_velocity = finite_vector(
        initial_state.four_velocity,
        f"{name}.four_velocity",
    )

    coordinate_time, radius_over_mass, theta, phi = (
        position_dimensionless
    )

    if radius_over_mass <= 0.0:
        raise WorldlinePreparationError(
            f"{name}: r/M doit être strictement positif."
        )

    if not (0.0 < theta < math.pi):
        raise WorldlinePreparationError(
            f"{name}: theta doit appartenir à ]0, pi[."
        )

    if four_velocity[0] <= 0.0:
        raise WorldlinePreparationError(
            f"{name}: u^t doit être positif pour une orientation "
            "vers le futur dans la région extérieure considérée."
        )

    # Le Script 01 exprime r sous la forme r/M.
    radius_m = radius_over_mass * mass_geometric_m

    if radius_m <= horizon_radius_m:
        raise WorldlinePreparationError(
            f"{name}: position initiale non extérieure à l'horizon. "
            f"r={radius_m:.12e} m ; "
            f"r_+={horizon_radius_m:.12e} m."
        )

    # Métrique de Kerr en coordonnées de Boyer-Lindquist.
    g = np.asarray(
        metric(params, float(radius_m), float(theta)),
        dtype=float,
    )

    if g.shape != (4, 4) or not np.all(np.isfinite(g)):
        raise WorldlinePreparationError(
            f"{name}: métrique Kerr invalide à la position initiale."
        )

    # Normalisation de la quadrivitesse timelike.
    norm = float(four_velocity @ g @ four_velocity)
    residual = norm + 1.0

    if not math.isfinite(norm):
        raise WorldlinePreparationError(
            f"{name}: norme temporelle non finie."
        )

    if abs(residual) > normalization_tolerance:
        raise WorldlinePreparationError(
            f"{name}: quadrivitesse non normalisée. "
            f"g(u,u)={norm:.12e}, valeur attendue=-1, "
            f"écart={residual:.12e}, "
            f"tolérance={normalization_tolerance:.3e}."
        )

    return {
        "label": name,
        "coordinate_system": "Boyer-Lindquist",
        "initial_position": {
            "t": float(coordinate_time),
            "r_over_M": float(radius_over_mass),
            "r_geometric_m": float(radius_m),
            "theta_rad": float(theta),
            "phi_rad": float(phi),
        },
        "initial_four_velocity": {
            "u_t": float(four_velocity[0]),
            "u_r": float(four_velocity[1]),
            "u_theta": float(four_velocity[2]),
            "u_phi": float(four_velocity[3]),
        },
        "timelike_norm": norm,
        "normalization_residual": residual,
        "outside_outer_horizon": True,
        "future_oriented_coordinate_time": True,
    }


def build_manifest(
    config: Any,
    config_module: Any,
    normalization_tolerance: float,
) -> dict[str, Any]:

    black_hole = find_black_hole_config(config, config_module)

    mass_geometric_m = float(black_hole.mass_geometric_m)
    spin_parameter_m = float(black_hole.spin_parameter_m)
    horizon_radius_m = float(black_hole.outer_horizon_radius_m)

    if not all(
        math.isfinite(value)
        for value in (
            mass_geometric_m,
            spin_parameter_m,
            horizon_radius_m,
        )
    ):
        raise WorldlinePreparationError(
            "Paramètres géométriques du trou noir non finis."
        )

    params = KerrParameters(
        M=mass_geometric_m,
        a=spin_parameter_m,
    )

    worldlines = {}

    for name in ("probe_A", "probe_B", "observer_C"):
        if not hasattr(config, name):
            raise WorldlinePreparationError(
                f"Configuration incomplète : attribut {name} absent."
            )

        worldlines[name] = prepare_worldline(
            name=name,
            initial_state=getattr(config, name),
            params=params,
            mass_geometric_m=mass_geometric_m,
            horizon_radius_m=horizon_radius_m,
            normalization_tolerance=normalization_tolerance,
        )

    return {
        "project": "KERR-NEUTRON-OBSERVATORY",
        "script": "02_probe_worldlines.py",
        "status": "INITIAL_CONDITIONS_VALIDATED",
        "physical_model": {
            "background": "Kerr",
            "coordinates": "Boyer-Lindquist",
            "metric_signature": "(-,+,+,+)",
            "units": "geometric units for spacetime calculations",
            "black_hole_mass_geometric_m": mass_geometric_m,
            "kerr_spin_parameter_m": spin_parameter_m,
            "outer_horizon_radius_m": horizon_radius_m,
        },
        "validation": {
            "timelike_normalization": "g_mu_nu u^mu u^nu = -1",
            "normalization_tolerance": normalization_tolerance,
            "geodesics_integrated": False,
            "neutron_star_perturbation_included": False,
            "quantum_decoherence_calculated": False,
        },
        "worldlines": worldlines,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prépare et valide les conditions initiales "
            "des lignes d'univers A, B et C."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "kno_experiment.json",
        help="Fichier JSON créé à partir du Script 01.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "worldline_initial_conditions.json",
        help="Destination du manifeste JSON.",
    )

    parser.add_argument(
        "--normalization-tolerance",
        type=float,
        default=1e-6,
        help="Tolérance sur g(u,u) + 1.",
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.normalization_tolerance)
        or args.normalization_tolerance <= 0.0
    ):
        parser.error(
            "--normalization-tolerance doit être strictement positive."
        )

    try:
        config_module = load_script_01()

        config = config_module.ExperimentConfig.load(
            args.config
        )

        manifest = build_manifest(
            config=config,
            config_module=config_module,
            normalization_tolerance=args.normalization_tolerance,
        )

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    except Exception as exc:
        print(
            f"ERREUR — préparation des lignes d'univers : {exc}",
            file=sys.stderr,
        )
        return 1

    print("Manifeste des conditions initiales créé :")
    print(args.output)
    print("Sondes traitées : A, B et observateur C.")
    print("Aucune géodésique n'a été intégrée.")
    print("Aucune mesure scientifique n'a été exécutée.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
