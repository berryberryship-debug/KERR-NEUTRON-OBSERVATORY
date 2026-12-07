
cd ~/projets/KERR-NEUTRON-OBSERVATORY || exit 1
mkdir -p scripts

cat > scripts/05_reflected_photon_propagation.py <<'PY'
#!/usr/bin/env python3
"""
KERR-NEUTRON-OBSERVATORY
Script 05 — Propagation des photons réfléchis dans Kerr.

Entrée :
    Un fichier JSON contenant les conditions initiales d'un photon
    en coordonnées de Boyer-Lindquist.

Calcul :
    Intégration d'une géodésique nulle dans le fond Kerr isolé,
    au moyen du moteur existant kno.propagation.null_geodesics.

Classification :
    ESCAPE_THRESHOLD_REACHED
    HORIZON_TERMINATED
    AFFINE_LIMIT_REACHED
    NOT_CLASSIFIED

Ce script ne construit pas encore le tétraèdre local de réflexion.
Il ne transforme donc pas directement les sorties du Script 04
en quadrivecteurs de photons.

Il ne modélise pas encore la perturbation gravitationnelle
de l'étoile à neutrons.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPT_01 = ROOT / "scripts" / "01_experiment_configuration.py"

sys.path.insert(0, str(SRC))

from kno.spacetime.kerr_metric import KerrParameters, metric
from kno.propagation.null_geodesics import (
    NullRay,
    integrate_null_geodesic,
)


class PhotonPropagationError(RuntimeError):
    """Erreur de configuration ou de propagation photonique."""


def load_script_01():
    if not SCRIPT_01.is_file():
        raise PhotonPropagationError(
            f"Script 01 introuvable : {SCRIPT_01}"
        )

    module_name = "kno_experiment_configuration"

    spec = importlib.util.spec_from_file_location(
        module_name,
        SCRIPT_01,
    )

    if spec is None or spec.loader is None:
        raise PhotonPropagationError(
            "Impossible de charger le Script 01."
        )

    module = importlib.util.module_from_spec(spec)

    # Enregistrement requis pour les résolutions internes
    # de certaines constructions dataclass.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def find_black_hole_config(config: Any, config_module: Any):
    target_type = config_module.BlackHoleConfig

    for value in vars(config).values():
        if isinstance(value, target_type):
            return value

    raise PhotonPropagationError(
        "BlackHoleConfig introuvable dans ExperimentConfig."
    )


def finite_vector(values, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)

    if vector.shape != (4,):
        raise PhotonPropagationError(
            f"{name} doit contenir quatre composantes."
        )

    if not np.all(np.isfinite(vector)):
        raise PhotonPropagationError(
            f"{name} contient une valeur non finie."
        )

    return vector


def positive_float(value, name: str) -> float:
    number = float(value)

    if not math.isfinite(number) or number <= 0.0:
        raise PhotonPropagationError(
            f"{name} doit être fini et strictement positif."
        )

    return number


def load_photon_input(path: Path) -> dict:
    if not path.is_file():
        raise PhotonPropagationError(
            f"Fichier de conditions initiales absent : {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PhotonPropagationError(
            f"Impossible de lire le fichier photon : {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise PhotonPropagationError(
            "Le fichier photon doit contenir un objet JSON."
        )

    if "initial_position" not in data:
        raise PhotonPropagationError(
            "Champ initial_position absent."
        )

    if "initial_wave_vector" not in data:
        raise PhotonPropagationError(
            "Champ initial_wave_vector absent."
        )

    return data


def prepare_kerr_parameters(config, config_module):
    black_hole = find_black_hole_config(
        config,
        config_module,
    )

    mass_m = float(black_hole.mass_geometric_m)
    spin_m = float(black_hole.spin_parameter_m)

    if not math.isfinite(mass_m) or mass_m <= 0.0:
        raise PhotonPropagationError(
            "Masse géométrique Kerr invalide."
        )

    if not math.isfinite(spin_m) or abs(spin_m) > mass_m:
        raise PhotonPropagationError(
            "Paramètre de spin Kerr invalide : |a| doit être <= M."
        )

    params = KerrParameters(
        M=mass_m,
        a=spin_m,
    )

    horizon_radius_m = mass_m + math.sqrt(
        mass_m**2 - spin_m**2
    )

    return params, mass_m, horizon_radius_m


def propagate(
    params: KerrParameters,
    mass_m: float,
    horizon_radius_m: float,
    photon_data: dict,
    escape_radius_over_M: float,
    lambda_max: float,
    max_step: float,
    rtol: float,
    atol: float,
) -> dict:

    position = finite_vector(
        photon_data["initial_position"],
        "initial_position",
    )

    wave_vector = finite_vector(
        photon_data["initial_wave_vector"],
        "initial_wave_vector",
    )

    t, r, theta, phi = position

    if r <= horizon_radius_m:
        raise PhotonPropagationError(
            "Le photon doit commencer à l'extérieur "
            "de l'horizon extérieur."
        )

    if not 0.0 < theta < math.pi:
        raise PhotonPropagationError(
            "La coordonnée theta doit appartenir à ]0, pi[."
        )

    if wave_vector[0] <= 0.0:
        raise PhotonPropagationError(
            "La composante k^t doit être positive."
        )

    g = np.asarray(
        metric(params, float(r), float(theta)),
        dtype=float,
    )

    null_norm = float(wave_vector @ g @ wave_vector)

    scale = max(
        1.0,
        float(np.linalg.norm(g))
        * float(np.linalg.norm(wave_vector)) ** 2,
    )

    normalized_null_residual = abs(null_norm) / scale

    if normalized_null_residual > 1e-8:
        raise PhotonPropagationError(
            "Le quadrivecteur initial n'est pas suffisamment nul : "
            f"g(k,k)={null_norm:.12e}, "
            f"résidu relatif={normalized_null_residual:.12e}."
        )

    initial_ray = NullRay(
        position=position.copy(),
        wave_vector=wave_vector.copy(),
        affine_param=0.0,
    )

    trajectory, affine_parameters = integrate_null_geodesic(
        params,
        initial_ray,
        lambda_max=lambda_max,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        stop_at_horizon=True,
    )

    trajectory = np.asarray(trajectory, dtype=float)
    affine_parameters = np.asarray(affine_parameters, dtype=float)

    if trajectory.ndim != 2 or trajectory.shape[1] != 8:
        raise PhotonPropagationError(
            "Format inattendu de la trajectoire : "
            "huit colonnes sont attendues."
        )

    if len(trajectory) == 0:
        raise PhotonPropagationError(
            "Le moteur n'a retourné aucun point de trajectoire."
        )

    if not np.all(np.isfinite(trajectory)):
        raise PhotonPropagationError(
            "La trajectoire contient des valeurs non finies."
        )

    radii = trajectory[:, 1]

    escape_radius_m = escape_radius_over_M * mass_m

    escaped = bool(np.any(radii >= escape_radius_m))

    horizon_tolerance = max(
        1e-7 * mass_m,
        1e-9,
    )

    horizon_terminated = bool(
        radii[-1] <= horizon_radius_m + horizon_tolerance
    )

    if escaped:
        classification = "ESCAPE_THRESHOLD_REACHED"
    elif horizon_terminated:
        classification = "HORIZON_TERMINATED"
    else:
        classification = "AFFINE_LIMIT_REACHED"

    final_state = trajectory[-1]

    return {
        "classification": classification,
        "escape_threshold": {
            "radius_over_M": escape_radius_over_M,
            "radius_m": escape_radius_m,
            "reached": escaped,
        },
        "horizon": {
            "outer_radius_m": horizon_radius_m,
            "terminated_near_horizon": horizon_terminated,
        },
        "initial_null_residual": null_norm,
        "initial_null_residual_relative": normalized_null_residual,
        "number_of_integrated_points": int(len(trajectory)),
        "final_affine_parameter": (
            float(affine_parameters[-1])
            if affine_parameters.size
            else None
        ),
        "final_position": {
            "t": float(final_state[0]),
            "r_m": float(final_state[1]),
            "theta_rad": float(final_state[2]),
            "phi_rad": float(final_state[3]),
        },
        "trajectory": trajectory.tolist(),
        "affine_parameters": affine_parameters.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Intègre la propagation d'un photon réfléchi "
            "dans un fond Kerr."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "kno_experiment.json",
    )

    parser.add_argument(
        "--photon-input",
        type=Path,
        default=ROOT / "config" / "reflected_photon_initial.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "reflected_photon_trajectory.json",
    )

    parser.add_argument(
        "--escape-radius-over-M",
        type=float,
        default=100.0,
    )

    parser.add_argument(
        "--lambda-max",
        type=float,
        default=800.0,
    )

    parser.add_argument(
        "--max-step",
        type=float,
        default=0.4,
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-8,
    )

    parser.add_argument(
        "--atol",
        type=float,
        default=1e-8,
    )

    args = parser.parse_args()

    try:
        escape_radius = positive_float(
            args.escape_radius_over_M,
            "escape-radius-over-M",
        )

        lambda_max = positive_float(
            args.lambda_max,
            "lambda-max",
        )

        max_step = positive_float(
            args.max_step,
            "max-step",
        )

        rtol = positive_float(args.rtol, "rtol")
        atol = positive_float(args.atol, "atol")

        config_module = load_script_01()
        config = config_module.ExperimentConfig.load(args.config)

        params, mass_m, horizon_radius_m = prepare_kerr_parameters(
            config,
            config_module,
        )

        photon_data = load_photon_input(args.photon_input)

        result = propagate(
            params=params,
            mass_m=mass_m,
            horizon_radius_m=horizon_radius_m,
            photon_data=photon_data,
            escape_radius_over_M=escape_radius,
            lambda_max=lambda_max,
            max_step=max_step,
            rtol=rtol,
            atol=atol,
        )

        output = {
            "project": "KERR-NEUTRON-OBSERVATORY",
            "script": "05_reflected_photon_propagation.py",
            "spacetime_model": "isolated Kerr",
            "coordinates": "Boyer-Lindquist",
            "status": result["classification"],
            "physical_scope": {
                "neutron_star_perturbation_included": False,
                "local_reflection_tetrad_constructed": False,
                "photon_propagation_integrated": True,
            },
            "result": result,
        }

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                output,
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    except Exception as exc:
        print(
            f"ERREUR — propagation photonique : {exc}",
            file=sys.stderr,
        )
        return 1

    print("Propagation photonique terminée.")
    print("Classification :", result["classification"])
    print("Points intégrés :", result["number_of_integrated_points"])
    print("Résultat :", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
