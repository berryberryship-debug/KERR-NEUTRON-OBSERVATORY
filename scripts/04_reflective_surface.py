
cd ~/projets/KERR-NEUTRON-OBSERVATORY || exit 1
mkdir -p scripts

cat > scripts/04_reflective_surface.py <<'PY'
#!/usr/bin/env python3
"""
KERR-NEUTRON-OBSERVATORY
Script 04 — Modèle de surface réfléchissante de la sonde B.

Le modèle travaille dans le référentiel local de la surface.

Il définit :
- la réflectivité énergétique ;
- la fraction diffuse de la puissance réfléchie ;
- la fraction spéculaire ;
- la normale locale à la surface ;
- la loi géométrique de réflexion spéculaire.

Convention :
- incoming_direction est orientée dans le sens de propagation
  du photon incident ;
- surface_normal est un vecteur unitaire ;
- la réflexion spéculaire suit la loi
      k_out = k_in - 2 (k_in . n) n

La composante diffuse est paramétrée, mais sa distribution
angulaire n'est pas encore modélisée.

Aucune propagation photonique n'est exécutée.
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
SCRIPT_01 = ROOT / "scripts" / "01_experiment_configuration.py"


class SurfaceConfigurationError(RuntimeError):
    """Paramètres de surface réfléchissante invalides."""


def load_script_01():
    if not SCRIPT_01.is_file():
        raise SurfaceConfigurationError(
            f"Script 01 introuvable : {SCRIPT_01}"
        )

    spec = importlib.util.spec_from_file_location(
        "kno_experiment_configuration",
        SCRIPT_01,
    )

    if spec is None or spec.loader is None:
        raise SurfaceConfigurationError(
            "Impossible de charger le Script 01."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_config_object(config: Any, target_type: type):
    for value in vars(config).values():
        if isinstance(value, target_type):
            return value

    raise SurfaceConfigurationError(
        f"Objet {target_type.__name__} introuvable dans la configuration."
    )


def finite_fraction(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SurfaceConfigurationError(
            f"{label} doit être numérique."
        ) from exc

    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise SurfaceConfigurationError(
            f"{label} doit être compris entre 0 et 1."
        )

    return number


def normalize_local_normal(values) -> np.ndarray:
    normal = np.asarray(values, dtype=float)

    if normal.shape != (3,):
        raise SurfaceConfigurationError(
            "normal_local doit avoir exactement trois composantes."
        )

    if not np.all(np.isfinite(normal)):
        raise SurfaceConfigurationError(
            "La normale locale contient une valeur non finie."
        )

    norm = float(np.linalg.norm(normal))

    if norm <= 0.0:
        raise SurfaceConfigurationError(
            "La normale locale ne peut pas être nulle."
        )

    return normal / norm


def reflect_specular(
    incoming_direction,
    surface_normal,
) -> np.ndarray:
    """
    Calcule la direction spéculaire dans un espace local euclidien.

    Les deux vecteurs sont des directions spatiales locales
    exprimées dans une base orthonormée.

    La direction incidente doit pointer vers la surface.
    """
    incoming = np.asarray(incoming_direction, dtype=float)
    normal = np.asarray(surface_normal, dtype=float)

    if incoming.shape != (3,) or normal.shape != (3,):
        raise SurfaceConfigurationError(
            "Les directions doivent être des vecteurs à trois composantes."
        )

    if not np.all(np.isfinite(incoming)):
        raise SurfaceConfigurationError(
            "La direction incidente contient une valeur non finie."
        )

    if not np.all(np.isfinite(normal)):
        raise SurfaceConfigurationError(
            "La normale contient une valeur non finie."
        )

    incoming_norm = float(np.linalg.norm(incoming))
    normal_norm = float(np.linalg.norm(normal))

    if incoming_norm <= 0.0 or normal_norm <= 0.0:
        raise SurfaceConfigurationError(
            "La direction incidente et la normale doivent être non nulles."
        )

    incoming = incoming / incoming_norm
    normal = normal / normal_norm

    incidence_cosine = float(np.dot(incoming, normal))

    # Une incidence valide vers la surface doit être dirigée
    # contre la normale extérieure choisie.
    if incidence_cosine >= 0.0:
        raise SurfaceConfigurationError(
            "Le photon incident ne pointe pas vers la surface "
            "selon l'orientation de la normale fournie."
        )

    outgoing = incoming - 2.0 * incidence_cosine * normal
    outgoing_norm = float(np.linalg.norm(outgoing))

    if not math.isfinite(outgoing_norm) or outgoing_norm <= 0.0:
        raise SurfaceConfigurationError(
            "La direction réfléchie est invalide."
        )

    return outgoing / outgoing_norm


def build_surface_manifest(config: Any, config_module: Any):
    surface = find_config_object(
        config,
        config_module.ReflectiveSurfaceConfig,
    )

    reflectivity = finite_fraction(
        surface.reflectivity,
        "reflectivity",
    )

    diffuse_fraction = finite_fraction(
        surface.diffuse_fraction,
        "diffuse_fraction",
    )

    normal = normalize_local_normal(surface.normal_local)

    specular_fraction = 1.0 - diffuse_fraction

    return {
        "project": "KERR-NEUTRON-OBSERVATORY",
        "script": "04_reflective_surface.py",
        "status": "REFLECTIVE_SURFACE_CONFIGURED",
        "surface": {
            "attached_to": "probe_B",
            "reference_frame": (
                "local orthonormal rest frame of the surface"
            ),
            "reflectivity": reflectivity,
            "diffuse_fraction_of_reflected_power": diffuse_fraction,
            "specular_fraction_of_reflected_power": specular_fraction,
            "absorbed_fraction": 1.0 - reflectivity,
            "normal_local_unit": normal.tolist(),
        },
        "reflection_law": {
            "specular": "k_out = k_in - 2*(k_in dot n)*n",
            "diffuse_component": (
                "PARAMETERIZED_ONLY; angular distribution not implemented"
            ),
        },
        "limitations": [
            "The local surface tetrad is not constructed here.",
            "The surface velocity is not calculated here.",
            "The incident photon direction is supplied by a later module.",
            "The diffuse angular distribution is not implemented.",
            "The reflection event is not propagated through Kerr spacetime.",
            "The model does not yet determine whether a reflected photon escapes.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Configure la surface réfléchissante locale de la sonde B."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "kno_experiment.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "reflective_surface.json",
    )

    args = parser.parse_args()

    try:
        config_module = load_script_01()
        config = config_module.ExperimentConfig.load(args.config)

        manifest = build_surface_manifest(
            config,
            config_module,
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
            f"ERREUR — configuration de la surface : {exc}",
            file=sys.stderr,
        )
        return 1

    print("Surface réfléchissante configurée pour B.")
    print("Réflexion spéculaire : loi locale définie.")
    print("Composante diffuse : paramétrée, non simulée.")
    print("Aucune propagation photonique exécutée.")
    print("Manifeste :", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
