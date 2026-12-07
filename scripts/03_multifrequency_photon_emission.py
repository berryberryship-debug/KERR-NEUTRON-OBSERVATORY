
cd ~/projets/KERR-NEUTRON-OBSERVATORY || exit 1
mkdir -p scripts

cat > scripts/03_multifrequency_photon_emission.py <<'PY'
#!/usr/bin/env python3
"""
KERR-NEUTRON-OBSERVATORY
Script 03 — Préparation de l'émission multifréquence de la sonde B.

Les fréquences sont définies dans le référentiel local de B.

Ce script prépare :
- les canaux spectraux ;
- l'énergie d'un photon par canal ;
- la longueur d'onde dans le vide ;
- la période associée ;
- la fenêtre temporelle d'émission ;
- les métadonnées de puissance totale.

Il ne calcule pas :
- la direction d'émission dans le tétraèdre local ;
- la répartition spectrale de puissance ;
- la propagation des photons ;
- le redshift gravitationnel ;
- la réflexion sur la surface de B.

Aucune mesure scientifique n'est exécutée.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_01 = ROOT / "scripts" / "01_experiment_configuration.py"

# Constantes SI exactes.
PLANCK_J_S = 6.62607015e-34
LIGHT_SPEED_M_S = 299792458.0


class EmissionConfigurationError(RuntimeError):
    """Configuration d'émission absente ou physiquement invalide."""


def load_script_01():
    if not SCRIPT_01.is_file():
        raise EmissionConfigurationError(
            f"Script 01 introuvable : {SCRIPT_01}"
        )

    spec = importlib.util.spec_from_file_location(
        "kno_experiment_configuration",
        SCRIPT_01,
    )

    if spec is None or spec.loader is None:
        raise EmissionConfigurationError(
            "Impossible de charger le Script 01."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_config_object(config: Any, target_type: type):
    """Recherche un objet de configuration par son type."""
    for value in vars(config).values():
        if isinstance(value, target_type):
            return value

    raise EmissionConfigurationError(
        f"Objet de configuration {target_type.__name__} introuvable."
    )


def finite_positive(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise EmissionConfigurationError(
            f"{label} doit être numérique."
        ) from exc

    if not math.isfinite(number) or number <= 0.0:
        raise EmissionConfigurationError(
            f"{label} doit être fini et strictement positif."
        )

    return number


def build_emission_manifest(config: Any, config_module: Any):
    signal_config = find_config_object(
        config,
        config_module.PhotonSignalConfig,
    )

    frequencies = list(signal_config.frequencies_hz)

    if not frequencies:
        raise EmissionConfigurationError(
            "La liste des fréquences est vide."
        )

    validated_frequencies = [
        finite_positive(value, f"frequences_hz[{index}]")
        for index, value in enumerate(frequencies)
    ]

    # Les fréquences répétées créeraient des canaux spectraux ambigus.
    if len(set(validated_frequencies)) != len(validated_frequencies):
        raise EmissionConfigurationError(
            "Les fréquences doivent être uniques."
        )

    duration_s = finite_positive(
        signal_config.emission_duration_s,
        "emission_duration_s",
    )

    total_power_w = finite_positive(
        signal_config.emitted_power_w,
        "emitted_power_w",
    )

    channels = []

    for index, frequency_hz in enumerate(
        sorted(validated_frequencies)
    ):
        photon_energy_j = PLANCK_J_S * frequency_hz
        wavelength_m = LIGHT_SPEED_M_S / frequency_hz
        period_s = 1.0 / frequency_hz

        channels.append(
            {
                "channel_id": index,
                "local_frequency_hz": frequency_hz,
                "photon_energy_j": photon_energy_j,
                "vacuum_wavelength_m": wavelength_m,
                "oscillation_period_s": period_s,
                "emission_window_proper_time_s": {
                    "start": 0.0,
                    "end": duration_s,
                },
                "spectral_power_w": None,
                "photon_emission_rate_per_s": None,
                "spectral_power_status": (
                    "NOT_SPECIFIED_BY_CONFIGURATION"
                ),
            }
        )

    return {
        "project": "KERR-NEUTRON-OBSERVATORY",
        "script": "03_multifrequency_photon_emission.py",
        "status": "EMISSION_CHANNELS_PREPARED",
        "emitter": "probe_B",
        "frequency_reference_frame": (
            "local instantaneous rest frame of probe B"
        ),
        "time_reference": "proper time of probe B",
        "emission_model": {
            "type": "spectral emission window",
            "proper_duration_s": duration_s,
            "total_emitted_power_w": total_power_w,
            "power_distribution": None,
            "power_distribution_status": (
                "NOT_SPECIFIED"
            ),
        },
        "spectral_channels": channels,
        "physical_constants": {
            "Planck_constant_J_s": PLANCK_J_S,
            "speed_of_light_m_s": LIGHT_SPEED_M_S,
        },
        "limitations": [
            "No emission direction has been assigned.",
            "No local tetrad has been constructed.",
            "No spectral power distribution has been assumed.",
            "No photon trajectory has been integrated.",
            "No gravitational redshift has been calculated.",
            "No reflection event has been calculated.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prépare les canaux d'émission multifréquence "
            "de la sonde B."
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
        default=ROOT / "results" / "multifrequency_emission.json",
    )

    args = parser.parse_args()

    try:
        config_module = load_script_01()
        config = config_module.ExperimentConfig.load(args.config)

        manifest = build_emission_manifest(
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
            f"ERREUR — préparation de l'émission : {exc}",
            file=sys.stderr,
        )
        return 1

    print("Canaux spectraux préparés :", len(manifest["spectral_channels"]))
    print("Référentiel : référentiel local de B.")
    print("Aucune propagation photonique exécutée.")
    print("Manifeste :", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
