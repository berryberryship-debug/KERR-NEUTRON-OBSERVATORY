
cd ~/projets/KERR-NEUTRON-OBSERVATORY || exit 1
mkdir -p scripts

cat > scripts/06_signal_transfer.py <<'PY'
#!/usr/bin/env python3
"""
KERR-NEUTRON-OBSERVATORY
Script 06 — Transfert spectral entre B, A et C.

Réutilise :
    kno.spacetime.kerr_metric
    kno.communication.redshift

Entrées :
    - configuration du Script 01 ;
    - événements d'émission et de réception ;
    - quadrivitesses de l'émetteur et du récepteur ;
    - quadrimpulsions du photon aux deux événements.

Le script calcule :
    - fréquence locale à l'émission ;
    - fréquence locale à la réception ;
    - rapport fréquentiel reçu/émis ;
    - redshift conventionnel ;
    - classification redshift / blueshift.

Il ne calcule pas les trajectoires des photons.
Il ne construit pas les quadrivecteurs manquants.
Il ne suppose pas que A ou C reçoivent un signal.
Chaque transfert doit correspondre à une trajectoire déjà établie.

Convention métrique : (-,+,+,+).
Coordonnées : Boyer-Lindquist.
Unités géométriques pour les calculs relativistes.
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
from kno.communication.redshift import (
    measured_frequency,
    frequency_shift,
)


class SignalTransferError(RuntimeError):
    """Erreur dans les données ou le calcul du transfert spectral."""


def load_script_01():
    if not SCRIPT_01.is_file():
        raise SignalTransferError(
            f"Script 01 introuvable : {SCRIPT_01}"
        )

    module_name = "kno_experiment_configuration"

    spec = importlib.util.spec_from_file_location(
        module_name,
        SCRIPT_01,
    )

    if spec is None or spec.loader is None:
        raise SignalTransferError(
            "Impossible de charger le Script 01."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def find_config_object(config: Any, target_type: type):
    for value in vars(config).values():
        if isinstance(value, target_type):
            return value

    raise SignalTransferError(
        f"Objet {target_type.__name__} absent de la configuration."
    )


def finite_vector(value, name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SignalTransferError(
            f"{name} doit être un vecteur numérique."
        ) from exc

    if vector.shape != (4,):
        raise SignalTransferError(
            f"{name} doit contenir exactement quatre composantes."
        )

    if not np.all(np.isfinite(vector)):
        raise SignalTransferError(
            f"{name} contient des valeurs non finies."
        )

    return vector


def finite_positive(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SignalTransferError(
            f"{name} doit être numérique."
        ) from exc

    if not math.isfinite(number) or number <= 0.0:
        raise SignalTransferError(
            f"{name} doit être fini et strictement positif."
        )

    return number


def load_transfer_input(path: Path) -> dict:
    if not path.is_file():
        raise SignalTransferError(
            f"Fichier d'entrée absent : {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SignalTransferError(
            f"Lecture JSON impossible : {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise SignalTransferError(
            "Le fichier d'entrée doit contenir un objet JSON."
        )

    transfers = data.get("transfers")

    if not isinstance(transfers, list) or not transfers:
        raise SignalTransferError(
            "Le champ transfers doit être une liste non vide."
        )

    return data


def prepare_parameters(config, config_module):
    black_hole = find_config_object(
        config,
        config_module.BlackHoleConfig,
    )

    mass_m = finite_positive(
        black_hole.mass_geometric_m,
        "masse géométrique Kerr",
    )

    spin_m = float(black_hole.spin_parameter_m)

    if not math.isfinite(spin_m) or abs(spin_m) > mass_m:
        raise SignalTransferError(
            "Paramètre de spin Kerr invalide."
        )

    params = KerrParameters(
        M=mass_m,
        a=spin_m,
    )

    return params, mass_m


def metric_at_event(params, position, name: str):
    coordinates = finite_vector(position, name)

    _, radius, theta, _ = coordinates

    if radius <= 0.0:
        raise SignalTransferError(
            f"{name}: rayon non positif."
        )

    if not 0.0 < theta < math.pi:
        raise SignalTransferError(
            f"{name}: theta doit appartenir à ]0, pi[."
        )

    g = np.asarray(
        metric(params, float(radius), float(theta)),
        dtype=float,
    )

    if g.shape != (4, 4) or not np.all(np.isfinite(g)):
        raise SignalTransferError(
            f"{name}: métrique invalide."
        )

    return g


def calculate_transfer(
    item: dict,
    params: KerrParameters,
    configured_frequencies: list[float],
) -> dict:

    if not isinstance(item, dict):
        raise SignalTransferError(
            "Chaque transfert doit être un objet JSON."
        )

    emitter = item.get("emitter")
    receiver = item.get("receiver")

    if emitter != "probe_B":
        raise SignalTransferError(
            "L'émetteur doit être probe_B dans ce protocole."
        )

    if receiver not in ("probe_A", "observer_C"):
        raise SignalTransferError(
            "Le récepteur doit être probe_A ou observer_C."
        )

    try:
        signal_index = int(item["signal_index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SignalTransferError(
            "signal_index doit désigner un canal spectral existant."
        ) from exc

    if not 0 <= signal_index < len(configured_frequencies):
        raise SignalTransferError(
            f"Canal spectral inexistant : {signal_index}."
        )

    emitted_frequency_hz = configured_frequencies[signal_index]

    emission_position = finite_vector(
        item.get("emission_position"),
        "emission_position",
    )

    reception_position = finite_vector(
        item.get("reception_position"),
        "reception_position",
    )

    emitter_velocity = finite_vector(
        item.get("emitter_four_velocity"),
        "emitter_four_velocity",
    )

    receiver_velocity = finite_vector(
        item.get("receiver_four_velocity"),
        "receiver_four_velocity",
    )

    photon_emission = finite_vector(
        item.get("photon_momentum_emission"),
        "photon_momentum_emission",
    )

    photon_reception = finite_vector(
        item.get("photon_momentum_reception"),
        "photon_momentum_reception",
    )

    emission_metric = metric_at_event(
        params,
        emission_position,
        "emission_position",
    )

    reception_metric = metric_at_event(
        params,
        reception_position,
        "reception_position",
    )

    result = frequency_shift(
        emission_metric,
        reception_metric,
        emitter_velocity,
        receiver_velocity,
        photon_emission,
        photon_reception,
    )

    # Les quadrimpulsions fournies fixent le rapport relativiste.
    # La fréquence physique configurée fixe l'échelle en hertz.
    received_frequency_hz = (
        emitted_frequency_hz * result.frequency_ratio
    )

    if not math.isfinite(received_frequency_hz):
        raise SignalTransferError(
            "La fréquence reçue calculée n'est pas finie."
        )

    if received_frequency_hz <= 0.0:
        raise SignalTransferError(
            "La fréquence reçue doit être strictement positive."
        )

    if result.frequency_ratio < 1.0:
        shift_type = "REDSHIFT"
    elif result.frequency_ratio > 1.0:
        shift_type = "BLUESHIFT"
    else:
        shift_type = "NO_FREQUENCY_SHIFT"

    return {
        "emitter": emitter,
        "receiver": receiver,
        "signal_index": signal_index,
        "emitted_frequency_hz": emitted_frequency_hz,
        "received_frequency_hz": received_frequency_hz,
        "frequency_ratio_received_over_emitted": (
            result.frequency_ratio
        ),
        "redshift_parameter": result.redshift,
        "shift_type": shift_type,
        "emission_measurement_geometric": (
            result.emitted_frequency
        ),
        "reception_measurement_geometric": (
            result.received_frequency
        ),
        "emission_position": emission_position.tolist(),
        "reception_position": reception_position.tolist(),
        "input_data_status": "SUPPLIED_BY_UPSTREAM_PROPAGATION",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Calcule le transfert fréquentiel des photons "
            "de B vers A ou C."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "kno_experiment.json",
    )

    parser.add_argument(
        "--transfer-input",
        type=Path,
        default=ROOT / "config" / "signal_transfer_events.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "signal_transfer_results.json",
    )

    args = parser.parse_args()

    try:
        config_module = load_script_01()
        config = config_module.ExperimentConfig.load(args.config)

        signal_config = find_config_object(
            config,
            config_module.PhotonSignalConfig,
        )

        frequencies = [
            finite_positive(value, f"frequency[{index}]")
            for index, value in enumerate(
                signal_config.frequencies_hz
            )
        ]

        if not frequencies:
            raise SignalTransferError(
                "Aucune fréquence n'est définie dans la configuration."
            )

        params, mass_m = prepare_parameters(
            config,
            config_module,
        )

        input_data = load_transfer_input(
            args.transfer_input
        )

        results = []

        for item in input_data["transfers"]:
            results.append(
                calculate_transfer(
                    item,
                    params,
                    frequencies,
                )
            )

        output = {
            "project": "KERR-NEUTRON-OBSERVATORY",
            "script": "06_signal_transfer.py",
            "status": "SPECTRAL_TRANSFERS_CALCULATED",
            "spacetime": "isolated Kerr",
            "coordinate_system": "Boyer-Lindquist",
            "metric_mass_geometric_m": mass_m,
            "frequency_reference": (
                "local proper frequency at emission on probe B"
            ),
            "results": results,
            "limitations": [
                "Photon trajectories are not calculated here.",
                "Input four-vectors must come from a validated upstream model.",
                "The neutron-star perturbation is not included.",
                "Detector response and received intensity are not calculated.",
                "A missing transfer event is not interpreted as a received signal.",
            ],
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
            f"ERREUR — transfert spectral : {exc}",
            file=sys.stderr,
        )
        return 1

    print("Transferts spectraux calculés :", len(results))
    print("Émetteur : B")
    print("Récepteurs présents :", ", ".join(
        sorted({entry["receiver"] for entry in results})
    ))
    print("Aucune trajectoire photonique n'a été intégrée.")
    print("Résultat :", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
