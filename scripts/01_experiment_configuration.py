
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KERR_NEUTRON_OBSERVATORY
scripts/01_experiment_configuration.py

Configuration centrale du protocole expérimental.

Responsabilités :
- définir le trou noir de Kerr ;
- définir le compagnon étoile à neutrons ;
- définir les positions et quadrivitesses initiales A, B et C ;
- conserver les fréquences de signaux à étudier ;
- définir les propriétés de la surface réfléchissante de B ;
- centraliser les paramètres des expériences quantiques et gravitationnelles.

Ce module ne lance aucune simulation.

Unités d'entrée :
- masses : kg ;
- séparation binaire : m ;
- fréquences : Hz ;
- positions radiales : unités de M géométrisé ;
- angles : radians ;
- quadrivitesses : composantes contravariantes dans les coordonnées
  de Boyer-Lindquist (t, r, theta, phi).

Convention géométrique :
G = c = 1
Signature (-,+,+,+)

IMPORTANT :
Le modèle Kerr isolé ne constitue pas à lui seul la métrique exacte
d'un système binaire trou noir-étoile à neutrons.
La configuration conserve séparément les paramètres du compagnon.
Le modèle gravitationnel effectif sera choisi dans les modules suivants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import math


G_SI = 6.67430e-11
C_SI = 299_792_458.0
SOLAR_MASS_KG = 1.98847e30


class ConfigurationError(ValueError):
    """Configuration expérimentale invalide."""


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{name} doit être numérique."
        ) from exc

    if not math.isfinite(result):
        raise ConfigurationError(
            f"{name} doit être fini."
        )

    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)

    if result <= 0.0:
        raise ConfigurationError(
            f"{name} doit être strictement positif."
        )

    return result


def _angle(value: Any, name: str) -> float:
    result = _finite(value, name)

    if not 0.0 <= result <= math.pi:
        raise ConfigurationError(
            f"{name} doit appartenir à [0, pi]."
        )

    return result


def _vector4(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ConfigurationError(
            f"{name} doit contenir exactement quatre composantes."
        )

    result = tuple(
        _finite(component, f"{name}[{index}]")
        for index, component in enumerate(value)
    )

    return result


@dataclass(frozen=True, slots=True)
class BlackHoleConfig:
    mass_kg: float
    dimensionless_spin: float

    def __post_init__(self) -> None:
        mass = _positive(self.mass_kg, "black_hole.mass_kg")
        spin = _finite(
            self.dimensionless_spin,
            "black_hole.dimensionless_spin",
        )

        if abs(spin) > 1.0:
            raise ConfigurationError(
                "Le spin adimensionnel doit satisfaire |chi| <= 1."
            )

        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "dimensionless_spin", spin)

    @property
    def mass_geometric_m(self) -> float:
        return G_SI * self.mass_kg / C_SI**2

    @property
    def spin_parameter_m(self) -> float:
        return (
            self.dimensionless_spin
            * self.mass_geometric_m
        )

    @property
    def outer_horizon_radius_m(self) -> float:
        mass = self.mass_geometric_m
        spin = self.spin_parameter_m

        return mass + math.sqrt(
            max(0.0, mass**2 - spin**2)
        )


@dataclass(frozen=True, slots=True)
class NeutronStarConfig:
    mass_kg: float
    radius_m: float
    separation_m: float
    orbital_phase_rad: float
    orbital_inclination_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "mass_kg",
            _positive(self.mass_kg, "neutron_star.mass_kg"),
        )
        object.__setattr__(
            self,
            "radius_m",
            _positive(self.radius_m, "neutron_star.radius_m"),
        )
        object.__setattr__(
            self,
            "separation_m",
            _positive(
                self.separation_m,
                "neutron_star.separation_m",
            ),
        )

        phase = _finite(
            self.orbital_phase_rad,
            "neutron_star.orbital_phase_rad",
        )

        inclination = _angle(
            self.orbital_inclination_rad,
            "neutron_star.orbital_inclination_rad",
        )

        object.__setattr__(self, "orbital_phase_rad", phase)
        object.__setattr__(
            self,
            "orbital_inclination_rad",
            inclination,
        )

    @property
    def mass_geometric_m(self) -> float:
        return G_SI * self.mass_kg / C_SI**2


@dataclass(frozen=True, slots=True)
class ProbeInitialState:
    """
    État initial d'une sonde ou d'un observateur.

    position :
        (t, r/M, theta, phi)

    four_velocity :
        (u^t, u^r, u^theta, u^phi)

    La normalisation g(u,u) = -1 sera contrôlée dans le module
    de construction des trajectoires, avec la métrique retenue.
    """

    position: tuple[float, ...]
    four_velocity: tuple[float, ...]

    def __post_init__(self) -> None:
        position = _vector4(self.position, "position")
        velocity = _vector4(
            self.four_velocity,
            "four_velocity",
        )

        if position[1] <= 0.0:
            raise ConfigurationError(
                "Le rayon initial r/M doit être positif."
            )

        if not 0.0 <= position[2] <= math.pi:
            raise ConfigurationError(
                "L'angle theta doit appartenir à [0, pi]."
            )

        object.__setattr__(self, "position", position)
        object.__setattr__(self, "four_velocity", velocity)


@dataclass(frozen=True, slots=True)
class ReflectiveSurfaceConfig:
    """
    Propriétés optiques idéalisées de la surface de B.

    reflectivity :
        fraction énergétique réfléchie, entre 0 et 1.

    normal_local :
        normale unitaire spatiale dans le référentiel local de B.
        Sa normalisation sera contrôlée avec la tétrade locale.

    diffuse_fraction :
        fraction de la réflexion traitée comme diffuse.
        La fraction restante est spéculaire.
    """

    reflectivity: float
    diffuse_fraction: float
    normal_local: tuple[float, float, float]

    def __post_init__(self) -> None:
        reflectivity = _finite(
            self.reflectivity,
            "reflective_surface.reflectivity",
        )
        diffuse = _finite(
            self.diffuse_fraction,
            "reflective_surface.diffuse_fraction",
        )

        if not 0.0 <= reflectivity <= 1.0:
            raise ConfigurationError(
                "La réflectivité doit appartenir à [0, 1]."
            )

        if not 0.0 <= diffuse <= 1.0:
            raise ConfigurationError(
                "La fraction diffuse doit appartenir à [0, 1]."
            )

        if (
            not isinstance(self.normal_local, (list, tuple))
            or len(self.normal_local) != 3
        ):
            raise ConfigurationError(
                "normal_local doit contenir trois composantes."
            )

        normal = tuple(
            _finite(v, "reflective_surface.normal_local")
            for v in self.normal_local
        )

        norm = math.sqrt(sum(v * v for v in normal))

        if not math.isclose(norm, 1.0, rel_tol=1e-8, abs_tol=1e-8):
            raise ConfigurationError(
                "La normale locale doit être unitaire."
            )

        object.__setattr__(self, "reflectivity", reflectivity)
        object.__setattr__(self, "diffuse_fraction", diffuse)
        object.__setattr__(self, "normal_local", normal)


@dataclass(frozen=True, slots=True)
class PhotonSignalConfig:
    frequencies_hz: tuple[float, ...]
    emission_duration_s: float
    emitted_power_w: float

    def __post_init__(self) -> None:
        if not self.frequencies_hz:
            raise ConfigurationError(
                "La liste des fréquences ne peut pas être vide."
            )

        frequencies = tuple(
            _positive(value, f"frequencies_hz[{index}]")
            for index, value in enumerate(self.frequencies_hz)
        )

        if len(set(frequencies)) != len(frequencies):
            raise ConfigurationError(
                "Les fréquences doivent être distinctes."
            )

        object.__setattr__(
            self,
            "frequencies_hz",
            frequencies,
        )

        object.__setattr__(
            self,
            "emission_duration_s",
            _positive(
                self.emission_duration_s,
                "emission_duration_s",
            ),
        )

        object.__setattr__(
            self,
            "emitted_power_w",
            _positive(
                self.emitted_power_w,
                "emitted_power_w",
            ),
        )


@dataclass(frozen=True, slots=True)
class QuantumConfig:
    energy_gap_j: float
    initial_state: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "energy_gap_j",
            _positive(self.energy_gap_j, "quantum.energy_gap_j"),
        )

        if self.initial_state != "bell_phi_plus":
            raise ConfigurationError(
                "L'état initial pris en charge ici est "
                "'bell_phi_plus'."
            )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    black_hole: BlackHoleConfig
    neutron_star: NeutronStarConfig

    probe_A: ProbeInitialState
    probe_B: ProbeInitialState
    observer_C: ProbeInitialState

    reflective_surface: ReflectiveSurfaceConfig
    photon_signals: PhotonSignalConfig
    quantum: QuantumConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        if not isinstance(data, dict):
            raise ConfigurationError(
                "La racine du fichier de configuration doit être un objet."
            )

        required = {
            "black_hole",
            "neutron_star",
            "probe_A",
            "probe_B",
            "observer_C",
            "reflective_surface",
            "photon_signals",
            "quantum",
        }

        missing = required - data.keys()

        if missing:
            raise ConfigurationError(
                "Sections manquantes : "
                + ", ".join(sorted(missing))
            )

        try:
            return cls(
                black_hole=BlackHoleConfig(
                    **data["black_hole"]
                ),
                neutron_star=NeutronStarConfig(
                    **data["neutron_star"]
                ),
                probe_A=ProbeInitialState(
                    **data["probe_A"]
                ),
                probe_B=ProbeInitialState(
                    **data["probe_B"]
                ),
                observer_C=ProbeInitialState(
                    **data["observer_C"]
                ),
                reflective_surface=ReflectiveSurfaceConfig(
                    **data["reflective_surface"]
                ),
                photon_signals=PhotonSignalConfig(
                    **data["photon_signals"]
                ),
                quantum=QuantumConfig(
                    **data["quantum"]
                ),
            )
        except TypeError as exc:
            raise ConfigurationError(
                f"Structure de configuration incorrecte : {exc}"
            ) from exc

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        source = Path(path)

        if not source.is_file():
            raise ConfigurationError(
                f"Fichier de configuration introuvable : {source}"
            )

        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"JSON invalide à la ligne {exc.lineno}, "
                f"colonne {exc.colno}."
            ) from exc

        return cls.from_dict(data)

    def to_summary(self) -> dict[str, Any]:
        return {
            "black_hole": {
                "mass_kg": self.black_hole.mass_kg,
                "dimensionless_spin": (
                    self.black_hole.dimensionless_spin
                ),
                "mass_geometric_m": (
                    self.black_hole.mass_geometric_m
                ),
                "spin_parameter_m": (
                    self.black_hole.spin_parameter_m
                ),
                "outer_horizon_radius_m": (
                    self.black_hole.outer_horizon_radius_m
                ),
            },
            "neutron_star": {
                "mass_kg": self.neutron_star.mass_kg,
                "radius_m": self.neutron_star.radius_m,
                "separation_m": self.neutron_star.separation_m,
                "orbital_phase_rad": (
                    self.neutron_star.orbital_phase_rad
                ),
                "orbital_inclination_rad": (
                    self.neutron_star.orbital_inclination_rad
                ),
            },
            "probe_A": {
                "position": self.probe_A.position,
                "four_velocity": self.probe_A.four_velocity,
            },
            "probe_B": {
                "position": self.probe_B.position,
                "four_velocity": self.probe_B.four_velocity,
            },
            "observer_C": {
                "position": self.observer_C.position,
                "four_velocity": self.observer_C.four_velocity,
            },
            "reflective_surface": {
                "reflectivity": self.reflective_surface.reflectivity,
                "diffuse_fraction": (
                    self.reflective_surface.diffuse_fraction
                ),
                "normal_local": (
                    self.reflective_surface.normal_local
                ),
            },
            "photon_signals": {
                "frequencies_hz": (
                    self.photon_signals.frequencies_hz
                ),
                "emission_duration_s": (
                    self.photon_signals.emission_duration_s
                ),
                "emitted_power_w": (
                    self.photon_signals.emitted_power_w
                ),
            },
            "quantum": {
                "energy_gap_j": self.quantum.energy_gap_j,
                "initial_state": self.quantum.initial_state,
            },
        }


def write_template(path: str | Path) -> None:
    """Écrit un gabarit sans inventer de paramètres physiques."""

    template = {
        "black_hole": {
            "mass_kg": None,
            "dimensionless_spin": None
        },
        "neutron_star": {
            "mass_kg": None,
            "radius_m": None,
            "separation_m": None,
            "orbital_phase_rad": None,
            "orbital_inclination_rad": None
        },
        "probe_A": {
            "position": None,
            "four_velocity": None
        },
        "probe_B": {
            "position": None,
            "four_velocity": None
        },
        "observer_C": {
            "position": None,
            "four_velocity": None
        },
        "reflective_surface": {
            "reflectivity": None,
            "diffuse_fraction": None,
            "normal_local": None
        },
        "photon_signals": {
            "frequencies_hz": None,
            "emission_duration_s": None,
            "emitted_power_w": None
        },
        "quantum": {
            "energy_gap_j": None,
            "initial_state": "bell_phi_plus"
        }
    }

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_text(
        json.dumps(template, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Configuration centrale KERR_NEUTRON_OBSERVATORY."
    )

    parser.add_argument(
        "--config",
        default="config/kno_experiment.json",
        help="Chemin du fichier JSON de configuration.",
    )

    parser.add_argument(
        "--write-template",
        action="store_true",
        help="Créer un gabarit JSON vide sans lancer de simulation.",
    )

    args = parser.parse_args()

    if args.write_template:
        write_template(args.config)
        print(f"Gabarit créé : {args.config}")
        return 0

    try:
        config = ExperimentConfig.load(args.config)
    except ConfigurationError as exc:
        parser.error(str(exc))

    print(json.dumps(
        config.to_summary(),
        indent=2,
        ensure_ascii=False,
    ))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
