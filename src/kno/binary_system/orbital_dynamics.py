
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/binary_system/orbital_dynamics.py

Dynamique orbitale newtonienne d'un système binaire.

Unités :
    G = c = 1
    Masses et distances en unités géométriques.

Ce module calcule :
    - masse totale et masse réduite ;
    - paramètre de masse symétrique ;
    - séparation orbitale ;
    - fréquence orbitale képlérienne ;
    - vitesse orbitale caractéristique ;
    - énergie et moment cinétique orbitaux newtoniens ;
    - fréquence dominante des ondes gravitationnelles.

LIMITES
-------
Approximation newtonienne. Ce module ne décrit pas :
    - la précession relativiste ;
    - les corrections post-newtoniennes ;
    - la dynamique proche de l'ISCO ;
    - la déformation relativiste de l'étoile ;
    - la fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from kno.units import (
    UnitsError,
    solar_masses_to_geometric_mass as _solar_mass_conversion,
    frequency_geometric_to_hz as _frequency_conversion,
)


class OrbitalDynamicsError(ValueError):
    """Erreur de paramètres orbitaux."""


@dataclass(frozen=True)
class BinaryParameters:
    """Paramètres d'un système binaire circulaire."""

    mass_1: float
    mass_2: float
    separation: float
    eccentricity: float = 0.0

    def validate(self) -> None:
        values = (
            self.mass_1,
            self.mass_2,
            self.separation,
            self.eccentricity,
        )

        try:
            finite = all(math.isfinite(value) for value in values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise OrbitalDynamicsError(
                "Les paramètres doivent être numériques et finis."
            ) from exc

        if not finite:
            raise OrbitalDynamicsError(
                "Les paramètres doivent être finis."
            )

        if self.mass_1 <= 0.0 or self.mass_2 <= 0.0:
            raise OrbitalDynamicsError(
                "Les deux masses doivent être positives."
            )

        if self.separation <= 0.0:
            raise OrbitalDynamicsError(
                "La séparation doit être positive."
            )

        if not 0.0 <= self.eccentricity < 1.0:
            raise OrbitalDynamicsError(
                "L'excentricité doit satisfaire 0 <= e < 1."
            )


@dataclass(frozen=True)
class NewtonianBinaryModel:
    """Grandeurs orbitales d'un système binaire newtonien."""

    parameters: BinaryParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def total_mass(self) -> float:
        return self.parameters.mass_1 + self.parameters.mass_2

    @property
    def reduced_mass(self) -> float:
        m1 = self.parameters.mass_1
        m2 = self.parameters.mass_2
        return m1 * m2 / (m1 + m2)

    @property
    def symmetric_mass_ratio(self) -> float:
        return self.reduced_mass / self.total_mass

    @property
    def mass_ratio(self) -> float:
        """Rapport q = m2/m1."""
        return self.parameters.mass_2 / self.parameters.mass_1

    @property
    def orbital_angular_frequency(self) -> float:
        """Fréquence angulaire képlérienne : Omega² = M/a³."""
        return math.sqrt(
            self.total_mass / self.parameters.separation**3
        )

    @property
    def orbital_frequency(self) -> float:
        """Fréquence orbitale en cycles par unité de temps."""
        return self.orbital_angular_frequency / (2.0 * math.pi)

    @property
    def gravitational_wave_frequency(self) -> float:
        """Fréquence dominante quadrupolaire : f_GW = 2 f_orbit."""
        return 2.0 * self.orbital_frequency

    @property
    def relative_orbital_velocity(self) -> float:
        """Vitesse relative caractéristique : v = sqrt(M/a)."""
        return math.sqrt(
            self.total_mass / self.parameters.separation
        )

    @property
    def orbital_period(self) -> float:
        return 2.0 * math.pi / self.orbital_angular_frequency

    @property
    def newtonian_binding_energy(self) -> float:
        """Énergie orbitale circulaire : E = -m1*m2/(2a)."""
        return -(
            self.parameters.mass_1 * self.parameters.mass_2
        ) / (2.0 * self.parameters.separation)

    @property
    def orbital_angular_momentum(self) -> float:
        """Moment cinétique orbital : L = mu sqrt(M a)."""
        return (
            self.reduced_mass
            * math.sqrt(
                self.total_mass * self.parameters.separation
            )
        )

    @property
    def periastron_distance(self) -> float:
        return (
            self.parameters.separation
            * (1.0 - self.parameters.eccentricity)
        )

    @property
    def apastron_distance(self) -> float:
        return (
            self.parameters.separation
            * (1.0 + self.parameters.eccentricity)
        )

    def centre_of_mass_positions(self) -> tuple[float, float]:
        """
        Distances au barycentre :
            r1 = a*m2/M
            r2 = a*m1/M

        Retourne (r1, r2).
        """
        a = self.parameters.separation
        m1 = self.parameters.mass_1
        m2 = self.parameters.mass_2
        total = self.total_mass

        return a * m2 / total, a * m1 / total

    def summary(self) -> dict[str, float]:
        return {
            "total_mass": self.total_mass,
            "reduced_mass": self.reduced_mass,
            "symmetric_mass_ratio": self.symmetric_mass_ratio,
            "mass_ratio": self.mass_ratio,
            "separation": self.parameters.separation,
            "orbital_angular_frequency": (
                self.orbital_angular_frequency
            ),
            "orbital_frequency": self.orbital_frequency,
            "gravitational_wave_frequency": (
                self.gravitational_wave_frequency
            ),
            "orbital_period": self.orbital_period,
            "relative_orbital_velocity": (
                self.relative_orbital_velocity
            ),
            "binding_energy": self.newtonian_binding_energy,
            "orbital_angular_momentum": (
                self.orbital_angular_momentum
            ),
        }


def solar_masses_to_geometric_mass(
    mass_solar: float,
) -> float:
    """
    Convertit une masse solaire en masse géométrique exprimée en km.
    La conversion physique est centralisée dans kno.units.
    """
    try:
        return _solar_mass_conversion(mass_solar)
    except UnitsError as exc:
        raise OrbitalDynamicsError(str(exc)) from exc


def frequency_geometric_to_hz(
    frequency_geo: float,
) -> float:
    """
    Convertit une fréquence géométrique km^-1 en Hz.

    Préserve le comportement historique :
    les fréquences finies négatives et nulles sont acceptées.
    """
    try:
        value = float(frequency_geo)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OrbitalDynamicsError(
            "La fréquence doit être finie."
        ) from exc

    if not math.isfinite(value):
        raise OrbitalDynamicsError(
            "La fréquence doit être finie."
        )

    if value == 0.0:
        return 0.0

    try:
        converted = _frequency_conversion(abs(value))
        return math.copysign(converted, value)
    except UnitsError as exc:
        raise OrbitalDynamicsError(str(exc)) from exc


def create_binary_from_solar_units(
    mass_1_solar: float,
    mass_2_solar: float,
    separation_km: float,
    eccentricity: float = 0.0,
) -> NewtonianBinaryModel:
    """
    Construit un système binaire à partir de masses solaires
    et d'une séparation en kilomètres.
    """
    parameters = BinaryParameters(
        mass_1=solar_masses_to_geometric_mass(mass_1_solar),
        mass_2=solar_masses_to_geometric_mass(mass_2_solar),
        separation=float(separation_km),
        eccentricity=eccentricity,
    )

    return NewtonianBinaryModel(parameters)


def self_test() -> None:
    """Tests analytiques élémentaires."""

    binary = create_binary_from_solar_units(
        mass_1_solar=10.0,
        mass_2_solar=1.4,
        separation_km=100.0,
    )

    assert binary.total_mass > 0.0
    assert binary.reduced_mass > 0.0
    assert 0.0 < binary.symmetric_mass_ratio <= 0.25
    assert binary.orbital_angular_frequency > 0.0
    assert binary.orbital_period > 0.0

    assert math.isclose(
        binary.gravitational_wave_frequency,
        2.0 * binary.orbital_frequency,
        rel_tol=1e-14,
    )

    assert binary.newtonian_binding_energy < 0.0

    r1, r2 = binary.centre_of_mass_positions()

    assert math.isclose(
        r1 + r2,
        binary.parameters.separation,
        rel_tol=1e-12,
    )

    assert math.isclose(
        binary.parameters.mass_1 * r1,
        binary.parameters.mass_2 * r2,
        rel_tol=1e-12,
    )

    assert frequency_geometric_to_hz(0.0) == 0.0
    assert frequency_geometric_to_hz(-1.0) < 0.0
    assert frequency_geometric_to_hz(1.0) > 0.0

    print("orbital_dynamics.py : tests élémentaires réussis.")


if __name__ == "__main__":
    self_test()
