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
Ce module constitue une approximation newtonienne.
Il ne décrit pas :
    - la précession relativiste ;
    - les corrections post-newtoniennes ;
    - la dynamique proche de l'ISCO ;
    - la déformation relativiste de l'étoile ;
    - la fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class OrbitalDynamicsError(ValueError):
    """Erreur de paramètres orbitaux."""


@dataclass(frozen=True)
class BinaryParameters:
    """
    Paramètres d'un système binaire circulaire.

    mass_1, mass_2 :
        Masses en unités géométriques.

    separation :
        Distance entre les centres de masse,
        en unités géométriques.

    eccentricity :
        Excentricité orbitale.
        Le modèle énergétique présenté ici suppose e = 0.
    """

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

        if not all(math.isfinite(value) for value in values):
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
    """
    Grandeurs orbitales d'un système binaire newtonien.
    """

    parameters: BinaryParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def total_mass(self) -> float:
        return (
            self.parameters.mass_1
            + self.parameters.mass_2
        )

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
        return (
            self.parameters.mass_2
            / self.parameters.mass_1
        )

    @property
    def orbital_angular_frequency(self) -> float:
        """
        Fréquence angulaire képlérienne :

            Omega² = M/a³

        Pour une orbite circulaire newtonienne.
        """
        return math.sqrt(
            self.total_mass
            / self.parameters.separation**3
        )

    @property
    def orbital_frequency(self) -> float:
        """Fréquence orbitale en cycles par unité de temps."""
        return self.orbital_angular_frequency / (2.0 * math.pi)

    @property
    def gravitational_wave_frequency(self) -> float:
        """
        Fréquence dominante quadrupolaire :

            f_GW = 2 f_orbit
        """
        return 2.0 * self.orbital_frequency

    @property
    def relative_orbital_velocity(self) -> float:
        """
        Vitesse relative caractéristique :

            v = sqrt(M/a)
        """
        return math.sqrt(
            self.total_mass / self.parameters.separation
        )

    @property
    def orbital_period(self) -> float:
        return (
            2.0 * math.pi
            / self.orbital_angular_frequency
        )

    @property
    def newtonian_binding_energy(self) -> float:
        """
        Énergie orbitale d'une orbite circulaire :

            E = -m1*m2/(2a)
        """
        return -(
            self.parameters.mass_1
            * self.parameters.mass_2
        ) / (
            2.0 * self.parameters.separation
        )

    @property
    def orbital_angular_momentum(self) -> float:
        """
        Moment cinétique orbital :

            L = mu sqrt(M a)
        """
        return (
            self.reduced_mass
            * math.sqrt(
                self.total_mass
                * self.parameters.separation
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

    def centre_of_mass_positions(
        self,
    ) -> tuple[float, float]:
        """
        Distances des deux corps au barycentre :

            r1 = a m2/M
            r2 = a m1/M

        Retourne (r1, r2).
        """
        a = self.parameters.separation
        m1 = self.parameters.mass_1
        m2 = self.parameters.mass_2
        total = self.total_mass

        return (
            a * m2 / total,
            a * m1 / total,
        )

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
    Conversion M_solaire -> kilomètres géométriques.

    G M_solaire / c² ≈ 1.4766 km.
    """
    if not math.isfinite(mass_solar) or mass_solar <= 0.0:
        raise OrbitalDynamicsError(
            "La masse solaire doit être positive et finie."
        )

    G = 6.67430e-11
    c = 299792458.0
    solar_mass_kg = 1.98847e30

    return (
        G * mass_solar * solar_mass_kg
        / c**2 / 1000.0
    )


def frequency_geometric_to_hz(
    frequency_geo: float,
) -> float:
    """
    Convertit une fréquence géométrique km^-1 en Hz.

    En unités géométriques :
        fréquence physique = fréquence_geo * c

    La conversion km^-1 -> m^-1 introduit un facteur 1000.
    """
    if not math.isfinite(frequency_geo):
        raise OrbitalDynamicsError(
            "La fréquence doit être finie."
        )

    c = 299792458.0

    return frequency_geo * c / 1000.0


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
    """
    Tests analytiques élémentaires.
    """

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

    assert binary.gravitational_wave_frequency == (
        2.0 * binary.orbital_frequency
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

    print("orbital_dynamics.py : tests élémentaires réussis.")


if __name__ == "__main__":
    self_test()
