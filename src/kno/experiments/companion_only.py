"""
Neutron-star companion baseline experiment for
KERR_NEUTRON_OBSERVATORY.

This module defines a controlled experiment containing a Kerr
black hole and a neutron-star companion.

The purpose is to establish a minimal binary-companion scenario
before introducing gravitational-wave propagation, quantum
channels, or coupled reconstruction.

The experiment computes only derived quantities that follow
directly from the supplied component parameters and the
Newtonian circular-orbit relations used by the KNO baseline.

It does not constitute a relativistic binary evolution model.

Implemented quantities
----------------------
- component masses;
- black-hole spin parameter;
- mass ratio;
- total mass;
- symmetric mass ratio;
- binary separation;
- orbital angular frequency;
- gravitational-wave frequency;
- orbital period;
- barycentric distances;
- orbital speeds;
- compactness of the neutron star;
- Schwarzschild radius of the black hole;
- a basic tidal-strength scale.

Conventions
-----------
- Geometrized units: G = c = 1.
- Circular orbit.
- Separation is the coordinate distance between the two
  components in the Newtonian baseline.
- The black-hole spin does not modify the Newtonian orbital
  frequency in this baseline.
- The neutron-star compactness is C = M_NS / R_NS.
- The tidal-strength scale is M_BH / d^3.

These quantities are baseline observables, not a complete
relativistic description of a black-hole/neutron-star binary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

class CompanionExperimentError(ValueError):
    """Raised when companion-experiment parameters are invalid."""

@dataclass(frozen=True, slots=True)
class CompanionParameters:
    """Parameters defining the black-hole/neutron-star baseline."""

    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    separation: float
    dimensionless_spin: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.black_hole_mass,
            self.neutron_star_mass,
            self.neutron_star_radius,
            self.separation,
            self.dimensionless_spin,
        )

        if not all(
            math.isfinite(float(value))
            for value in values
        ):
            raise CompanionExperimentError(
                "All parameters must be finite."
            )

        if self.black_hole_mass <= 0.0:
            raise CompanionExperimentError(
                "Black-hole mass must be strictly positive."
            )

        if self.neutron_star_mass <= 0.0:
            raise CompanionExperimentError(
                "Neutron-star mass must be strictly positive."
            )

        if self.neutron_star_radius <= 0.0:
            raise CompanionExperimentError(
                "Neutron-star radius must be strictly positive."
            )

        if self.separation <= 0.0:
            raise CompanionExperimentError(
                "Binary separation must be strictly positive."
            )

        if abs(self.dimensionless_spin) > 1.0:
            raise CompanionExperimentError(
                "Dimensionless spin must belong to [-1, 1]."
            )

        if self.separation <= self.neutron_star_radius:
            raise CompanionExperimentError(
                "Binary separation must exceed the neutron-star radius."
            )

@dataclass(frozen=True, slots=True)
class CompanionExperimentResult:
    """Derived quantities for the companion baseline experiment."""

    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    separation: float
    dimensionless_spin: float
    total_mass: float
    mass_ratio: float
    symmetric_mass_ratio: float
    orbital_angular_frequency: float
    gravitational_wave_frequency: float
    orbital_period: float
    black_hole_barycentric_radius: float
    neutron_star_barycentric_radius: float
    black_hole_orbital_speed: float
    neutron_star_orbital_speed: float
    neutron_star_compactness: float
    black_hole_schwarzschild_radius: float
    tidal_strength_at_neutron_star: float

def total_mass(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return the total binary mass."""

    if (
        not math.isfinite(black_hole_mass)
        or not math.isfinite(neutron_star_mass)
        or black_hole_mass <= 0.0
        or neutron_star_mass <= 0.0
    ):
        raise CompanionExperimentError(
            "Component masses must be finite and strictly positive."
        )

    return black_hole_mass + neutron_star_mass

def mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return q = M_NS / M_BH."""

    if (
        not math.isfinite(black_hole_mass)
        or not math.isfinite(neutron_star_mass)
        or black_hole_mass <= 0.0
        or neutron_star_mass <= 0.0
    ):
        raise CompanionExperimentError(
            "Component masses must be finite and strictly positive."
        )

    return neutron_star_mass / black_hole_mass

def symmetric_mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """
    Return the symmetric mass ratio.

    eta = M_BH M_NS / (M_BH + M_NS)^2
    """

    total = total_mass(
        black_hole_mass,
        neutron_star_mass,
    )

    return (
        black_hole_mass
        * neutron_star_mass
        / total**2
    )

def orbital_angular_frequency(
    total_binary_mass: float,
    separation: float,
) -> float:
    """
    Return the Newtonian circular-orbit angular frequency.

    Omega = sqrt(M / d^3)
    """

    if (
        not math.isfinite(total_binary_mass)
        or not math.isfinite(separation)
        or total_binary_mass <= 0.0
        or separation <= 0.0
    ):
        raise CompanionExperimentError(
            "Total mass and separation must be finite and positive."
        )

    return math.sqrt(
        total_binary_mass / separation**3
    )

def gravitational_wave_frequency(
    orbital_frequency: float,
) -> float:
    """
    Return the dominant quadrupolar GW frequency.

    f_GW = Omega / pi

    because f_orb = Omega / (2 pi) and the dominant
    quadrupole harmonic has frequency 2 f_orb.
    """

    if (
        not math.isfinite(orbital_frequency)
        or orbital_frequency < 0.0
    ):
        raise CompanionExperimentError(
            "Orbital angular frequency must be finite and non-negative."
        )

    return orbital_frequency / math.pi

def orbital_period(
    angular_frequency: float,
) -> float:
    """Return the circular-orbit period P = 2 pi / Omega."""

    if (
        not math.isfinite(angular_frequency)
        or angular_frequency <= 0.0
    ):
        raise CompanionExperimentError(
            "Angular frequency must be finite and strictly positive."
        )

    return 2.0 * math.pi / angular_frequency

def barycentric_r
