"""
Gravitational-wave-only baseline experiment for
KERR_NEUTRON_OBSERVATORY.

This module defines an isolated gravitational-wave experiment
using a quasi-circular, leading-order quadrupole inspiral model.

The purpose is to provide a controlled GW observable layer before
introducing quantum channels or coupled multimodal reconstruction.

Implemented quantities
----------------------
- total mass;
- symmetric mass ratio;
- chirp mass;
- orbital separation;
- GW frequency;
- leading-order chirp rate;
- Newtonian inspiral rate;
- leading-order characteristic strain scale;
- accumulated phase from a frequency interval;
- time to coalescence in the leading-order model.

Conventions
-----------
- Geometrized units: G = c = 1.
- Circular, non-precessing binary.
- Leading quadrupole approximation.
- f_GW = Omega / pi.
- Chirp mass:
      Mc = eta^(3/5) M^(5/3)
- Leading-order frequency evolution:
      df/dt = (96/5) pi^(8/3) Mc^(5/3) f^(11/3)
- Newtonian separation evolution:
      da/dt = -(64/5) eta M^3 / a^3
- Leading-order strain scale:
      h ~ 4 Mc^(5/3) (pi f)^(2/3) / D

The strain expression is an amplitude scale. It is not a
detector-calibrated waveform and does not include antenna response,
inclination, polarization, higher harmonics, merger physics,
spin effects, tidal corrections, or cosmological propagation.

The accumulated phase quantity provided here is the orbital/GW
phase obtained by integrating the leading-order chirp relation.
It should not be confused with a stationary-phase-approximation
frequency-domain phase.

This module is a baseline experiment, not a complete waveform
inference pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class GWExperimentError(ValueError):
    """Raised when gravitational-wave experiment inputs are invalid."""


@dataclass(frozen=True, slots=True)
class GWExperimentParameters:
    """Parameters defining the GW-only baseline experiment."""

    black_hole_mass: float
    neutron_star_mass: float
    frequency: float
    distance: float
    separation: float | None = None

    def __post_init__(self) -> None:
        values = (
            self.black_hole_mass,
            self.neutron_star_mass,
            self.frequency,
            self.distance,
        )

        if not all(
            math.isfinite(float(value))
            for value in values
        ):
            raise GWExperimentError(
                "All numerical parameters must be finite."
            )

        if self.black_hole_mass <= 0.0:
            raise GWExperimentError(
                "Black-hole mass must be strictly positive."
            )

        if self.neutron_star_mass <= 0.0:
            raise GWExperimentError(
                "Neutron-star mass must be strictly positive."
            )

        if self.frequency <= 0.0:
            raise GWExperimentError(
                "GW frequency must be strictly positive."
            )

        if self.distance <= 0.0:
            raise GWExperimentError(
                "Source distance must be strictly positive."
            )

        if self.separation is not None:
            if not math.isfinite(float(self.separation)):
                raise GWExperimentError(
                    "Separation must be finite."
                )

            if self.separation <= 0.0:
                raise GWExperimentError(
                    "Separation must be strictly positive."
                )


@dataclass(frozen=True, slots=True)
class GWExperimentResult:
    """Derived observables for the GW-only baseline experiment."""

    black_hole_mass: float
    neutron_star_mass: float
    total_mass: float
    symmetric_mass_ratio: float
    chirp_mass: float
    frequency: float
    distance: float
    separation: float | None
    gravitational_wave_angular_frequency: float
    chirp_rate: float
    inspiral_rate: float | None
    strain_amplitude_scale: float
    time_to_coalescence: float | None


def total_mass(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return the total mass M = M_BH + M_NS."""

    if (
        not math.isfinite(black_hole_mass)
        or not math.isfinite(neutron_star_mass)
        or black_hole_mass <= 0.0
        or neutron_star_mass <= 0.0
    ):
        raise GWExperimentError(
            "Component masses must be finite and strictly positive."
        )

    return black_hole_mass + neutron_star_mass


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


def chirp_mass(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """
    Return the chirp mass.

    Mc = eta^(3/5) M
    """

    total = total_mass(
        black_hole_mass,
        neutron_star_mass,
    )

    eta = symmetric_mass_ratio(
        black_hole_mass,
        neutron_star_mass,
    )

    return eta**(3.0 / 5.0) * total


def gravitational_wave_angular_frequency(
    frequency: float,
) -> float:
    """Return omega_GW = 2 pi f_GW."""

    if not math.isfinite(frequency) or frequency <= 0.0:
        raise GWExperimentError(
            "GW frequency must be finite and strictly positive."
        )

    return 2.0 * math.pi * frequency


def chirp_rate(
    chirp_mass_value: float,
    frequency: float,
) -> float:
    """
    Return the leading-order GW frequency derivative.

    df/dt =
        (96/5) pi^(8/3) Mc^(5/3) f^(11/3)
    """

    if (
        not math.isfinite(chirp_mass_value)
        or chirp_mass_value <= 0.0
    ):
        raise GWExperimentError(
            "Chirp mass must be finite and strictly positive."
        )

    if not math.isfinite(frequency) or frequency <= 0.0:
        raise GWExperimentError(
            "Frequency must be finite and strictly positive."
        )

    return (
        96.0
        / 5.0
        * math.pi**(8.0 / 3.0)
        * chirp_mass_value**(5.0 / 3.0)
        * frequency**(11.0 / 3.0)
    )


def inspiral_rate(
    total_binary_mass: float,
    symmetric_eta: float,
    separation: float,
) -> float:
    """
    Return the leading-order Newtonian separation derivative.

    da/dt = -(64/5) eta M^3 / a^3
    """

    if (
        not math.isfinite
