
"""
Leading-order tidal phase correction for compact-binary waveforms.

Physical scope
--------------
This module implements the leading adiabatic tidal correction to the
frequency-domain gravitational-wave phase of a quasi-circular binary.

It provides:
- dimensionless tidal deformability from compactness and Love number;
- effective binary tidal deformability;
- leading-order tidal phase correction;
- a corrected frequency-domain phase relative to the point-particle
  Newtonian contribution.

Conventions
-----------
Geometrized units: G = c = 1.

The component masses are expressed in the same units.
The tidal deformabilities Lambda_1 and Lambda_2 are dimensionless.

The dominant tidal phase correction is:

    delta_psi_tidal =
        -(117 / 256 eta) * Lambda_tilde * v^5

where:

    v = (pi M f)^(1/3)

and f is the dominant gravitational-wave frequency.

This is the leading adiabatic tidal contribution, conventionally
identified as a relative 5PN correction to the point-particle phase.

Limitations
-----------
- Quasi-circular inspiral.
- Adiabatic quadrupolar tidal response.
- Leading tidal phase term only.
- No dynamical tides or resonances.
- No spin-induced quadrupole corrections.
- No higher-order tidal terms.
- No merger or post-merger waveform.
- No equation-of-state solver.

The phase convention is the stationary-phase frequency-domain convention.
It must not be confused with the time-domain phase convention in
waveform.py without checking the Fourier-transform sign convention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TidalPhaseParameters:
    """Binary parameters for the leading tidal phase model."""

    mass_1: float
    mass_2: float
    lambda_1: float
    lambda_2: float

    def validate(self) -> None:
        values = {
            "mass_1": self.mass_1,
            "mass_2": self.mass_2,
            "lambda_1": self.lambda_1,
            "lambda_2": self.lambda_2,
        }

        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.mass_1 <= 0.0 or self.mass_2 <= 0.0:
            raise ValueError("Component masses must be positive.")

        if self.lambda_1 < 0.0 or self.lambda_2 < 0.0:
            raise ValueError("Tidal deformabilities must be non-negative.")


@dataclass(frozen=True)
class TidalPhaseResult:
    """Leading-order tidal phase quantities at one GW frequency."""

    frequency: float
    total_mass: float
    symmetric_mass_ratio: float
    velocity_parameter: float
    effective_lambda: float
    tidal_phase_correction: float


def dimensionless_tidal_deformability(
    compactness: float,
    love_number_k2: float,
) -> float:
    """
    Compute dimensionless quadrupolar tidal deformability:

        Lambda = (2/3) k2 / C^5

    where C = M/R is the stellar compactness.

    The Love number must be supplied by an external stellar-structure
    calculation or a justified equation-of-state model.
    """

    if not math.isfinite(compactness) or compactness <= 0.0:
        raise ValueError("compactness must be finite and positive.")

    if not math.isfinite(love_number_k2) or love_number_k2 < 0.0:
        raise ValueError("love_number_k2 must be finite and non-negative.")

    return (2.0 / 3.0) * love_number_k2 / compactness**5


def effective_tidal_deformability(
    parameters: TidalPhaseParameters,
) -> float:
    """
    Compute the binary effective tidal deformability:

        Lambda_tilde = (16/13) *
            [(m1 + 12 m2) m1^4 Lambda1
             + (m2 + 12 m1) m2^4 Lambda2] / (m1 + m2)^5
    """

    parameters.validate()

    m1 = parameters.mass_1
    m2 = parameters.mass_2
    l1 = parameters.lambda_1
    l2 = parameters.lambda_2

    total = m1 + m2

    numerator = (
        (m1 + 12.0 * m2) * m1**4 * l1
        + (m2 + 12.0 * m1) * m2**4 * l2
    )

    return (16.0 / 13.0) * numerator / total**5


def velocity_parameter(
    frequency: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Return v = (pi M f)^(1/3).

    f is the dominant gravitational-wave frequency, not orbital
    frequency.
    """

    values = (frequency, mass_1, mass_2)

    if not all(math.isfinite(value) for value in values):
        raise ValueError("All inputs must be finite.")

    if frequency <= 0.0 or mass_1 <= 0.0 or mass_2 <= 0.0:
        raise ValueError("Frequency and masses must be positive.")

    total = mass_1 + mass_2

    return (math.pi * total * frequency) ** (1.0 / 3.0)


def leading_tidal_phase_correction(
    frequency: float,
    parameters: TidalPhaseParameters,
) -> float:
    """
    Return the leading frequency-domain tidal phase correction:

        delta_psi_tidal = -(117 / 256 eta) Lambda_tilde v^5

    This is the leading adiabatic quadrupolar tidal term in the
    stationary-phase approximation.
    """

    parameters.validate()

    total = parameters.mass_1 + parameters.mass_2

    eta = (
        parameters.mass_1
        * parameters.mass_2
        / total**2
    )

    v = velocity_parameter(
        frequency,
        parameters.mass_1,
        parameters.mass_2,
    )

    lambda_tilde = effective_tidal_deformability(parameters)

    return (
        -(117.0 / (256.0 * eta))
        * lambda_tilde
        * v**5
    )


def evaluate_tidal_phase(
    frequency: float,
    parameters: TidalPhaseParameters,
) -> TidalPhaseResult:
    """Evaluate all leading-order tidal phase quantities."""

    parameters.validate()

    total = parameters.mass_1 + parameters.mass_2

    eta = (
        parameters.mass_1
        * parameters.mass_2
        / total**2
    )

    v = velocity_parameter(
        frequency,
        parameters.mass_1,
        parameters.mass_2,
    )

    lambda_tilde = effective_tidal_deformability(parameters)

    correction = (
        -(117.0 / (256.0 * eta))
        * lambda_tilde
        * v**5
    )

    return TidalPhaseResult(
        frequency=frequency,
        total_mass=total,
        symmetric_mass_ratio=eta,
        velocity_parameter=v,
        effective_lambda=lambda_tilde,
        tidal_phase_correction=correction,
    )


def corrected_frequency_domain_phase(
    point_particle_phase: float,
    frequency: float,
    parameters: TidalPhaseParameters,
) -> float:
    """
    Add the leading tidal correction to a supplied point-particle phase.

    The point-particle phase must use the same frequency-domain
    stationary-phase convention.
    """

    if not math.isfinite(point_particle_phase):
        raise ValueError("point_particle_phase must be finite.")

    correction = leading_tidal_phase_correction(
        frequency,
        parameters,
    )

    return point_particle_phase + correction


def self_test() -> None:
    """Basic algebraic and numerical consistency checks."""

    # Zero Love number gives zero tidal deformability.
    assert dimensionless_tidal_deformability(
        compactness=0.17,
        love_number_k2=0.0,
    ) == 0.0

    # Deformability must decrease with increasing compactness
    # when the Love number is held fixed.
    lambda_less_compact = dimensionless_tidal_deformability(
        compactness=0.15,
        love_number_k2=0.1,
    )

    lambda_more_compact = dimensionless_tidal_deformability(
        compactness=0.20,
        love_number_k2=0.1,
    )

    assert lambda_less_compact > lambda_more_compact

    parameters = TidalPhaseParameters(
        mass_1=1.4,
        mass_2=1.4,
        lambda_1=400.0,
        lambda_2=400.0,
    )

    lambda_tilde = effective_tidal_deformability(parameters)

    assert math.isclose(lambda_tilde, 400.0, rel_tol=1e-12)

    correction = leading_tidal_phase_correction(
        frequency=0.01,
        parameters=parameters,
    )

    assert correction < 0.0

    zero_tides = TidalPhaseParameters(
        mass_1=1.4,
        mass_2=1.4,
        lambda_1=0.0,
        lambda_2=0.0,
    )

    assert leading_tidal_phase_correction(
        frequency=0.01,
        parameters=zero_tides,
    ) == 0.0

    result = evaluate_tidal_phase(
        frequency=0.01,
        parameters=parameters,
    )

    assert result.total_mass == 2.8
    assert result.symmetric_mass_ratio == 0.25
    assert result.effective_lambda == 400.0
    assert result.tidal_phase_correction < 0.0

    point_phase = 100.0

    corrected = corrected_frequency_domain_phase(
        point_particle_phase=point_phase,
        frequency=0.01,
        parameters=parameters,
    )

    assert corrected < point_phase


if __name__ == "__main__":
    self_test()
    print("tidal_phase.py: self-test completed.")
