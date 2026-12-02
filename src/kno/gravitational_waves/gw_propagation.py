
"""
Gravitational-wave propagation utilities.

Scope
-----
This module provides elementary propagation relations for gravitational
waves in the geometric-optics / far-zone approximation.

Implemented:
- flat-spacetime propagation time;
- inverse-distance amplitude scaling;
- cosmological frequency redshift;
- cosmological strain-amplitude scaling under a supplied luminosity
  distance;
- a simple propagation record connecting source and observer quantities.

Not implemented:
- perturbation equations on Kerr spacetime;
- wave scattering by a black hole;
- curvature-induced tails;
- gravitational lensing;
- polarization transport in a curved spacetime;
- numerical solutions of the Teukolsky equation.

Units
-----
Geometrized units: G = c = 1.

Distances and times use the same length unit.
Frequencies use the inverse of that unit.
Strain is dimensionless.

Conventions
-----------
For cosmological redshift z:

    f_observed = f_emitted / (1 + z)

For a wave in the far zone:

    h proportional to 1 / D_L

where D_L is luminosity distance.

The inverse-distance scaling is not a complete model of propagation
through a curved or inhomogeneous spacetime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GWPropagationParameters:
    """Input quantities for an elementary propagation calculation."""

    source_distance: float
    emitted_frequency: float
    emitted_strain: float
    redshift: float = 0.0

    def validate(self) -> None:
        values = {
            "source_distance": self.source_distance,
            "emitted_frequency": self.emitted_frequency,
            "emitted_strain": self.emitted_strain,
            "redshift": self.redshift,
        }

        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.source_distance < 0.0:
            raise ValueError("source_distance must be non-negative.")

        if self.emitted_frequency <= 0.0:
            raise ValueError("emitted_frequency must be positive.")

        if self.emitted_strain < 0.0:
            raise ValueError("emitted_strain must be non-negative.")

        if self.redshift < 0.0:
            raise ValueError(
                "This elementary cosmological model assumes redshift >= 0."
            )


@dataclass(frozen=True)
class GWPropagationResult:
    """Derived propagation quantities."""

    propagation_time: float
    observed_frequency: float
    observed_period: float
    observed_strain: float
    frequency_ratio: float
    strain_ratio: float


def flat_spacetime_propagation_time(distance: float) -> float:
    """
    Return propagation time in geometrized units, where c = 1.

    This is a flat-spacetime travel-time relation, not a Shapiro-delay
    calculation.
    """

    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("distance must be finite and non-negative.")

    return distance


def inverse_distance_strain(
    reference_strain: float,
    reference_distance: float,
    target_distance: float,
) -> float:
    """
    Rescale strain using the far-zone inverse-distance relation.

        h_target = h_reference * D_reference / D_target

    Both distances must be strictly positive.
    """

    values = (
        reference_strain,
        reference_distance,
        target_distance,
    )

    if not all(math.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite.")

    if reference_strain < 0.0:
        raise ValueError("reference_strain must be non-negative.")

    if reference_distance <= 0.0 or target_distance <= 0.0:
        raise ValueError("Both distances must be positive.")

    return reference_strain * reference_distance / target_distance


def cosmological_frequency_redshift(
    emitted_frequency: float,
    redshift: float,
) -> float:
    """Return observed frequency f_obs = f_emit / (1 + z)."""

    if not math.isfinite(emitted_frequency) or emitted_frequency <= 0.0:
        raise ValueError("emitted_frequency must be finite and positive.")

    if not math.isfinite(redshift) or redshift < 0.0:
        raise ValueError("redshift must be finite and non-negative.")

    return emitted_frequency / (1.0 + redshift)


def cosmological_period_redshift(
    emitted_period: float,
    redshift: float,
) -> float:
    """Return observed period T_obs = T_emit * (1 + z)."""

    if not math.isfinite(emitted_period) or emitted_period <= 0.0:
        raise ValueError("emitted_period must be finite and positive.")

    if not math.isfinite(redshift) or redshift < 0.0:
        raise ValueError("redshift must be finite and non-negative.")

    return emitted_period * (1.0 + redshift)


def cosmological_strain_from_luminosity_distance(
    emitted_amplitude_scale: float,
    source_reference_distance: float,
    luminosity_distance: float,
) -> float:
    """
    Rescale an amplitude using a supplied luminosity distance.

        h_obs = h_ref * D_ref / D_L

    This function does not calculate D_L from a cosmological model.
    It only applies the supplied distance scaling.
    """

    return inverse_distance_strain(
        emitted_amplitude_scale,
        source_reference_distance,
        luminosity_distance,
    )


def evaluate_propagation(
    parameters: GWPropagationParameters,
) -> GWPropagationResult:
    """
    Evaluate the elementary propagation quantities.

    The strain is rescaled from a reference distance of one unit to the
    supplied source_distance. This convention is explicit but does not
    replace a physical source-to-observer luminosity-distance model.
    """

    parameters.validate()

    observed_frequency = cosmological_frequency_redshift(
        parameters.emitted_frequency,
        parameters.redshift,
    )

    observed_period = 1.0 / observed_frequency

    # The supplied emitted_strain is interpreted as a reference amplitude
    # at one geometrized distance unit.
    if parameters.source_distance == 0.0:
        raise ValueError(
            "source_distance must be positive to evaluate far-zone strain."
        )

    observed_strain = (
        parameters.emitted_strain / parameters.source_distance
    )

    return GWPropagationResult(
        propagation_time=flat_spacetime_propagation_time(
            parameters.source_distance
        ),
        observed_frequency=observed_frequency,
        observed_period=observed_period,
        observed_strain=observed_strain,
        frequency_ratio=(
            observed_frequency / parameters.emitted_frequency
        ),
        strain_ratio=(
            observed_strain / parameters.emitted_strain
            if parameters.emitted_strain > 0.0
            else 0.0
        ),
    )


def self_test() -> None:
    """Basic algebraic and numerical consistency checks."""

    assert flat_spacetime_propagation_time(10.0) == 10.0

    scaled = inverse_distance_strain(
        reference_strain=2.0,
        reference_distance=10.0,
        target_distance=20.0,
    )

    assert math.isclose(scaled, 1.0, rel_tol=1e-12)

    observed = cosmological_frequency_redshift(
        emitted_frequency=100.0,
        redshift=1.0,
    )

    assert math.isclose(observed, 50.0, rel_tol=1e-12)

    period = cosmological_period_redshift(
        emitted_period=0.01,
        redshift=1.0,
    )

    assert math.isclose(period, 0.02, rel_tol=1e-12)

    parameters = GWPropagationParameters(
        source_distance=100.0,
        emitted_frequency=100.0,
        emitted_strain=1e-3,
        redshift=1.0,
    )

    result = evaluate_propagation(parameters)

    assert math.isclose(
        result.observed_frequency,
        50.0,
        rel_tol=1e-12,
    )

    assert math.isclose(
        result.observed_period,
        0.02,
        rel_tol=1e-12,
    )

    assert math.isclose(
        result.observed_strain,
        1e-5,
        rel_tol=1e-12,
    )

    assert math.isclose(
        result.frequency_ratio,
        0.5,
        rel_tol=1e-12,
    )


if __name__ == "__main__":
    self_test()
    print("gw_propagation.py: self-test completed.")
