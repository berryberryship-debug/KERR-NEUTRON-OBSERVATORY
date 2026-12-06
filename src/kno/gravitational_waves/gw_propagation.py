"""
Gravitational-wave propagation utilities.

Scope
-----
Elementary propagation relations in the geometric-optics / far-zone
approximation.

Implemented:
- flat-spacetime propagation time;
- inverse-distance strain scaling;
- cosmological frequency redshift;
- cosmological period redshift;
- strain scaling using a supplied luminosity distance;
- a propagation record connecting source and observer quantities.

Not implemented:
- perturbation equations on Kerr spacetime;
- wave scattering by a black hole;
- curvature-induced tails;
- gravitational lensing;
- polarization transport in curved spacetime;
- numerical solutions of the Teukolsky equation.

Units
-----
Geometrized units: G = c = 1.
Distances and times use the same length unit.
Frequencies use the inverse of that unit.
Strain is dimensionless.

Conventions
-----------
For cosmological redshift z >= 0:

    f_observed = f_emitted / (1 + z)
    T_observed = T_emitted * (1 + z)

For far-zone propagation:

    h_target = h_reference * D_reference / D_target

The inverse-distance relation is an amplitude scaling, not a complete
model of propagation through curved or inhomogeneous spacetime.

The supplied emitted_strain in GWPropagationParameters is interpreted
as a reference amplitude at one geometrized distance unit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


def _finite_real(name: str, value: Real) -> float:
    """Validate a finite real scalar and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


@dataclass(frozen=True)
class GWPropagationParameters:
    """Input quantities for an elementary propagation calculation."""

    source_distance: float
    emitted_frequency: float
    emitted_strain: float
    redshift: float = 0.0

    def validate(self) -> None:
        distance = _finite_real("source_distance", self.source_distance)
        frequency = _finite_real("emitted_frequency", self.emitted_frequency)
        strain = _finite_real("emitted_strain", self.emitted_strain)
        redshift = _finite_real("redshift", self.redshift)

        if distance < 0.0:
            raise ValueError("source_distance must be non-negative.")

        if frequency <= 0.0:
            raise ValueError("emitted_frequency must be positive.")

        if strain < 0.0:
            raise ValueError("emitted_strain must be non-negative.")

        if redshift < 0.0:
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
    distance = _finite_real("distance", distance)

    if distance < 0.0:
        raise ValueError("distance must be non-negative.")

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
    reference_strain = _finite_real(
        "reference_strain", reference_strain
    )
    reference_distance = _finite_real(
        "reference_distance", reference_distance
    )
    target_distance = _finite_real(
        "target_distance", target_distance
    )

    if reference_strain < 0.0:
        raise ValueError("reference_strain must be non-negative.")

    if reference_distance <= 0.0 or target_distance <= 0.0:
        raise ValueError("Both distances must be positive.")

    result = reference_strain * reference_distance / target_distance

    if not math.isfinite(result):
        raise ValueError("The rescaled strain is not finite.")

    return result


def cosmological_frequency_redshift(
    emitted_frequency: float,
    redshift: float,
) -> float:
    """Return observed frequency: f_obs = f_emit / (1 + z)."""
    emitted_frequency = _finite_real(
        "emitted_frequency", emitted_frequency
    )
    redshift = _finite_real("redshift", redshift)

    if emitted_frequency <= 0.0:
        raise ValueError("emitted_frequency must be positive.")

    if redshift < 0.0:
        raise ValueError("redshift must be non-negative.")

    result = emitted_frequency / (1.0 + redshift)

    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("The observed frequency is outside the finite range.")

    return result


def cosmological_period_redshift(
    emitted_period: float,
    redshift: float,
) -> float:
    """Return observed period: T_obs = T_emit * (1 + z)."""
    emitted_period = _finite_real("emitted_period", emitted_period)
    redshift = _finite_real("redshift", redshift)

    if emitted_period <= 0.0:
        raise ValueError("emitted_period must be positive.")

    if redshift < 0.0:
        raise ValueError("redshift must be non-negative.")

    result = emitted_period * (1.0 + redshift)

    if not math.isfinite(result):
        raise ValueError("The observed period is not finite.")

    return result


def cosmological_strain_from_luminosity_distance(
    emitted_amplitude_scale: float,
    source_reference_distance: float,
    luminosity_distance: float,
) -> float:
    """
    Rescale an amplitude using a supplied luminosity distance.

        h_obs = h_ref * D_ref / D_L

    This function does not calculate luminosity distance from a
    cosmological model. It only applies the supplied distance scaling.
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
    Evaluate elementary propagation quantities.

    emitted_strain is interpreted as a reference amplitude at one
    geometrized distance unit. source_distance is the propagation
    distance in the same units.

    This convention does not replace a physical source-to-observer
    luminosity-distance model.
    """
    if not isinstance(parameters, GWPropagationParameters):
        raise TypeError(
            "parameters must be a GWPropagationParameters instance."
        )

    parameters.validate()

    distance = float(parameters.source_distance)
    emitted_frequency = float(parameters.emitted_frequency)
    emitted_strain = float(parameters.emitted_strain)
    redshift = float(parameters.redshift)

    if distance <= 0.0:
        raise ValueError(
            "source_distance must be positive to evaluate far-zone strain."
        )

    observed_frequency = cosmological_frequency_redshift(
        emitted_frequency,
        redshift,
    )

    observed_period = 1.0 / observed_frequency

    if not math.isfinite(observed_period):
        raise ValueError("The observed period is not finite.")

    observed_strain = inverse_distance_strain(
        emitted_strain,
        1.0,
        distance,
    )

    frequency_ratio = observed_frequency / emitted_frequency

    strain_ratio = (
        observed_strain / emitted_strain
        if emitted_strain > 0.0
        else 0.0
    )

    values = (
        distance,
        observed_frequency,
        observed_period,
        observed_strain,
        frequency_ratio,
        strain_ratio,
    )

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Propagation produced a non-finite result.")

    return GWPropagationResult(
        propagation_time=flat_spacetime_propagation_time(distance),
        observed_frequency=observed_frequency,
        observed_period=observed_period,
        observed_strain=observed_strain,
        frequency_ratio=frequency_ratio,
        strain_ratio=strain_ratio,
    )


def self_test() -> None:
    """Algebraic, numerical, and validation consistency checks."""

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
        result.propagation_time, 100.0, rel_tol=1e-12
    )
    assert math.isclose(
        result.observed_frequency, 50.0, rel_tol=1e-12
    )
    assert math.isclose(
        result.observed_period, 0.02, rel_tol=1e-12
    )
    assert math.isclose(
        result.observed_strain, 1e-5, rel_tol=1e-12
    )
    assert math.isclose(
        result.frequency_ratio, 0.5, rel_tol=1e-12
    )
    assert math.isclose(
        result.strain_ratio, 0.01, rel_tol=1e-12
    )

    # Zero emitted strain is valid and must remain zero.
    zero_strain = evaluate_propagation(
        GWPropagationParameters(
            source_distance=10.0,
            emitted_frequency=20.0,
            emitted_strain=0.0,
            redshift=0.0,
        )
    )
    assert zero_strain.observed_strain == 0.0
    assert zero_strain.strain_ratio == 0.0

    # Luminosity-distance scaling uses the same inverse-distance law.
    luminosity_scaled = cosmological_strain_from_luminosity_distance(
        emitted_amplitude_scale=4e-3,
        source_reference_distance=10.0,
        luminosity_distance=40.0,
    )
    assert math.isclose(
        luminosity_scaled, 1e-3, rel_tol=1e-12
    )

    invalid_cases = (
        lambda: flat_spacetime_propagation_time(-1.0),
        lambda: flat_spacetime_propagation_time(float("nan")),
        lambda: inverse_distance_strain(1.0, 0.0, 2.0),
        lambda: inverse_distance_strain(-1.0, 1.0, 2.0),
        lambda: cosmological_frequency_redshift(0.0, 1.0),
        lambda: cosmological_frequency_redshift(10.0, -1.0),
        lambda: cosmological_period_redshift(-1.0, 1.0),
        lambda: cosmological_period_redshift(1.0, float("inf")),
        lambda: evaluate_propagation(
            GWPropagationParameters(0.0, 10.0, 1e-3, 0.0)
        ),
        lambda: evaluate_propagation(
            GWPropagationParameters(10.0, 10.0, 1e-3, -0.1)
        ),
        lambda: evaluate_propagation(
            GWPropagationParameters(10.0, 10.0, 1e-3, 0.0)
        ).__class__ if False else _finite_real("test", True),
    )

    for operation in invalid_cases:
        try:
            operation()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("An invalid input was not rejected.")


if __name__ == "__main__":
    self_test()
    print("gw_propagation.py: self-tests passed.")
