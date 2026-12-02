
"""
Signal attenuation models for optical and electromagnetic propagation.

This module separates several idealized attenuation mechanisms:

1. Geometric spreading:
       P(r) / P_ref = (r_ref / r)^2

2. Exponential medium attenuation:
       T = exp(-alpha * distance)

3. Power attenuation in decibels:
       L_dB = 10 log10(P_out / P_in)

4. Amplitude attenuation in decibels:
       L_dB = 20 log10(A_out / A_in)

The module combines geometric spreading and exponential attenuation
without treating them as interchangeable physical effects.

Conventions
-----------
- Distances are expressed in metres.
- Attenuation coefficient alpha is expressed in inverse metres.
- Power ratios are dimensionless.
- Negative decibel values represent attenuation.

Scope and limitations
---------------------
These models are baseline approximations. They do not include
frequency-dependent absorption, scattering phase functions, diffraction,
interference, gravitational lensing, or curved-spacetime propagation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


class SignalAttenuationError(ValueError):
    """Raised when attenuation parameters are physically invalid."""


def _positive_finite(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result) or result <= 0.0:
        raise SignalAttenuationError(
            f"{name} must be finite and strictly positive."
        )

    return result


def _nonnegative_finite(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result) or result < 0.0:
        raise SignalAttenuationError(
            f"{name} must be finite and non-negative."
        )

    return result


def _unit_interval(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise SignalAttenuationError(
            f"{name} must lie in [0, 1]."
        )

    return result


@dataclass(frozen=True, slots=True)
class AttenuationResult:
    """Summary of a signal attenuation calculation."""

    input_power: float
    output_power: float
    geometric_factor: float
    medium_transmission: float
    total_power_ratio: float
    attenuation_db: float

    @property
    def power_lost(self) -> float:
        """Absolute power difference between input and output."""

        return float(self.input_power - self.output_power)

    @property
    def retained_fraction(self) -> float:
        """Fraction of input power retained at the receiver."""

        return self.total_power_ratio


def geometric_power_factor(
    reference_distance: float,
    distance: float,
) -> float:
    """
    Return inverse-square power scaling relative to a reference distance.

    This relation assumes isotropic radiation in flat three-dimensional
    space, with no focusing, absorption, or scattering.
    """

    reference = _positive_finite(
        reference_distance,
        "Reference distance",
    )

    current = _positive_finite(distance, "Distance")

    return float((reference / current) ** 2)


def exponential_transmission(
    distance: float,
    attenuation_coefficient: float,
) -> float:
    """Return Beer-Lambert transmission exp(-alpha * distance)."""

    d = _nonnegative_finite(distance, "Distance")
    alpha = _nonnegative_finite(
        attenuation_coefficient,
        "Attenuation coefficient",
    )

    exponent = -alpha * d

    if exponent < -745.0:
        return 0.0

    return float(math.exp(exponent))


def power_ratio_to_db(
    power_ratio: float,
    *,
    zero_floor_db: float | None = None,
) -> float:
    """
    Convert a positive power ratio to decibels.

    If power_ratio is zero, return negative infinity unless a finite
    zero_floor_db is explicitly supplied.
    """

    ratio = _nonnegative_finite(power_ratio, "Power ratio")

    if ratio == 0.0:
        if zero_floor_db is None:
            return float("-inf")

        floor = float(zero_floor_db)

        if not np.isfinite(floor):
            raise SignalAttenuationError(
                "Zero floor must be finite."
            )

        return floor

    return float(10.0 * math.log10(ratio))


def amplitude_ratio_to_db(
    amplitude_ratio: float,
) -> float:
    """
    Convert an amplitude ratio to decibels.

    This assumes power is proportional to amplitude squared under
    unchanged impedance and normalization conventions.
    """

    ratio = _nonnegative_finite(
        amplitude_ratio,
        "Amplitude ratio",
    )

    if ratio == 0.0:
        return float("-inf")

    return float(20.0 * math.log10(ratio))


def apply_attenuation(
    input_power: float,
    reference_distance: float,
    distance: float,
    attenuation_coefficient: float,
    *,
    additional_efficiency: float = 1.0,
) -> AttenuationResult:
    """
    Apply geometric spreading, medium attenuation, and efficiency.

    The input power is interpreted as the power at reference_distance.
    The output is the power predicted at distance.
    """

    power = _positive_finite(input_power, "Input power")

    geometric = geometric_power_factor(
        reference_distance,
        distance,
    )

    transmission = exponential_transmission(
        distance,
        attenuation_coefficient,
    )

    efficiency = _unit_interval(
        additional_efficiency,
        "Additional efficiency",
    )

    total_ratio = geometric * transmission * efficiency
    output = power * total_ratio

    attenuation_db = power_ratio_to_db(total_ratio)

    return AttenuationResult(
        input_power=float(power),
        output_power=float(output),
        geometric_factor=float(geometric),
        medium_transmission=float(transmission),
        total_power_ratio=float(total_ratio),
        attenuation_db=float(attenuation_db),
    )


def _run_self_tests() -> None:
    """Run analytical consistency checks."""

    # No attenuation at the reference distance.
    result = apply_attenuation(
        input_power=2.0,
        reference_distance=100.0,
        distance=100.0,
        attenuation_coefficient=0.0,
    )

    assert np.isclose(result.output_power, 2.0)
    assert np.isclose(result.total_power_ratio, 1.0)
    assert np.isclose(result.attenuation_db, 0.0)

    # Inverse-square scaling: doubling distance reduces power by four.
    geometric = geometric_power_factor(
        reference_distance=100.0,
        distance=200.0,
    )

    assert np.isclose(geometric, 0.25)

    # Beer-Lambert attenuation must decrease with distance.
    near = exponential_transmission(10.0, 0.01)
    far = exponential_transmission(100.0, 0.01)

    assert 0.0 < far < near < 1.0

    # A zero efficiency blocks the signal.
    blocked = apply_attenuation(
        input_power=1.0,
        reference_distance=10.0,
        distance=10.0,
        attenuation_coefficient=0.0,
        additional_efficiency=0.0,
    )

    assert blocked.output_power == 0.0
    assert blocked.attenuation_db == float("-inf")

    # Power and amplitude decibel conventions agree for squared amplitude.
    amplitude_ratio = 0.5
    power_ratio = amplitude_ratio**2

    assert np.isclose(
        amplitude_ratio_to_db(amplitude_ratio),
        power_ratio_to_db(power_ratio),
    )

    # Invalid values must be rejected.
    invalid_calls = (
        lambda: geometric_power_factor(0.0, 10.0),
        lambda: geometric_power_factor(10.0, -1.0),
        lambda: exponential_transmission(-1.0, 0.1),
        lambda: exponential_transmission(1.0, -0.1),
        lambda: power_ratio_to_db(-0.5),
        lambda: amplitude_ratio_to_db(-0.5),
    )

    for call in invalid_calls:
        try:
            call()
        except SignalAttenuationError:
            pass
        else:
            raise AssertionError("Invalid attenuation input was accepted.")


if __name__ == "__main__":
    _run_self_tests()
    print("signal_attenuation.py: self-tests passed.")
