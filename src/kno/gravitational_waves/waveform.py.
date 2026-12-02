
"""
Leading-order gravitational-wave waveform for a circular compact binary.

Physical model
--------------
This module implements the dominant quadrupole harmonic (twice the
orbital frequency) for a non-precessing circular binary.

It provides:
- chirp mass and symmetric mass ratio;
- leading-order GW frequency evolution;
- leading-order phase evolution;
- plus and cross polarizations;
- a sampled time-domain waveform.

Units
-----
Geometrized units: G = c = 1.

Mass, distance and time are expressed in compatible geometrized units.
The waveform strain is dimensionless.

The luminosity distance must use the same length unit as the masses.

Limitations
-----------
- Leading quadrupole approximation only.
- No post-Newtonian amplitude or phase corrections.
- No spin effects or precession.
- No eccentricity.
- No merger or ringdown.
- No detector response or antenna-pattern projection.
- No cosmological redshift correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WaveformParameters:
    """Physical and geometric parameters of the binary source."""

    mass_1: float
    mass_2: float
    luminosity_distance: float
    inclination: float = 0.0
    phase_reference: float = 0.0

    def validate(self) -> None:
        values = {
            "mass_1": self.mass_1,
            "mass_2": self.mass_2,
            "luminosity_distance": self.luminosity_distance,
            "inclination": self.inclination,
            "phase_reference": self.phase_reference,
        }

        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.mass_1 <= 0.0:
            raise ValueError("mass_1 must be positive.")

        if self.mass_2 <= 0.0:
            raise ValueError("mass_2 must be positive.")

        if self.luminosity_distance <= 0.0:
            raise ValueError("luminosity_distance must be positive.")

        if not 0.0 <= self.inclination <= math.pi:
            raise ValueError("inclination must lie in [0, pi].")


@dataclass(frozen=True)
class WaveformSample:
    """One time-domain sample of the two GW polarizations."""

    time: float
    frequency: float
    phase: float
    amplitude: float
    h_plus: float
    h_cross: float


def chirp_mass(mass_1: float, mass_2: float) -> float:
    """Return the chirp mass in geometrized units."""

    if (
        not math.isfinite(mass_1)
        or not math.isfinite(mass_2)
        or mass_1 <= 0.0
        or mass_2 <= 0.0
    ):
        raise ValueError("Component masses must be finite and positive.")

    total = mass_1 + mass_2
    eta = mass_1 * mass_2 / total**2

    return total * eta ** (3.0 / 5.0)


def frequency_at_time(
    frequency_reference: float,
    time: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Leading-order frequency evolution.

    If f_ref is the GW frequency at t=0:

        f(t)^(-8/3) =
            f_ref^(-8/3)
            - (8/3) C t

    with:

        C = (96/5) pi^(8/3) M_c^(5/3)

    The expression is valid only while the denominator remains positive.
    """

    values = (frequency_reference, time, mass_1, mass_2)

    if not all(math.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite.")

    if frequency_reference <= 0.0:
        raise ValueError("frequency_reference must be positive.")

    if time < 0.0:
        raise ValueError("time must be non-negative.")

    mc = chirp_mass(mass_1, mass_2)

    coefficient = (
        (96.0 / 5.0)
        * math.pi ** (8.0 / 3.0)
        * mc ** (5.0 / 3.0)
    )

    inverse_power = (
        frequency_reference ** (-8.0 / 3.0)
        - (8.0 / 3.0) * coefficient * time
    )

    if inverse_power <= 0.0:
        raise ValueError(
            "Requested time reaches or exceeds the formal "
            "leading-order coalescence time."
        )

    return inverse_power ** (-3.0 / 8.0)


def phase_from_frequency(
    frequency_reference: float,
    frequency: float,
    mass_1: float,
    mass_2: float,
    phase_reference: float = 0.0,
) -> float:
    """
    Leading-order gravitational-wave phase.

    Since d(phi_GW)/dt = 2*pi*f_GW, integration gives:

        phi(f) = phi_ref
                 + (1/(16 eta)) *
                   [(pi M f_ref)^(-5/3)
                    - (pi M f)^(-5/3)]

    This is the Newtonian-order phase evolution.
    """

    values = (
        frequency_reference,
        frequency,
        mass_1,
        mass_2,
        phase_reference,
    )

    if not all(math.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite.")

    if frequency_reference <= 0.0 or frequency <= 0.0:
        raise ValueError("Frequencies must be positive.")

    total_mass = mass_1 + mass_2

    if total_mass <= 0.0 or mass_1 <= 0.0 or mass_2 <= 0.0:
        raise ValueError("Component masses must be positive.")

    eta = mass_1 * mass_2 / total_mass**2

    initial_term = (math.pi * total_mass * frequency_reference) ** (
        -5.0 / 3.0
    )

    current_term = (math.pi * total_mass * frequency) ** (
        -5.0 / 3.0
    )

    return phase_reference + (
        1.0 / (16.0 * eta)
    ) * (initial_term - current_term)


def leading_amplitude(
    frequency: float,
    parameters: WaveformParameters,
) -> float:
    """
    Return the leading quadrupole strain amplitude scale:

        A = 4 M_c^(5/3) (pi f)^(2/3) / D_L

    The inclination factors are applied separately to each polarization.
    """

    parameters.validate()

    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("frequency must be finite and positive.")

    mc = chirp_mass(parameters.mass_1, parameters.mass_2)

    return (
        4.0
        * mc ** (5.0 / 3.0)
        * (math.pi * frequency) ** (2.0 / 3.0)
        / parameters.luminosity_distance
    )


def polarizations(
    amplitude: float,
    phase: float,
    inclination: float,
) -> tuple[float, float]:
    """
    Return the leading-order plus and cross polarizations.

        h_plus  = A (1 + cos(i)^2)/2 * cos(phi)
        h_cross = A cos(i) * sin(phi)
    """

    values = (amplitude, phase, inclination)

    if not all(math.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite.")

    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative.")

    if not 0.0 <= inclination <= math.pi:
        raise ValueError("inclination must lie in [0, pi].")

    cos_i = math.cos(inclination)

    h_plus = (
        amplitude
        * (1.0 + cos_i**2)
        / 2.0
        * math.cos(phase)
    )

    h_cross = (
        amplitude
        * cos_i
        * math.sin(phase)
    )

    return h_plus, h_cross


def waveform_sample(
    time: float,
    frequency_reference: float,
    parameters: WaveformParameters,
) -> WaveformSample:
    """Generate one waveform sample at a time after the reference epoch."""

    parameters.validate()

    if not math.isfinite(time) or time < 0.0:
        raise ValueError("time must be finite and non-negative.")

    frequency = frequency_at_time(
        frequency_reference,
        time,
        parameters.mass_1,
        parameters.mass_2,
    )

    phase = phase_from_frequency(
        frequency_reference,
        frequency,
        parameters.mass_1,
        parameters.mass_2,
        parameters.phase_reference,
    )

    amplitude = leading_amplitude(frequency, parameters)

    h_plus, h_cross = polarizations(
        amplitude,
        phase,
        parameters.inclination,
    )

    return WaveformSample(
        time=time,
        frequency=frequency,
        phase=phase,
        amplitude=amplitude,
        h_plus=h_plus,
        h_cross=h_cross,
    )


def generate_waveform(
    parameters: WaveformParameters,
    frequency_reference: float,
    duration: float,
    time_step: float,
) -> list[WaveformSample]:
    """
    Generate a uniformly sampled leading-order waveform.

    The final sample is included only if it lies on the sampling grid.
    The generator stops before the formal coalescence singularity.
    """

    parameters.validate()

    if not math.isfinite(frequency_reference) or frequency_reference <= 0.0:
        raise ValueError("frequency_reference must be positive.")

    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration must be finite and non-negative.")

    if not math.isfinite(time_step) or time_step <= 0.0:
        raise ValueError("time_step must be finite and positive.")

    samples: list[WaveformSample] = []

    count = int(math.floor(duration / time_step)) + 1

    for index in range(count):
        time = index * time_step

        try:
            sample = waveform_sample(
                time,
                frequency_reference,
                parameters,
            )
        except ValueError as exc:
            if "coalescence time" in str(exc):
                break
            raise

        samples.append(sample)

    return samples


def self_test() -> None:
    """Basic consistency checks for the leading-order waveform."""

    parameters = WaveformParameters(
        mass_1=1.4,
        mass_2=1.4,
        luminosity_distance=1.0e6,
        inclination=0.0,
        phase_reference=0.0,
    )

    f_ref = 0.01

    f_initial = frequency_at_time(
        f_ref,
        0.0,
        parameters.mass_1,
        parameters.mass_2,
    )

    assert math.isclose(f_initial, f_ref, rel_tol=1e-12)

    f_later = frequency_at_time(
        f_ref,
        1.0,
        parameters.mass_1,
        parameters.mass_2,
    )

    assert f_later > f_ref

    phase_initial = phase_from_frequency(
        f_ref,
        f_ref,
        parameters.mass_1,
        parameters.mass_2,
    )

    assert math.isclose(phase_initial, 0.0, abs_tol=1e-12)

    amplitude = leading_amplitude(f_ref, parameters)
    assert amplitude > 0.0

    h_plus, h_cross = polarizations(
        amplitude,
        0.0,
        0.0,
    )

    assert math.isclose(h_plus, amplitude, rel_tol=1e-12)
    assert math.isclose(h_cross, 0.0, abs_tol=1e-12)

    # Face-on and edge-on polarization limits.
    edge_plus, edge_cross = polarizations(
        amplitude,
        0.0,
        math.pi / 2.0,
    )

    assert math.isclose(
        edge_plus,
        amplitude / 2.0,
        rel_tol=1e-12,
    )
    assert math.isclose(edge_cross, 0.0, abs_tol=1e-12)

    samples = generate_waveform(
        parameters,
        frequency_reference=f_ref,
        duration=10.0,
        time_step=1.0,
    )

    assert len(samples) >= 2
    assert samples[0].frequency == f_ref
    assert samples[-1].frequency > samples[0].frequency


if __name__ == "__main__":
    self_test()
    print("waveform.py: self-test completed.")
