"""Standalone leading-order gravitational-wave experiment.

Conventions:
- Geometrized units: G = c = 1.
- `frequency` is the gravitational-wave frequency.
- The strain expression is a leading-order amplitude scale, not a
  detector-calibrated waveform.
- No merger, spin, tidal, inclination, or detector-response model is included.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


def _finite(value: float, name: str) -> float:
    """Return a finite float or raise ValueError."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")

    return result


@dataclass(frozen=True)
class GWExperimentParameters:
    black_hole_mass: float
    neutron_star_mass: float
    frequency: float
    distance: float
    separation: Optional[float] = None

    def validate(self) -> None:
        m_bh = _finite(self.black_hole_mass, "black_hole_mass")
        m_ns = _finite(self.neutron_star_mass, "neutron_star_mass")
        frequency = _finite(self.frequency, "frequency")
        distance = _finite(self.distance, "distance")

        if m_bh <= 0.0:
            raise ValueError("black_hole_mass must be positive")
        if m_ns <= 0.0:
            raise ValueError("neutron_star_mass must be positive")
        if frequency <= 0.0:
            raise ValueError("frequency must be positive")
        if distance <= 0.0:
            raise ValueError("distance must be positive")

        if self.separation is not None:
            separation = _finite(self.separation, "separation")
            if separation <= 0.0:
                raise ValueError("separation must be positive")


@dataclass(frozen=True)
class GWExperimentResult:
    black_hole_mass: float
    neutron_star_mass: float
    total_mass: float
    symmetric_mass_ratio: float
    chirp_mass: float
    frequency: float
    distance: float
    separation: Optional[float]
    gravitational_wave_angular_frequency: float
    chirp_rate: float
    inspiral_rate: Optional[float]
    strain_amplitude_scale: float
    time_to_coalescence: Optional[float]


def total_mass(m1: float, m2: float) -> float:
    m1 = _finite(m1, "m1")
    m2 = _finite(m2, "m2")
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError("Both masses must be positive")
    return m1 + m2


def symmetric_mass_ratio(m1: float, m2: float) -> float:
    mass = total_mass(m1, m2)
    eta = (float(m1) * float(m2)) / (mass * mass)

    if not 0.0 < eta <= 0.25:
        raise ValueError("Invalid symmetric mass ratio")

    return eta


def chirp_mass(m1: float, m2: float) -> float:
    mass = total_mass(m1, m2)
    eta = symmetric_mass_ratio(m1, m2)
    return mass * eta ** (3.0 / 5.0)


def gravitational_wave_angular_frequency(frequency: float) -> float:
    frequency = _finite(frequency, "frequency")
    if frequency <= 0.0:
        raise ValueError("frequency must be positive")
    return 2.0 * math.pi * frequency


def chirp_rate(
    frequency: float,
    m1: float,
    m2: float,
) -> float:
    """Leading-order gravitational-wave frequency derivative df/dt."""
    frequency = _finite(frequency, "frequency")
    if frequency <= 0.0:
        raise ValueError("frequency must be positive")

    mc = chirp_mass(m1, m2)

    return (
        (96.0 / 5.0)
        * math.pi ** (8.0 / 3.0)
        * mc ** (5.0 / 3.0)
        * frequency ** (11.0 / 3.0)
    )


def inspiral_rate(
    separation: float,
    m1: float,
    m2: float,
) -> float:
    """Newtonian circular-orbit separation derivative da/dt."""
    separation = _finite(separation, "separation")
    if separation <= 0.0:
        raise ValueError("separation must be positive")

    mass = total_mass(m1, m2)
    eta = symmetric_mass_ratio(m1, m2)

    return -(64.0 / 5.0) * eta * mass**3 / separation**3


def time_to_coalescence(
    separation: float,
    m1: float,
    m2: float,
) -> float:
    """Leading-order remaining inspiral time from separation."""
    separation = _finite(separation, "separation")
    if separation <= 0.0:
        raise ValueError("separation must be positive")

    mass = total_mass(m1, m2)
    eta = symmetric_mass_ratio(m1, m2)

    return 5.0 * separation**4 / (256.0 * eta * mass**3)


def strain_amplitude_scale(
    frequency: float,
    distance: float,
    m1: float,
    m2: float,
) -> float:
    """Leading-order characteristic strain amplitude scale."""
    frequency = _finite(frequency, "frequency")
    distance = _finite(distance, "distance")

    if frequency <= 0.0:
        raise ValueError("frequency must be positive")
    if distance <= 0.0:
        raise ValueError("distance must be positive")

    mc = chirp_mass(m1, m2)

    return (
        4.0
        * mc ** (5.0 / 3.0)
        * (math.pi * frequency) ** (2.0 / 3.0)
        / distance
    )


def accumulated_gw_phase(
    frequency_start: float,
    frequency_end: float,
    m1: float,
    m2: float,
) -> float:
    """Leading-order time-domain GW phase accumulated between frequencies.

    The phase follows d(phi)/dt = 2*pi*f and the leading-order chirp law.
    The interval must satisfy frequency_end > frequency_start.
    """
    f1 = _finite(frequency_start, "frequency_start")
    f2 = _finite(frequency_end, "frequency_end")

    if f1 <= 0.0 or f2 <= 0.0:
        raise ValueError("Frequencies must be positive")
    if f2 <= f1:
        raise ValueError("frequency_end must exceed frequency_start")

    mc = chirp_mass(m1, m2)

    return (
        f1 ** (-5.0 / 3.0) - f2 ** (-5.0 / 3.0)
    ) / (
        16.0 * (math.pi * mc) ** (5.0 / 3.0)
    )


def run_gw_experiment(
    parameters: GWExperimentParameters,
) -> GWExperimentResult:
    """Run the standalone leading-order gravitational-wave calculation."""
    if not isinstance(parameters, GWExperimentParameters):
        raise TypeError(
            "parameters must be a GWExperimentParameters instance"
        )

    parameters.validate()

    m_bh = float(parameters.black_hole_mass)
    m_ns = float(parameters.neutron_star_mass)
    frequency = float(parameters.frequency)
    distance = float(parameters.distance)

    mass = total_mass(m_bh, m_ns)
    eta = symmetric_mass_ratio(m_bh, m_ns)
    mc = chirp_mass(m_bh, m_ns)

    omega_gw = gravitational_wave_angular_frequency(frequency)
    df_dt = chirp_rate(frequency, m_bh, m_ns)

    strain = strain_amplitude_scale(
        frequency,
        distance,
        m_bh,
        m_ns,
    )

    separation = (
        None
        if parameters.separation is None
        else float(parameters.separation)
    )

    if separation is None:
        da_dt = None
        t_coalescence = None
    else:
        da_dt = inspiral_rate(separation, m_bh, m_ns)
        t_coalescence = time_to_coalescence(
            separation,
            m_bh,
            m_ns,
        )

    return GWExperimentResult(
        black_hole_mass=m_bh,
        neutron_star_mass=m_ns,
        total_mass=mass,
        symmetric_mass_ratio=eta,
        chirp_mass=mc,
        frequency=frequency,
        distance=distance,
        separation=separation,
        gravitational_wave_angular_frequency=omega_gw,
        chirp_rate=df_dt,
        inspiral_rate=da_dt,
        strain_amplitude_scale=strain,
        time_to_coalescence=t_coalescence,
    )


def run_self_tests() -> None:
    """Run local algebraic and structural checks."""
    m1 = 10.0
    m2 = 1.4
    frequency = 100.0
    distance = 1.0e6
    separation = 20.0

    mass = total_mass(m1, m2)
    eta = symmetric_mass_ratio(m1, m2)
    mc = chirp_mass(m1, m2)

    assert math.isclose(mass, 11.4, rel_tol=1e-12)
    assert 0.0 < eta <= 0.25
    assert 0.0 < mc < mass

    omega = gravitational_wave_angular_frequency(frequency)
    assert math.isclose(
        omega,
        2.0 * math.pi * frequency,
        rel_tol=1e-12,
    )

    df_dt = chirp_rate(frequency, m1, m2)
    assert math.isfinite(df_dt) and df_dt > 0.0

    da_dt = inspiral_rate(separation, m1, m2)
    assert math.isfinite(da_dt) and da_dt < 0.0

    t_coal = time_to_coalescence(separation, m1, m2)
    assert math.isfinite(t_coal) and t_coal > 0.0

    strain = strain_amplitude_scale(
        frequency,
        distance,
        m1,
        m2,
    )
    assert math.isfinite(strain) and strain > 0.0

    phase = accumulated_gw_phase(
        80.0,
        100.0,
        m1,
        m2,
    )
    assert math.isfinite(phase) and phase > 0.0

    result = run_gw_experiment(
        GWExperimentParameters(
            black_hole_mass=m1,
            neutron_star_mass=m2,
            frequency=frequency,
            distance=distance,
            separation=separation,
        )
    )

    assert result.total_mass == mass
    assert result.symmetric_mass_ratio == eta
    assert result.chirp_mass == mc
    assert result.separation == separation
    assert result.inspiral_rate is not None
    assert result.time_to_coalescence is not None

    result_without_separation = run_gw_experiment(
        GWExperimentParameters(
            black_hole_mass=m1,
            neutron_star_mass=m2,
            frequency=frequency,
            distance=distance,
        )
    )

    assert result_without_separation.separation is None
    assert result_without_separation.inspiral_rate is None
    assert result_without_separation.time_to_coalescence is None

    try:
        GWExperimentParameters(
            black_hole_mass=-1.0,
            neutron_star_mass=m2,
            frequency=frequency,
            distance=distance,
        ).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Negative mass was not rejected")

    print("gw_only.py: self-tests passed.")


if __name__ == "__main__":
    run_self_tests()
