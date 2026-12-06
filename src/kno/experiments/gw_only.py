"""
Gravitational-wave-only baseline experiment for KERR_NEUTRON_OBSERVATORY.

Quasi-circular, leading-order quadrupole inspiral model.

Geometrized units: G = c = 1.

The strain is an amplitude scale, not a detector-calibrated waveform.
The accumulated phase is the time-domain GW phase integrated over
a frequency interval. It is not an SPA frequency-domain phase.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class GWExperimentError(ValueError):
    """Raised when gravitational-wave experiment inputs are invalid."""


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise GWExperimentError(f"{name} must be a real number.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GWExperimentError(
            f"{name} must be a real number."
        ) from exc

    if not math.isfinite(result):
        raise GWExperimentError(f"{name} must be finite.")

    return result


@dataclass(frozen=True, slots=True)
class GWExperimentParameters:
    """Parameters defining the GW-only baseline experiment."""

    black_hole_mass: float
    neutron_star_mass: float
    frequency: float
    distance: float
    separation: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "black_hole_mass",
            "neutron_star_mass",
            "frequency",
            "distance",
        ):
            _finite(getattr(self, name), name)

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
            separation = _finite(self.separation, "separation")
            if separation <= 0.0:
                raise GWExperimentError(
                    "Separation must be strictly positive."
                )

    def validate(self) -> None:
        """Explicit validator used by the experiment registry."""
        self.__post_init__()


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
    """Return M = M_BH + M_NS."""
    m_bh = _finite(black_hole_mass, "black_hole_mass")
    m_ns = _finite(neutron_star_mass, "neutron_star_mass")

    if m_bh <= 0.0 or m_ns <= 0.0:
        raise GWExperimentError(
            "Component masses must be finite and strictly positive."
        )

    return m_bh + m_ns


def symmetric_mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return eta = M_BH M_NS / (M_BH + M_NS)^2."""
    m_bh = _finite(black_hole_mass, "black_hole_mass")
    m_ns = _finite(neutron_star_mass, "neutron_star_mass")
    mass = total_mass(m_bh, m_ns)

    eta = (m_bh / mass) * (m_ns / mass)

    if not 0.0 < eta <= 0.25:
        raise GWExperimentError(
            "Symmetric mass ratio is outside its physical range."
        )

    return eta


def chirp_mass(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return Mc = eta^(3/5) M."""
    mass = total_mass(black_hole_mass, neutron_star_mass)
    eta = symmetric_mass_ratio(
        black_hole_mass,
        neutron_star_mass,
    )

    return eta**(3.0 / 5.0) * mass


def gravitational_wave_angular_frequency(
    frequency: float,
) -> float:
    """Return omega_GW = 2 pi f_GW."""
    f_gw = _finite(frequency, "frequency")

    if f_gw <= 0.0:
        raise GWExperimentError(
            "GW frequency must be finite and strictly positive."
        )

    return 2.0 * math.pi * f_gw


def chirp_rate(
    chirp_mass_value: float,
    frequency: float,
) -> float:
    """
    Return the leading-order GW frequency derivative.

    df/dt = (96/5) pi^(8/3) Mc^(5/3) f^(11/3).
    """
    mc = _finite(chirp_mass_value, "chirp_mass_value")
    f_gw = _finite(frequency, "frequency")

    if mc <= 0.0:
        raise GWExperimentError(
            "Chirp mass must be finite and strictly positive."
        )

    if f_gw <= 0.0:
        raise GWExperimentError(
            "Frequency must be finite and strictly positive."
        )

    return (
        (96.0 / 5.0)
        * math.pi**(8.0 / 3.0)
        * mc**(5.0 / 3.0)
        * f_gw**(11.0 / 3.0)
    )


def inspiral_rate(
    total_binary_mass: float,
    symmetric_eta: float,
    separation: float,
) -> float:
    """
    Return the leading-order Newtonian separation derivative.

    da/dt = -(64/5) eta M^3 / a^3.
    """
    mass = _finite(total_binary_mass, "total_binary_mass")
    eta = _finite(symmetric_eta, "symmetric_eta")
    distance = _finite(separation, "separation")

    if mass <= 0.0:
        raise GWExperimentError(
            "Total binary mass must be strictly positive."
        )

    if not 0.0 < eta <= 0.25:
        raise GWExperimentError(
            "Symmetric mass ratio must belong to (0, 0.25]."
        )

    if distance <= 0.0:
        raise GWExperimentError(
            "Separation must be strictly positive."
        )

    return -(64.0 / 5.0) * eta * mass**3 / distance**3


def time_to_coalescence(
    total_binary_mass: float,
    symmetric_eta: float,
    separation: float,
) -> float:
    """
    Return the leading-order remaining time to coalescence.

    tc = 5 a^4 / (256 eta M^3).
    """
    mass = _finite(total_binary_mass, "total_binary_mass")
    eta = _finite(symmetric_eta, "symmetric_eta")
    distance = _finite(separation, "separation")

    if mass <= 0.0:
        raise GWExperimentError(
            "Total binary mass must be strictly positive."
        )

    if not 0.0 < eta <= 0.25:
        raise GWExperimentError(
            "Symmetric mass ratio must belong to (0, 0.25]."
        )

    if distance <= 0.0:
        raise GWExperimentError(
            "Separation must be strictly positive."
        )

    return (
        5.0 * distance**4
        / (256.0 * eta * mass**3)
    )


def strain_amplitude_scale(
    chirp_mass_value: float,
    frequency: float,
    distance: float,
) -> float:
    """
    Return the leading-order characteristic strain amplitude scale.

    h ~ 4 Mc^(5/3) (pi f)^(2/3) / D.

    This is not a detector-calibrated waveform.
    """
    mc = _finite(chirp_mass_value, "chirp_mass_value")
    f_gw = _finite(frequency, "frequency")
    source_distance = _finite(distance, "distance")

    if mc <= 0.0:
        raise GWExperimentError(
            "Chirp mass must be strictly positive."
        )

    if f_gw <= 0.0:
        raise GWExperimentError(
            "Frequency must be strictly positive."
        )

    if source_distance <= 0.0:
        raise GWExperimentError(
            "Source distance must be strictly positive."
        )

    return (
        4.0
        * mc**(5.0 / 3.0)
        * (math.pi * f_gw)**(2.0 / 3.0)
        / source_distance
    )


def accumulated_gw_phase(
    initial_frequency: float,
    final_frequency: float,
    chirp_mass_value: float,
) -> float:
    """
    Return the accumulated time-domain GW phase in radians.

    Integrates:
        Delta_phi = integral(2 pi f / (df/dt)) df

    using the leading-order quadrupole chirp relation.

    The final frequency must exceed the initial frequency.
    This is not the stationary-phase frequency-domain phase.
    """
    f_initial = _finite(initial_frequency, "initial_frequency")
    f_final = _finite(final_frequency, "final_frequency")
    mc = _finite(chirp_mass_value, "chirp_mass_value")

    if f_initial <= 0.0 or f_final <= 0.0:
        raise GWExperimentError(
            "Frequencies must be strictly positive."
        )

    if f_final <= f_initial:
        raise GWExperimentError(
            "Final frequency must exceed initial frequency."
        )

    if mc <= 0.0:
        raise GWExperimentError(
            "Chirp mass must be strictly positive."
        )

    return (
        f_initial**(-5.0 / 3.0)
        - f_final**(-5.0 / 3.0)
    ) / (
        16.0 * (math.pi * mc)**(5.0 / 3.0)
    )


def run_gw_experiment(
    parameters: GWExperimentParameters,
) -> GWExperimentResult:
    """Execute the isolated leading-order GW baseline experiment."""
    if not isinstance(parameters, GWExperimentParameters):
        raise TypeError(
            "parameters must be a GWExperimentParameters instance."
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
    df_dt = chirp_rate(mc, frequency)

    strain = strain_amplitude_scale(
        mc,
        frequency,
        distance,
    )

    separation_value: float | None = None
    da_dt: float | None = None
    coalescence_time: float | None = None

    if parameters.separation is not None:
        separation_value = float(parameters.separation)

        da_dt = inspiral_rate(
            mass,
            eta,
            separation_value,
        )

        coalescence_time = time_to_coalescence(
            mass,
            eta,
            separation_value,
        )

    return GWExperimentResult(
        black_hole_mass=m_bh,
        neutron_star_mass=m_ns,
        total_mass=mass,
        symmetric_mass_ratio=eta,
        chirp_mass=mc,
        frequency=frequency,
        distance=distance,
        separation=separation_value,
        gravitational_wave_angular_frequency=omega_gw,
        chirp_rate=df_dt,
        inspiral_rate=da_dt,
        strain_amplitude_scale=strain,
        time_to_coalescence=coalescence_time,
    )


def run_self_tests() -> None:
    """Run algebraic, physical-range and interface tests."""
    parameters = GWExperimentParameters(
        black_hole_mass=10.0,
        neutron_star_mass=1.4,
        frequency=100.0,
        distance=1.0e6,
        separation=20.0,
    )

    result = run_gw_experiment(parameters)

    mass = 11.4
    eta = 10.0 * 1.4 / mass**2
    mc = eta**(3.0 / 5.0) * mass

    assert math.isclose(result.total_mass, mass)
    assert math.isclose(result.symmetric_mass_ratio, eta)
    assert math.isclose(result.chirp_mass, mc)

    assert math.isclose(
        result.gravitational_wave_angular_frequency,
        2.0 * math.pi * 100.0,
    )

    expected_chirp = (
        (96.0 / 5.0)
        * math.pi**(8.0 / 3.0)
        * mc**(5.0 / 3.0)
        * 100.0**(11.0 / 3.0)
    )
    assert math.isclose(result.chirp_rate, expected_chirp)

    expected_inspiral = (
        -(64.0 / 5.0)
        * eta
        * mass**3
        / 20.0**3
    )
    assert math.isclose(result.inspiral_rate, expected_inspiral)

    expected_tc = (
        5.0 * 20.0**4
        / (256.0 * eta * mass**3)
    )
    assert math.isclose(result.time_to_coalescence, expected_tc)

    expected_strain = (
        4.0
        * mc**(5.0 / 3.0)
        * (math.pi * 100.0)**(2.0 / 3.0)
        / 1.0e6
    )
    assert math.isclose(
        result.strain_amplitude_scale,
        expected_strain,
    )

    phase = accumulated_gw_phase(
        100.0,
        200.0,
        mc,
    )
    assert math.isfinite(phase)
    assert phase > 0.0

    without_separation = run_gw_experiment(
        GWExperimentParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            frequency=100.0,
            distance=1.0e6,
        )
    )

    assert without_separation.separation is None
    assert without_separation.inspiral_rate is None
    assert without_separation.time_to_coalescence is None
    assert without_separation.chirp_rate > 0.0
    assert without_separation.strain_amplitude_scale > 0.0

    invalid_cases = (
        {"black_hole_mass": 0.0},
        {"neutron_star_mass": -1.0},
        {"frequency": 0.0},
        {"distance": -1.0},
        {"separation": 0.0},
        {"separation": float("nan")},
    )

    for changes in invalid_cases:
        values = {
            "black_hole_mass": 10.0,
            "neutron_star_mass": 1.4,
            "frequency": 100.0,
            "distance": 1.0e6,
            "separation": 20.0,
        }
        values.update(changes)

        try:
            GWExperimentParameters(**values)
        except GWExperimentError:
            continue

        raise AssertionError(
            f"Invalid parameters were accepted: {changes}"
        )

    try:
        accumulated_gw_phase(200.0, 100.0, mc)
    except GWExperimentError:
        pass
    else:
        raise AssertionError(
            "A decreasing frequency interval was accepted."
        )


if __name__ == "__main__":
    run_self_tests()
    print("gw_only.py: self-tests passed.")
