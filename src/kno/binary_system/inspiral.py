
"""
Gravitational-wave-driven inspiral of a compact binary.

Physical scope
--------------
This module implements the leading-order quadrupole approximation for
a quasi-circular binary with constant component masses.

It provides:
- chirp mass;
- leading-order orbital separation decay;
- gravitational-wave frequency evolution;
- gravitational-wave frequency derivative;
- time remaining to coalescence at leading order;
- numerical integration of the circular inspiral equation.

Conventions
-----------
Geometrized units: G = c = 1.
Masses and distances use the same length unit.
Time is expressed in the corresponding geometrized length unit.

For a circular binary:
    da/dt = -(64/5) eta M^3 / a^3

where:
    M   = m1 + m2
    eta = m1 m2 / M^2

The leading-order gravitational-wave frequency is twice the orbital
frequency.

Limitations
-----------
- No spin-orbit or spin-spin corrections.
- No post-Newtonian corrections.
- No eccentricity.
- No tidal corrections.
- No mass transfer or mass loss.
- No strong-field merger or ringdown model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InspiralParameters:
    """Physical parameters of a circular compact binary."""

    mass_1: float
    mass_2: float
    initial_separation: float

    def validate(self) -> None:
        values = {
            "mass_1": self.mass_1,
            "mass_2": self.mass_2,
            "initial_separation": self.initial_separation,
        }

        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.mass_1 <= 0.0:
            raise ValueError("mass_1 must be positive.")

        if self.mass_2 <= 0.0:
            raise ValueError("mass_2 must be positive.")

        if self.initial_separation <= 0.0:
            raise ValueError("initial_separation must be positive.")


@dataclass(frozen=True)
class InspiralState:
    """Instantaneous leading-order circular inspiral state."""

    time: float
    separation: float
    orbital_frequency: float
    gravitational_wave_frequency: float
    frequency_derivative: float
    separation_derivative: float
    time_to_coalescence: float


def total_mass(mass_1: float, mass_2: float) -> float:
    """Return the total mass."""

    if mass_1 <= 0.0 or mass_2 <= 0.0:
        raise ValueError("Both masses must be positive.")

    return mass_1 + mass_2


def symmetric_mass_ratio(mass_1: float, mass_2: float) -> float:
    """Return eta = m1*m2/(m1+m2)^2."""

    mass = total_mass(mass_1, mass_2)
    eta = mass_1 * mass_2 / mass**2

    if not 0.0 < eta <= 0.25:
        raise ArithmeticError("Symmetric mass ratio outside physical range.")

    return eta


def chirp_mass(mass_1: float, mass_2: float) -> float:
    """
    Return the chirp mass:

        M_c = eta^(3/5) M
    """

    mass = total_mass(mass_1, mass_2)
    eta = symmetric_mass_ratio(mass_1, mass_2)

    return mass * eta ** (3.0 / 5.0)


def orbital_frequency(
    separation: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Newtonian circular orbital angular frequency:

        Omega = sqrt(M/a^3)
    """

    if separation <= 0.0:
        raise ValueError("separation must be positive.")

    mass = total_mass(mass_1, mass_2)

    return math.sqrt(mass / separation**3)


def gravitational_wave_frequency(
    separation: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Leading quadrupole GW frequency for a circular binary.

    The returned quantity is the frequency in cycles per unit time,
    not the angular frequency.

        f_GW = Omega / pi
    """

    omega = orbital_frequency(separation, mass_1, mass_2)

    return omega / math.pi


def separation_derivative(
    separation: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Leading-order gravitational-radiation-driven separation derivative.

        da/dt = -(64/5) eta M^3/a^3
    """

    if separation <= 0.0:
        raise ValueError("separation must be positive.")

    mass = total_mass(mass_1, mass_2)
    eta = symmetric_mass_ratio(mass_1, mass_2)

    return -(64.0 / 5.0) * eta * mass**3 / separation**3


def frequency_derivative(
    frequency: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Leading-order gravitational-wave frequency derivative.

        df/dt = (96/5) pi^(8/3) M_c^(5/3) f^(11/3)
    """

    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("frequency must be finite and positive.")

    mc = chirp_mass(mass_1, mass_2)

    return (
        (96.0 / 5.0)
        * math.pi ** (8.0 / 3.0)
        * mc ** (5.0 / 3.0)
        * frequency ** (11.0 / 3.0)
    )


def time_to_coalescence(
    separation: float,
    mass_1: float,
    mass_2: float,
) -> float:
    """
    Leading-order remaining time to coalescence for a circular orbit.

        t_c = 5 a^4 / (256 eta M^3)
    """

    if separation <= 0.0:
        raise ValueError("separation must be positive.")

    mass = total_mass(mass_1, mass_2)
    eta = symmetric_mass_ratio(mass_1, mass_2)

    return (
        5.0 * separation**4
        / (256.0 * eta * mass**3)
    )


def state_at_separation(
    parameters: InspiralParameters,
    separation: float,
    time: float = 0.0,
) -> InspiralState:
    """Build the leading-order inspiral state at a given separation."""

    parameters.validate()

    if not math.isfinite(separation) or separation <= 0.0:
        raise ValueError("separation must be finite and positive.")

    if not math.isfinite(time):
        raise ValueError("time must be finite.")

    m1 = parameters.mass_1
    m2 = parameters.mass_2

    omega = orbital_frequency(separation, m1, m2)
    f_gw = omega / math.pi

    return InspiralState(
        time=time,
        separation=separation,
        orbital_frequency=omega,
        gravitational_wave_frequency=f_gw,
        frequency_derivative=frequency_derivative(f_gw, m1, m2),
        separation_derivative=separation_derivative(
            separation,
            m1,
            m2,
        ),
        time_to_coalescence=time_to_coalescence(
            separation,
            m1,
            m2,
        ),
    )


def integrate_circular_inspiral(
    parameters: InspiralParameters,
    duration: float,
    time_step: float,
) -> list[InspiralState]:
    """
    Integrate da/dt using explicit fourth-order Runge-Kutta.

    This integration is a numerical approximation to the leading-order
    ODE. It stops if the separation reaches the nominal termination
    threshold a = 6M.

    The threshold is a Schwarzschild test-particle ISCO reference scale.
    It is NOT a universal merger condition for comparable-mass binaries
    or spinning black holes.

    The returned list includes the initial state and each completed step.
    """

    parameters.validate()

    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration must be finite and non-negative.")

    if not math.isfinite(time_step) or time_step <= 0.0:
        raise ValueError("time_step must be finite and positive.")

    m1 = parameters.mass_1
    m2 = parameters.mass_2
    mass = total_mass(m1, m2)

    separation = parameters.initial_separation
    current_time = 0.0

    termination_separation = 6.0 * mass

    if separation <= termination_separation:
        raise ValueError(
            "Initial separation is at or below the nominal 6M threshold."
        )

    states = [
        state_at_separation(
            parameters,
            separation,
            current_time,
        )
    ]

    def rhs(a: float) -> float:
        return separation_derivative(a, m1, m2)

    while current_time < duration:
        dt = min(time_step, duration - current_time)

        k1 = rhs(separation)
        k2 = rhs(separation + 0.5 * dt * k1)
        k3 = rhs(separation + 0.5 * dt * k2)
        k4 = rhs(separation + dt * k3)

        next_separation = separation + (
            dt / 6.0
        ) * (
            k1 + 2.0 * k2 + 2.0 * k3 + k4
        )

        if not math.isfinite(next_separation):
            raise ArithmeticError("Inspiral integration became non-finite.")

        if next_separation <= termination_separation:
            break

        if next_separation >= separation:
            raise ArithmeticError(
                "Inspiral separation did not decrease."
            )

        current_time += dt
        separation = next_separation

        states.append(
            state_at_separation(
                parameters,
                separation,
                current_time,
            )
        )

    return states


def self_test() -> None:
    """Basic numerical and algebraic consistency checks."""

    m1 = 1.4
    m2 = 1.4
    mass = total_mass(m1, m2)

    eta = symmetric_mass_ratio(m1, m2)
    assert math.isclose(eta, 0.25, rel_tol=1e-12)

    mc = chirp_mass(m1, m2)
    assert 0.0 < mc < mass

    a = 100.0 * mass

    omega = orbital_frequency(a, m1, m2)
    f_gw = gravitational_wave_frequency(a, m1, m2)

    assert omega > 0.0
    assert math.isclose(f_gw, omega / math.pi, rel_tol=1e-12)

    da_dt = separation_derivative(a, m1, m2)
    assert da_dt < 0.0

    df_dt = frequency_derivative(f_gw, m1, m2)
    assert df_dt > 0.0

    tc = time_to_coalescence(a, m1, m2)
    assert tc > 0.0

    parameters = InspiralParameters(
        mass_1=m1,
        mass_2=m2,
        initial_separation=a,
    )

    state = state_at_separation(parameters, a)

    assert state.separation == a
    assert state.separation_derivative < 0.0
    assert state.frequency_derivative > 0.0

    # Integration over a short interval must decrease separation.
    trajectory = integrate_circular_inspiral(
        parameters,
        duration=0.01 * tc,
        time_step=0.001 * tc,
    )

    assert len(trajectory) >= 2
    assert trajectory[-1].separation < trajectory[0].separation

    # Frequency must increase as separation decreases.
    assert (
        trajectory[-1].gravitational_wave_frequency
        > trajectory[0].gravitational_wave_frequency
    )


if __name__ == "__main__":
    self_test()
    print("inspiral.py: self-test completed.")
