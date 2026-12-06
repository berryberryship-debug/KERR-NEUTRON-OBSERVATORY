"""
Neutron-star companion baseline experiment for KERR_NEUTRON_OBSERVATORY.

Newtonian circular-orbit baseline for a black-hole/neutron-star binary.

Geometrized units: G = c = 1.

The black-hole spin is recorded as a parameter but does not modify
the Newtonian orbital frequency in this baseline.

The tidal quantity is only the characteristic scale M_BH / d^3.
It is not a calculation of the neutron-star deformation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


class CompanionExperimentError(ValueError):
    """Raised when companion-experiment parameters are invalid."""


def _finite_real(value: object, name: str) -> float:
    """Return a finite real scalar or raise a domain-specific error."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise CompanionExperimentError(f"{name} must be a real number.")

    result = float(value)
    if not math.isfinite(result):
        raise CompanionExperimentError(f"{name} must be finite.")

    return result


@dataclass(frozen=True, slots=True)
class CompanionParameters:
    """Parameters defining the black-hole/neutron-star baseline."""

    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    separation: float
    dimensionless_spin: float = 0.0

    def __post_init__(self) -> None:
        values = {
            "black_hole_mass": self.black_hole_mass,
            "neutron_star_mass": self.neutron_star_mass,
            "neutron_star_radius": self.neutron_star_radius,
            "separation": self.separation,
            "dimensionless_spin": self.dimensionless_spin,
        }

        for name, value in values.items():
            _finite_real(value, name)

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

    def validate(self) -> None:
        """Explicit validator used by the experiment registry."""
        self.__post_init__()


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
    """Return M = M_BH + M_NS."""
    m_bh = _finite_real(black_hole_mass, "black_hole_mass")
    m_ns = _finite_real(neutron_star_mass, "neutron_star_mass")

    if m_bh <= 0.0 or m_ns <= 0.0:
        raise CompanionExperimentError(
            "Component masses must be strictly positive."
        )

    result = m_bh + m_ns
    if not math.isfinite(result):
        raise CompanionExperimentError("Total mass overflowed.")

    return result


def mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return q = M_NS / M_BH."""
    m_bh = _finite_real(black_hole_mass, "black_hole_mass")
    m_ns = _finite_real(neutron_star_mass, "neutron_star_mass")

    if m_bh <= 0.0 or m_ns <= 0.0:
        raise CompanionExperimentError(
            "Component masses must be strictly positive."
        )

    return m_ns / m_bh


def symmetric_mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    """Return eta = M_BH M_NS / (M_BH + M_NS)^2."""
    m_bh = _finite_real(black_hole_mass, "black_hole_mass")
    m_ns = _finite_real(neutron_star_mass, "neutron_star_mass")
    total = total_mass(m_bh, m_ns)

    return (m_bh / total) * (m_ns / total)


def orbital_angular_frequency(
    total_binary_mass: float,
    separation: float,
) -> float:
    """Return Newtonian Omega = sqrt(M / d^3)."""
    mass = _finite_real(total_binary_mass, "total_binary_mass")
    distance = _finite_real(separation, "separation")

    if mass <= 0.0 or distance <= 0.0:
        raise CompanionExperimentError(
            "Total mass and separation must be strictly positive."
        )

    return math.sqrt(mass / distance**3)


def gravitational_wave_frequency(
    orbital_frequency: float,
) -> float:
    """
    Return the dominant quadrupolar GW frequency.

    f_GW = Omega / pi.
    """
    omega = _finite_real(orbital_frequency, "orbital_frequency")

    if omega < 0.0:
        raise CompanionExperimentError(
            "Orbital angular frequency must be non-negative."
        )

    return omega / math.pi


def orbital_period(angular_frequency: float) -> float:
    """Return P = 2 pi / Omega."""
    omega = _finite_real(angular_frequency, "angular_frequency")

    if omega <= 0.0:
        raise CompanionExperimentError(
            "Angular frequency must be strictly positive."
        )

    return 2.0 * math.pi / omega


def barycentric_radii(
    black_hole_mass: float,
    neutron_star_mass: float,
    separation: float,
) -> tuple[float, float]:
    """
    Return distances from the centre of mass.

    Returns (r_BH, r_NS), with:
        r_BH = d M_NS / M
        r_NS = d M_BH / M
    """
    m_bh = _finite_real(black_hole_mass, "black_hole_mass")
    m_ns = _finite_real(neutron_star_mass, "neutron_star_mass")
    distance = _finite_real(separation, "separation")
    total = total_mass(m_bh, m_ns)

    if distance <= 0.0:
        raise CompanionExperimentError(
            "Separation must be strictly positive."
        )

    r_bh = distance * m_ns / total
    r_ns = distance * m_bh / total

    return r_bh, r_ns


def barycentric_radii_and_speeds(
    black_hole_mass: float,
    neutron_star_mass: float,
    separation: float,
) -> tuple[float, float, float, float]:
    """
    Return barycentric radii and Newtonian orbital speeds.

    Tuple order:
        r_BH, r_NS, v_BH, v_NS.
    """
    omega = orbital_angular_frequency(
        total_mass(black_hole_mass, neutron_star_mass),
        separation,
    )
    r_bh, r_ns = barycentric_radii(
        black_hole_mass,
        neutron_star_mass,
        separation,
    )

    return r_bh, r_ns, omega * r_bh, omega * r_ns


def neutron_star_compactness(
    neutron_star_mass: float,
    neutron_star_radius: float,
) -> float:
    """Return C = M_NS / R_NS."""
    mass = _finite_real(neutron_star_mass, "neutron_star_mass")
    radius = _finite_real(neutron_star_radius, "neutron_star_radius")

    if mass <= 0.0 or radius <= 0.0:
        raise CompanionExperimentError(
            "Neutron-star mass and radius must be strictly positive."
        )

    return mass / radius


def black_hole_schwarzschild_radius(black_hole_mass: float) -> float:
    """Return the Schwarzschild radius r_s = 2 M_BH."""
    mass = _finite_real(black_hole_mass, "black_hole_mass")

    if mass <= 0.0:
        raise CompanionExperimentError(
            "Black-hole mass must be strictly positive."
        )

    return 2.0 * mass


def tidal_strength_scale(
    black_hole_mass: float,
    separation: float,
) -> float:
    """
    Return the Newtonian tidal-field scale M_BH / d^3.

    This is not a dimensionless tidal deformability or a stellar
    deformation calculation.
    """
    mass = _finite_real(black_hole_mass, "black_hole_mass")
    distance = _finite_real(separation, "separation")

    if mass <= 0.0 or distance <= 0.0:
        raise CompanionExperimentError(
            "Black-hole mass and separation must be strictly positive."
        )

    return mass / distance**3


def run_companion_only(
    parameters: CompanionParameters,
) -> CompanionExperimentResult:
    """Execute the Newtonian companion baseline experiment."""
    if not isinstance(parameters, CompanionParameters):
        raise TypeError(
            "parameters must be a CompanionParameters instance."
        )

    parameters.validate()

    m_bh = float(parameters.black_hole_mass)
    m_ns = float(parameters.neutron_star_mass)
    radius_ns = float(parameters.neutron_star_radius)
    distance = float(parameters.separation)
    spin = float(parameters.dimensionless_spin)

    total = total_mass(m_bh, m_ns)
    eta = symmetric_mass_ratio(m_bh, m_ns)
    omega = orbital_angular_frequency(total, distance)
    frequency = gravitational_wave_frequency(omega)
    period = orbital_period(omega)

    r_bh, r_ns, v_bh, v_ns = barycentric_radii_and_speeds(
        m_bh,
        m_ns,
        distance,
    )

    return CompanionExperimentResult(
        black_hole_mass=m_bh,
        neutron_star_mass=m_ns,
        neutron_star_radius=radius_ns,
        separation=distance,
        dimensionless_spin=spin,
        total_mass=total,
        mass_ratio=mass_ratio(m_bh, m_ns),
        symmetric_mass_ratio=eta,
        orbital_angular_frequency=omega,
        gravitational_wave_frequency=frequency,
        orbital_period=period,
        black_hole_barycentric_radius=r_bh,
        neutron_star_barycentric_radius=r_ns,
        black_hole_orbital_speed=v_bh,
        neutron_star_orbital_speed=v_ns,
        neutron_star_compactness=neutron_star_compactness(
            m_ns,
            radius_ns,
        ),
        black_hole_schwarzschild_radius=(
            black_hole_schwarzschild_radius(m_bh)
        ),
        tidal_strength_at_neutron_star=tidal_strength_scale(
            m_bh,
            distance,
        ),
    )


def run_self_tests() -> None:
    """Run algebraic and input-validation tests."""
    parameters = CompanionParameters(
        black_hole_mass=10.0,
        neutron_star_mass=1.4,
        neutron_star_radius=0.2,
        separation=20.0,
        dimensionless_spin=0.5,
    )
    result = run_companion_only(parameters)

    total = 11.4
    assert math.isclose(result.total_mass, total)
    assert math.isclose(result.mass_ratio, 0.14)
    assert math.isclose(
        result.symmetric_mass_ratio,
        10.0 * 1.4 / total**2,
    )
    assert math.isclose(
        result.orbital_angular_frequency,
        math.sqrt(total / 20.0**3),
    )
    assert math.isclose(
        result.gravitational_wave_frequency,
        result.orbital_angular_frequency / math.pi,
    )
    assert math.isclose(
        result.orbital_period,
        2.0 * math.pi / result.orbital_angular_frequency,
    )

    assert math.isclose(
        result.black_hole_barycentric_radius
        + result.neutron_star_barycentric_radius,
        parameters.separation,
    )
    assert math.isclose(
        parameters.black_hole_mass
        * result.black_hole_barycentric_radius,
        parameters.neutron_star_mass
        * result.neutron_star_barycentric_radius,
    )
    assert math.isclose(
        result.black_hole_orbital_speed
        / result.neutron_star_orbital_speed,
        result.black_hole_barycentric_radius
        / result.neutron_star_barycentric_radius,
    )
    assert math.isclose(result.neutron_star_compactness, 7.0)
    assert math.isclose(result.black_hole_schwarzschild_radius, 20.0)
    assert math.isclose(
        result.tidal_strength_at_neutron_star,
        10.0 / 20.0**3,
    )

    for invalid in (
        {"black_hole_mass": 0.0},
        {"neutron_star_mass": -1.0},
        {"neutron_star_radius": 0.0},
        {"separation": 0.1},
        {"dimensionless_spin": 1.1},
        {"dimensionless_spin": float("nan")},
    ):
        values = {
            "black_hole_mass": 10.0,
            "neutron_star_mass": 1.4,
            "neutron_star_radius": 0.2,
            "separation": 20.0,
            "dimensionless_spin": 0.0,
        }
        values.update(invalid)

        try:
            CompanionParameters(**values)
        except CompanionExperimentError:
            pass
        else:
            raise AssertionError(
                f"Invalid parameters were accepted: {invalid}"
            )

    assert math.isclose(
        barycentric_radii(10.0, 1.4, 20.0)[0],
        20.0 * 1.4 / 11.4,
    )


if __name__ == "__main__":
    run_self_tests()
    print("companion_only.py: self-tests passed.")
