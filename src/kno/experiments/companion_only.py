cd ~/projets/KERR-NEUTRON-OBSERVATORY
cat > src/kno/experiments/companion_only.py <<'PY'
from __future__ import annotations

from dataclasses import dataclass
import math


class CompanionExperimentError(ValueError):
    """Raised when companion-experiment parameters are invalid."""


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise CompanionExperimentError(f"{name} must be a real number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CompanionExperimentError(
            f"{name} must be a real number."
        ) from exc
    if not math.isfinite(result):
        raise CompanionExperimentError(f"{name} must be finite.")
    return result


@dataclass(frozen=True, slots=True)
class CompanionParameters:
    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    separation: float
    dimensionless_spin: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "black_hole_mass",
            "neutron_star_mass",
            "neutron_star_radius",
            "separation",
            "dimensionless_spin",
        ):
            _finite(getattr(self, name), name)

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
        self.__post_init__()


@dataclass(frozen=True, slots=True)
class CompanionExperimentResult:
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
    m_bh = _finite(black_hole_mass, "black_hole_mass")
    m_ns = _finite(neutron_star_mass, "neutron_star_mass")
    if m_bh <= 0.0 or m_ns <= 0.0:
        raise CompanionExperimentError(
            "Component masses must be finite and strictly positive."
        )
    return m_bh + m_ns


def mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    m_bh = _finite(black_hole_mass, "black_hole_mass")
    m_ns = _finite(neutron_star_mass, "neutron_star_mass")
    if m_bh <= 0.0 or m_ns <= 0.0:
        raise CompanionExperimentError(
            "Component masses must be finite and strictly positive."
        )
    return m_ns / m_bh


def symmetric_mass_ratio(
    black_hole_mass: float,
    neutron_star_mass: float,
) -> float:
    total = total_mass(black_hole_mass, neutron_star_mass)
    return (
        black_hole_mass / total
        * neutron_star_mass / total
    )


def orbital_angular_frequency(
    total_binary_mass: float,
    separation: float,
) -> float:
    mass = _finite(total_binary_mass, "total_binary_mass")
    distance = _finite(separation, "separation")
    if mass <= 0.0 or distance <= 0.0:
        raise CompanionExperimentError(
            "Total mass and separation must be finite and positive."
        )
    return math.sqrt(mass / distance**3)


def gravitational_wave_frequency(orbital_frequency: float) -> float:
    omega = _finite(orbital_frequency, "orbital_frequency")
    if omega < 0.0:
        raise CompanionExperimentError(
            "Orbital angular frequency must be non-negative."
        )
    return omega / math.pi


def orbital_period(angular_frequency: float) -> float:
    omega = _finite(angular_frequency, "angular_frequency")
    if omega <= 0.0:
        raise CompanionExperimentError(
            "Angular frequency must be finite and strictly positive."
        )
    return 2.0 * math.pi / omega


def barycentric_radii(
    black_hole_mass: float,
    neutron_star_mass: float,
    separation: float,
) -> tuple[float, float]:
    total = total_mass(black_hole_mass, neutron_star_mass)
    distance = _finite(separation, "separation")
    if distance <= 0.0:
        raise CompanionExperimentError(
            "Separation must be strictly positive."
        )
    r_bh = distance * neutron_star_mass / total
    r_ns = distance * black_hole_mass / total
    return r_bh, r_ns


def barycentric_radii_and_speeds(
    black_hole_mass: float,
    neutron_star_mass: float,
    separation: float,
) -> tuple[float, float, float, float]:
    total = total_mass(black_hole_mass, neutron_star_mass)
    omega = orbital_angular_frequency(total, separation)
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
    mass = _finite(neutron_star_mass, "neutron_star_mass")
    radius = _finite(neutron_star_radius, "neutron_star_radius")
    if mass <= 0.0 or radius <= 0.0:
        raise CompanionExperimentError(
            "Neutron-star mass and radius must be strictly positive."
        )
    return mass / radius


def black_hole_schwarzschild_radius(black_hole_mass: float) -> float:
    mass = _finite(black_hole_mass, "black_hole_mass")
    if mass <= 0.0:
        raise CompanionExperimentError(
            "Black-hole mass must be strictly positive."
        )
    return 2.0 * mass


def tidal_strength_scale(
    black_hole_mass: float,
    separation: float,
) -> float:
    mass = _finite(black_hole_mass, "black_hole_mass")
    distance = _finite(separation, "separation")
    if mass <= 0.0 or distance <= 0.0:
        raise CompanionExperimentError(
            "Black-hole mass and separation must be strictly positive."
        )
    return mass / distance**3


def run_companion_only(
    parameters: CompanionParameters,
) -> CompanionExperimentResult:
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
            m_ns, radius_ns
        ),
        black_hole_schwarzschild_radius=(
            black_hole_schwarzschild_radius(m_bh)
        ),
        tidal_strength_at_neutron_star=tidal_strength_scale(
            m_bh, distance
        ),
    )


def run_self_tests() -> None:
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
        20.0,
    )
    assert math.isclose(
        10.0 * result.black_hole_barycentric_radius,
        1.4 * result.neutron_star_barycentric_radius,
    )
    assert math.isclose(result.neutron_star_compactness, 7.0)
    assert math.isclose(result.black_hole_schwarzschild_radius, 20.0)
    assert math.isclose(
        result.tidal_strength_at_neutron_star,
        10.0 / 20.0**3,
    )

    invalid_cases = (
        {"black_hole_mass": 0.0},
        {"neutron_star_mass": -1.0},
        {"neutron_star_radius": 0.0},
        {"separation": 0.1},
        {"dimensionless_spin": 1.1},
        {"dimensionless_spin": float("nan")},
    )

    for changes in invalid_cases:
        values = {
            "black_hole_mass": 10.0,
            "neutron_star_mass": 1.4,
            "neutron_star_radius": 0.2,
            "separation": 20.0,
            "dimensionless_spin": 0.0,
        }
        values.update(changes)
        try:
            CompanionParameters(**values)
        except CompanionExperimentError:
            continue
        raise AssertionError(
            f"Invalid parameters were accepted: {changes}"
        )


if __name__ == "__main__":
    run_self_tests()
    print("companion_only.py: self-tests passed.")
PY
python -m py_compile src/kno/experiments/companion_only.py &&
PYTHONPATH=src python src/kno/experiments/companion_only.py
