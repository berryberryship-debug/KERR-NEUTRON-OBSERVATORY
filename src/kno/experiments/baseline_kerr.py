
"""
Baseline Kerr experiment for KERR_NEUTRON_OBSERVATORY.

This module defines a reproducible baseline experiment in a
stationary Kerr spacetime.

The baseline isolates the spacetime geometry and observer
kinematics before introducing binary dynamics, gravitational-wave
signals, quantum channels, or coupled reconstruction.

Implemented quantities
----------------------
- Kerr horizon radii;
- ergosurface radius;
- equatorial circular-orbit angular velocity;
- equatorial circular-orbit time-dilation factor;
- observer four-velocity for a prograde or retrograde
  equatorial circular geodesic;
- normalization residual of the four-velocity;
- basic physical-domain checks.

Conventions
-----------
- Geometrized units: G = c = 1.
- Metric signature: (-, +, +, +).
- Boyer-Lindquist coordinates: (t, r, theta, phi).
- Black-hole mass M > 0.
- Dimensionless spin: a_star = a / M, with |a_star| <= 1.
- Circular geodesics are restricted to the equatorial plane.
- The circular-orbit formulas apply outside the relevant
  innermost stable circular orbit only if the orbit is required
  to be stable. This module does not enforce that condition.

This module does not integrate trajectories, propagate photons,
model detectors, or reconstruct spacetime from observations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class BaselineKerrError(ValueError):
    """Raised when baseline Kerr parameters are invalid."""


@dataclass(frozen=True, slots=True)
class KerrBaselineParameters:
    """Physical parameters defining the baseline Kerr scenario."""

    mass: float
    dimensionless_spin: float
    radius: float
    prograde: bool = True
    theta: float = math.pi / 2.0

    def __post_init__(self) -> None:
        values = (
            self.mass,
            self.dimensionless_spin,
            self.radius,
            self.theta,
        )

        if not all(math.isfinite(float(value)) for value in values):
            raise BaselineKerrError(
                "All numerical parameters must be finite."
            )

        if self.mass <= 0.0:
            raise BaselineKerrError(
                "Black-hole mass must be strictly positive."
            )

        if abs(self.dimensionless_spin) > 1.0:
            raise BaselineKerrError(
                "Dimensionless spin must belong to [-1, 1]."
            )

        if self.radius <= 0.0:
            raise BaselineKerrError(
                "Radius must be strictly positive."
            )

        if not 0.0 <= self.theta <= math.pi:
            raise BaselineKerrError(
                "Polar angle theta must belong to [0, pi]."
            )

        if not isinstance(self.prograde, bool):
            raise BaselineKerrError(
                "prograde must be a boolean."
            )


@dataclass(frozen=True, slots=True)
class KerrBaselineResult:
    """Computed observables for the baseline Kerr scenario."""

    mass: float
    spin_parameter: float
    dimensionless_spin: float
    radius: float
    horizon_outer: float
    horizon_inner: float
    ergosurface_radius: float
    angular_velocity: float
    time_dilation_factor: float
    four_velocity: tuple[float, float, float, float]
    normalization_residual: float
    orbit_direction: str
    outside_outer_horizon: bool


def horizon_radii(
    mass: float,
    spin_parameter: float,
) -> tuple[float, float]:
    """
    Return inner and outer Kerr horizon radii.

    r_± = M ± sqrt(M² - a²)
    """

    if not math.isfinite(mass) or mass <= 0.0:
        raise BaselineKerrError(
            "Mass must be finite and strictly positive."
        )

    if not math.isfinite(spin_parameter):
        raise BaselineKerrError(
            "Spin parameter must be finite."
        )

    if abs(spin_parameter) > mass:
        raise BaselineKerrError(
            "Kerr spin parameter must satisfy |a| <= M."
        )

    discriminant = max(
        0.0,
        mass**2 - spin_parameter**2,
    )

    root = math.sqrt(discriminant)

    return (
        mass - root,
        mass + root,
    )


def ergosurface_radius(
    mass: float,
    spin_parameter: float,
    theta: float,
) -> float:
    """
    Return the outer stationary-limit surface radius.

    r_ergo = M + sqrt(M² - a² cos²(theta))
    """

    if not all(
        math.isfinite(value)
        for value in (mass, spin_parameter, theta)
    ):
        raise BaselineKerrError(
            "Ergosurface parameters must be finite."
        )

    if mass <= 0.0:
        raise BaselineKerrError(
            "Mass must be strictly positive."
        )

    if abs(spin_parameter) > mass:
        raise BaselineKerrError(
            "Spin parameter must satisfy |a| <= M."
        )

    if not 0.0 <= theta <= math.pi:
        raise BaselineKerrError(
            "Polar angle must belong to [0, pi]."
        )

    discriminant = (
        mass**2
        - spin_parameter**2 * math.cos(theta)**2
    )

    return mass + math.sqrt(max(0.0, discriminant))


def _coordinate_orbit_sign(
    spin_parameter: float,
    *,
    prograde: bool,
) -> float:
    """Sens orbital dans la coordonnée azimutale phi.

    prograde=True signifie une orbite dans le sens de rotation
    du trou noir, indépendamment du signe de son paramètre a.
    """

    direction = 1.0 if prograde else -1.0

    if spin_parameter == 0.0:
        return direction

    return direction * math.copysign(1.0, spin_parameter)


def circular_orbit_angular_velocity(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """Vitesse angulaire d'une géodésique circulaire équatoriale.

    prograde=True : orbite dans le sens du spin du trou noir.
    prograde=False : orbite dans le sens opposé.
    """

    if not all(
        math.isfinite(value)
        for value in (mass, radius, spin_parameter)
    ):
        raise BaselineKerrError(
            "Circular-orbit parameters must be finite."
        )

    if mass <= 0.0 or radius <= 0.0:
        raise BaselineKerrError(
            "Mass and radius must be strictly positive."
        )

    if abs(spin_parameter) > mass:
        raise BaselineKerrError(
            "Spin parameter must satisfy |a| <= M."
        )

    if not isinstance(prograde, bool):
        raise BaselineKerrError(
            "prograde must be a boolean."
        )

    sign = _coordinate_orbit_sign(
        spin_parameter,
        prograde=prograde,
    )

    denominator = (
        radius ** 1.5
        + sign * spin_parameter * math.sqrt(mass)
    )

    if denominator <= 0.0:
        raise BaselineKerrError(
            "Circular-orbit angular velocity is undefined."
        )

    return sign * math.sqrt(mass) / denominator


def circular_orbit_time_dilation(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """Facteur d(tau)/dt pour une géodésique circulaire équatoriale."""

    if not all(
        math.isfinite(value)
        for value in (mass, radius, spin_parameter)
    ):
        raise BaselineKerrError(
            "Time-dilation parameters must be finite."
        )

    if mass <= 0.0 or radius <= 0.0:
        raise BaselineKerrError(
            "Mass and radius must be strictly positive."
        )

    if abs(spin_parameter) > mass:
        raise BaselineKerrError(
            "Spin parameter must satisfy |a| <= M."
        )

    if not isinstance(prograde, bool):
        raise BaselineKerrError(
            "prograde must be a boolean."
        )

    sign = _coordinate_orbit_sign(
        spin_parameter,
        prograde=prograde,
    )

    spin_term = (
        sign * spin_parameter * math.sqrt(mass)
        / radius ** 1.5
    )

    radicand = (
        1.0
        - 3.0 * mass / radius
        + 2.0 * spin_term
    )

    denominator = 1.0 + spin_term

    if radicand <= 0.0 or denominator <= 0.0:
        raise BaselineKerrError(
            "The selected circular orbit is not timelike."
        )

    return math.sqrt(radicand) / denominator


def _equatorial_metric_components(
    mass: float,
    spin_parameter: float,
    radius: float,
) -> tuple[float, float, float]:
    """
    Return g_tt, g_tphi and g_phiphi at the equatorial plane.

    Boyer-Lindquist coordinates and signature (-, +, +, +).
    """

    if mass <= 0.0 or radius <= 0.0:
        raise BaselineKerrError(
            "Mass and radius must be strictly positive."
        )

    if abs(spin_parameter) > mass:
        raise BaselineKerrError(
            "Spin parameter must satisfy |a| <= M."
        )

    g_tt = -(1.0 - 2.0 * mass / radius)

    g_tphi = -2.0 * mass * spin_parameter / radius

    g_phiphi = (
        radius**2
        + spin_parameter**2
        + 2.0 * mass * spin_parameter**2 / radius
    )

    return (
        g_tt,
        g_tphi,
        g_phiphi,
    )


def circular_orbit_four_velocity(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> tuple[float, float, float, float]:
    """
    Return the normalized circular-geodesic four-velocity.

    Coordinates:
        (t, r, theta, phi)

    For a circular equatorial orbit:
        u^r = 0
        u^theta = 0
        u^phi = Omega * u^t
        u^t = dt/dtau
    """

    omega = circular_orbit_angular_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=prograde,
    )

    dilation = circular_orbit_time_dilation(
        mass,
        radius,
        spin_parameter,
        prograde=prograde,
    )

    u_t = 1.0 / dilation
    u_phi = omega * u_t

    return (
        u_t,
        0.0,
        0.0,
        u_phi,
    )


def evaluate_baseline_kerr(
    parameters: KerrBaselineParameters,
) -> KerrBaselineResult:
    """
    Evaluate the isolated Kerr baseline scenario.

    The selected circular orbit must lie outside the outer
    event horizon. This routine does not require it to be stable.
    """

    if not isinstance(parameters, KerrBaselineParameters):
        raise BaselineKerrError(
            "parameters must be KerrBaselineParameters."
        )

    mass = float(parameters.mass)
    a_star = float(parameters.dimensionless_spin)
    radius = float(parameters.radius)

    spin_parameter = a_star * mass

    r_inner, r_outer = horizon_radii(
        mass,
        spin_parameter,
    )

    outside_horizon = radius > r_outer

    if not outside_horizon:
        raise BaselineKerrError(
            "Circular observer must be outside the outer horizon."
        )

    omega = circular_orbit_angular_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    dilation = circular_orbit_time_dilation(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    four_velocity = circular_orbit_four_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    g_tt, g_tphi, g_phiphi = _equatorial_metric_components(
        mass,
        spin_parameter,
        radius,
    )

    u_t, _, _, u_phi = four_velocity

    norm = (
        g_tt * u_t**2
        + 2.0 * g_tphi * u_t * u_phi
        + g_phiphi * u_phi**2
    )

    normalization_residual = abs(norm + 1.0)

    r_ergo = ergosurface_radius(
        mass,
        spin_parameter,
        parameters.theta,
    )

    return KerrBaselineResult(
        mass=mass,
        spin_parameter=spin_parameter,
        dimensionless_spin=a_star,
        radius=radius,
        horizon_outer=r_outer,
        horizon_inner=r_inner,
        ergosurface_radius=r_ergo,
        angular_velocity=omega,
        time_dilation_factor=dilation,
        four_velocity=four_velocity,
        normalization_residual=normalization_residual,
        orbit_direction=(
            "prograde" if parameters.prograde else "retrograde"
        ),
        outside_outer_horizon=outside_horizon,
    )


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

    mass = 1.0

    # Schwarzschild horizon.
    inner, outer = horizon_radii(
        mass,
        0.0,
    )

    assert math.isclose(inner, 0.0)
    assert math.isclose(outer, 2.0)

    # Extremal Kerr horizon.
    inner, outer = horizon_radii(
        mass,
        1.0,
    )

    assert math.isclose(inner, 1.0)
    assert math.isclose(outer, 1.0)

    # Schwarzschild equatorial ergosurface.
    assert math.isclose(
        ergosurface_radius(1.0, 0.0, math.pi / 2.0),
        2.0,
    )

    # Schwarzschild circular orbit at r = 10M.
    omega = circular_orbit_angular_velocity(
        1.0,
        10.0,
        0.0,
    )

    assert math.isclose(
        omega,
        1.0 / (10.0**1.5),
    )

    dilation = circular_orbit_time_dilation(
        1.0,
        10.0,
        0.0,
    )

    assert math.isclose(
        dilation,
        math.sqrt(0.7),
    )

    # Normalization of the circular four-velocity.
    result = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.5,
            radius=10.0,
        )
    )

    assert result.outside_outer_horizon
    assert result.normalization_residual < 1e-12

    # Retrograde orbit remains timelike at this radius.
    retrograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.5,
            radius=10.0,
            prograde=False,
        )
    )

    assert retrograde.orbit_direction == "retrograde"
    assert retrograde.normalization_residual < 1e-12

    # Spin negatif : l'orbite prograde suit la rotation du trou noir.
    negative_prograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=-0.5,
            radius=10.0,
            prograde=True,
        )
    )
    assert negative_prograde.angular_velocity < 0.0
    assert negative_prograde.normalization_residual < 1e-12

    # Spin négatif : l'orbite rétrograde tourne dans le sens opposé.
    negative_retrograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=-0.5,
            radius=10.0,
            prograde=False,
        )
    )
    assert negative_retrograde.angular_velocity > 0.0
    assert negative_retrograde.orbit_direction == "retrograde"
    assert negative_retrograde.normalization_residual < 1e-12

    # Reject a radius inside the outer horizon.
    invalid_calls = (
        lambda: evaluate_baseline_kerr(
            KerrBaselineParameters(
                mass=1.0,
                dimensionless_spin=0.5,
                radius=1.0,
            )
        ),
        lambda: KerrBaselineParameters(
            mass=0.0,
            dimensionless_spin=0.0,
            radius=10.0,
        ),
        lambda: KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=1.1,
            radius=10.0,
        ),
        lambda: circular_orbit_time_dilation(
            1.0,
            2.0,
            0.0,
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except BaselineKerrError:
            pass
        else:
            raise AssertionError(
                "Invalid baseline Kerr input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("baseline_kerr.py: self-tests passed.")
