
"""
Baseline Kerr experiment for KERR_NEUTRON_OBSERVATORY.

The Kerr geometry is delegated to kno.spacetime.kerr_metric.
This module retains the E0 experiment parameters, circular-orbit
kinematics, four-velocity and normalization diagnostics.

Conventions
-----------
- Geometrized units: G = c = 1.
- Metric signature: (-, +, +, +).
- Boyer-Lindquist coordinates: (t, r, theta, phi).
- Black-hole mass M > 0.
- Dimensionless spin: a_star = a / M, |a_star| <= 1.
- Circular geodesics are equatorial.
- Orbital stability is not enforced.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from kno.spacetime.kerr_metric import (
    KerrParameters,
    ergosurface_radius as _shared_ergosurface_radius,
    inner_horizon_radius as _shared_inner_horizon_radius,
    metric as _shared_metric,
    outer_horizon_radius as _shared_outer_horizon_radius,
)


class BaselineKerrError(ValueError):
    """Raised when baseline Kerr parameters or calculations are invalid."""


def _finite_float(value: float, name: str) -> float:
    """Convert a scalar to float and require a finite value."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BaselineKerrError(f"{name} must be a finite number.") from exc

    if not math.isfinite(result):
        raise BaselineKerrError(f"{name} must be finite.")

    return result


def _shared_parameters(mass: float, spin_parameter: float) -> KerrParameters:
    """Build validated parameters using the shared Kerr implementation."""
    mass_value = _finite_float(mass, "Mass")
    spin_value = _finite_float(spin_parameter, "Spin parameter")

    try:
        return KerrParameters(M=mass_value, a=spin_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BaselineKerrError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class KerrBaselineParameters:
    """Physical parameters defining the baseline Kerr scenario."""

    mass: float
    dimensionless_spin: float
    radius: float
    prograde: bool = True
    theta: float = math.pi / 2.0

    def __post_init__(self) -> None:
        mass = _finite_float(self.mass, "Mass")
        spin = _finite_float(self.dimensionless_spin, "Dimensionless spin")
        radius = _finite_float(self.radius, "Radius")
        theta = _finite_float(self.theta, "Polar angle theta")

        if mass <= 0.0:
            raise BaselineKerrError(
                "Black-hole mass must be strictly positive."
            )

        if abs(spin) > 1.0:
            raise BaselineKerrError(
                "Dimensionless spin must belong to [-1, 1]."
            )

        if radius <= 0.0:
            raise BaselineKerrError(
                "Radius must be strictly positive."
            )

        if not 0.0 <= theta <= math.pi:
            raise BaselineKerrError(
                "Polar angle theta must belong to [0, pi]."
            )

        if not isinstance(self.prograde, bool):
            raise BaselineKerrError(
                "prograde must be a boolean."
            )

        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "dimensionless_spin", spin)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "theta", theta)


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

    The public return order is (inner, outer).
    The calculations are delegated to the shared Kerr module.
    """
    params = _shared_parameters(mass, spin_parameter)

    try:
        inner = _shared_inner_horizon_radius(params)
        outer = _shared_outer_horizon_radius(params)
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(str(exc)) from exc

    return float(inner), float(outer)


def ergosurface_radius(
    mass: float,
    spin_parameter: float,
    theta: float,
) -> float:
    """Return the outer stationary-limit surface radius."""
    params = _shared_parameters(mass, spin_parameter)
    theta_value = _finite_float(theta, "Polar angle theta")

    if not 0.0 <= theta_value <= math.pi:
        raise BaselineKerrError(
            "Polar angle must belong to [0, pi]."
        )

    try:
        return float(
            _shared_ergosurface_radius(theta_value, params)
        )
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(str(exc)) from exc


def circular_orbit_angular_velocity(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """
    Return dphi/dt for an equatorial circular Kerr geodesic.

    Omega = s sqrt(M) / (r^(3/2) + s a sqrt(M)),
    where s = +1 for prograde and -1 for retrograde motion.
    """
    mass_value = _finite_float(mass, "Mass")
    radius_value = _finite_float(radius, "Radius")
    spin_value = _finite_float(spin_parameter, "Spin parameter")

    _shared_parameters(mass_value, spin_value)

    if mass_value <= 0.0 or radius_value <= 0.0:
        raise BaselineKerrError(
            "Mass and radius must be strictly positive."
        )

    if not isinstance(prograde, bool):
        raise BaselineKerrError("prograde must be a boolean.")

    sign = 1.0 if prograde else -1.0

    denominator = (
        radius_value**1.5
        + sign * spin_value * math.sqrt(mass_value)
    )

    if not math.isfinite(denominator) or denominator <= 0.0:
        raise BaselineKerrError(
            "Circular-orbit angular velocity is undefined."
        )

    return sign * math.sqrt(mass_value) / denominator


def circular_orbit_time_dilation(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """
    Return d(tau)/dt for an equatorial circular Kerr geodesic.

    (d tau / dt)^2 =
        1 - 3M/r + 2 s a sqrt(M)/r^(3/2)

    A strictly positive radicand is required for a timelike orbit.
    """
    mass_value = _finite_float(mass, "Mass")
    radius_value = _finite_float(radius, "Radius")
    spin_value = _finite_float(spin_parameter, "Spin parameter")

    _shared_parameters(mass_value, spin_value)

    if mass_value <= 0.0 or radius_value <= 0.0:
        raise BaselineKerrError(
            "Mass and radius must be strictly positive."
        )

    if not isinstance(prograde, bool):
        raise BaselineKerrError("prograde must be a boolean.")

    sign = 1.0 if prograde else -1.0

    radicand = (
        1.0
        - 3.0 * mass_value / radius_value
        + (
            2.0
            * sign
            * spin_value
            * math.sqrt(mass_value)
            / radius_value**1.5
        )
    )

    if not math.isfinite(radicand) or radicand <= 0.0:
        raise BaselineKerrError(
            "The selected circular orbit is not timelike."
        )

    return math.sqrt(radicand)


def _equatorial_metric_components(
    mass: float,
    spin_parameter: float,
    radius: float,
) -> tuple[float, float, float]:
    """
    Return g_tt, g_tphi and g_phiphi at theta = pi/2.

    The metric tensor is obtained from the shared Kerr implementation.
    Its signature is (-, +, +, +).
    """
    params = _shared_parameters(mass, spin_parameter)
    radius_value = _finite_float(radius, "Radius")

    if radius_value <= 0.0:
        raise BaselineKerrError(
            "Radius must be strictly positive."
        )

    try:
        tensor = _shared_metric(
            radius_value,
            math.pi / 2.0,
            params,
        )
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(str(exc)) from exc

    return (
        float(tensor[0, 0]),
        float(tensor[0, 3]),
        float(tensor[3, 3]),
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

    Coordinate order: (t, r, theta, phi).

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

    The selected circular orbit must lie outside the outer event
    horizon. Orbital stability is not enforced.
    """
    if not isinstance(parameters, KerrBaselineParameters):
        raise BaselineKerrError(
            "parameters must be KerrBaselineParameters."
        )

    mass = parameters.mass
    a_star = parameters.dimensionless_spin
    radius = parameters.radius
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
    inner, outer = horizon_radii(mass, 0.0)
    assert math.isclose(inner, 0.0, abs_tol=1e-14)
    assert math.isclose(outer, 2.0, rel_tol=1e-14)

    # Extremal Kerr horizon.
    inner, outer = horizon_radii(mass, 1.0)
    assert math.isclose(inner, 1.0, rel_tol=1e-14)
    assert math.isclose(outer, 1.0, rel_tol=1e-14)

    # Schwarzschild equatorial ergosurface.
    assert math.isclose(
        ergosurface_radius(1.0, 0.0, math.pi / 2.0),
        2.0,
        rel_tol=1e-14,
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
        rel_tol=1e-14,
    )

    dilation = circular_orbit_time_dilation(
        1.0,
        10.0,
        0.0,
    )
    assert math.isclose(
        dilation,
        math.sqrt(0.7),
        rel_tol=1e-14,
    )

    # Schwarzschild normalization.
    schwarzschild = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.0,
            radius=10.0,
        )
    )
    assert schwarzschild.normalization_residual < 1e-12

    # Rotating Kerr normalization, prograde.
    prograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.5,
            radius=10.0,
        )
    )
    assert prograde.outside_outer_horizon
    assert prograde.normalization_residual < 1e-12

    # Rotating Kerr normalization, retrograde.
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

    # The shared metric must use the (-, +, +, +) convention.
    g_tt, _, _ = _equatorial_metric_components(
        1.0,
        0.5,
        10.0,
    )
    assert g_tt < 0.0

    # Reject invalid inputs.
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
