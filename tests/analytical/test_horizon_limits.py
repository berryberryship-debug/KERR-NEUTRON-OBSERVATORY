
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analytical tests for Kerr horizon limits.

Module tested:
    kno.spacetime.horizon_geometry

Scope:
    - Schwarzschild limit;
    - extremal Kerr limit;
    - subextremal Kerr geometry;
    - horizon root identities;
    - horizon area identity;
    - stationary-limit surface;
    - ergoregion boundaries;
    - surface gravity and angular velocity;
    - parameter-domain validation.

These tests concern the analytical Kerr expressions.
They do not validate perturbed metrics or numerical
spacetime reconstruction.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kno.spacetime.kerr_metric import KerrParameters

from kno.spacetime.horizon_geometry import (
    HorizonGeometry,
    delta_function,
    dimensionless_spin,
    extremality_parameter,
    horizon_angular_velocity,
    horizon_area,
    horizon_geometry,
    horizon_separation,
    horizon_surface_gravity,
    inner_horizon_radius,
    is_extremal,
    is_inside_ergoregion,
    outer_horizon_radius,
    stationary_limit_radius,
    validate_parameters,
    verify_area_identity,
    verify_horizon_roots,
)


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def schwarzschild() -> KerrParameters:
    return KerrParameters(M=1.0, a=0.0)


@pytest.fixture
def subextremal_kerr() -> KerrParameters:
    return KerrParameters(M=1.0, a=0.8)


@pytest.fixture
def extremal_kerr() -> KerrParameters:
    return KerrParameters(M=1.0, a=1.0)


# ---------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mass,spin",
    [
        (0.0, 0.0),
        (-1.0, 0.0),
        (1.0, 1.01),
        (1.0, -1.01),
        (np.nan, 0.0),
        (np.inf, 0.0),
        (1.0, np.nan),
        (1.0, np.inf),
    ],
)
def test_invalid_kerr_parameters_are_rejected(
    mass: float,
    spin: float,
) -> None:
    params = KerrParameters(M=mass, a=spin)

    with pytest.raises(ValueError):
        validate_parameters(params)


def test_valid_subextremal_parameters_are_accepted(
    subextremal_kerr: KerrParameters,
) -> None:
    validate_parameters(subextremal_kerr)


def test_valid_extremal_parameters_are_accepted(
    extremal_kerr: KerrParameters,
) -> None:
    validate_parameters(extremal_kerr)


# ---------------------------------------------------------------------
# Dimensionless spin and extremality
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mass,spin,expected",
    [
        (1.0, 0.0, 0.0),
        (1.0, 0.5, 0.5),
        (2.0, 1.0, 0.5),
        (2.0, -1.0, -0.5),
        (3.0, 3.0, 1.0),
        (3.0, -3.0, -1.0),
    ],
)
def test_dimensionless_spin(
    mass: float,
    spin: float,
    expected: float,
) -> None:
    params = KerrParameters(M=mass, a=spin)

    assert math.isclose(
        dimensionless_spin(params),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_extremality_parameter_schwarzschild(
    schwarzschild: KerrParameters,
) -> None:
    assert extremality_parameter(schwarzschild) == 1.0


def test_extremality_parameter_extremal(
    extremal_kerr: KerrParameters,
) -> None:
    assert extremality_parameter(extremal_kerr) == 0.0


def test_extremality_parameter_subextremal(
    subextremal_kerr: KerrParameters,
) -> None:
    expected = math.sqrt(1.0 - 0.8**2)

    assert math.isclose(
        extremality_parameter(subextremal_kerr),
        expected,
        rel_tol=1e-14,
    )


@pytest.mark.parametrize(
    "spin",
    [1.0, -1.0],
)
def test_both_extremal_spin_signs_are_recognized(
    spin: float,
) -> None:
    params = KerrParameters(M=1.0, a=spin)

    assert is_extremal(params)


def test_subextremal_black_hole_is_not_extremal(
    subextremal_kerr: KerrParameters,
) -> None:
    assert not is_extremal(subextremal_kerr)


def test_extremality_tolerance() -> None:
    params = KerrParameters(
        M=1.0,
        a=1.0 - 5e-13,
    )

    assert is_extremal(params, atol=1e-12)
    assert not is_extremal(params, atol=1e-14)


# ---------------------------------------------------------------------
# Schwarzschild analytical limit
# ---------------------------------------------------------------------

def test_schwarzschild_outer_horizon(
    schwarzschild: KerrParameters,
) -> None:
    assert outer_horizon_radius(schwarzschild) == 2.0


def test_schwarzschild_inner_horizon(
    schwarzschild: KerrParameters,
) -> None:
    assert inner_horizon_radius(schwarzschild) == 0.0


def test_schwarzschild_horizon_separation(
    schwarzschild: KerrParameters,
) -> None:
    assert horizon_separation(schwarzschild) == 2.0


def test_schwarzschild_horizon_area(
    schwarzschild: KerrParameters,
) -> None:
    expected = 16.0 * math.pi

    assert math.isclose(
        horizon_area(schwarzschild),
        expected,
        rel_tol=1e-14,
    )


def test_schwarzschild_angular_velocity_is_zero(
    schwarzschild: KerrParameters,
) -> None:
    assert horizon_angular_velocity(schwarzschild) == 0.0


def test_schwarzschild_surface_gravity(
    schwarzschild: KerrParameters,
) -> None:
    assert math.isclose(
        horizon_surface_gravity(schwarzschild),
        0.25,
        rel_tol=1e-14,
    )


def test_schwarzschild_stationary_limit_is_spherical(
    schwarzschild: KerrParameters,
) -> None:
    angles = np.linspace(0.0, math.pi, 101)

    radii = [
        stationary_limit_radius(float(theta), schwarzschild)
        for theta in angles
    ]

    assert np.allclose(radii, 2.0, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------
# Extremal Kerr analytical limit
# ---------------------------------------------------------------------

def test_extremal_horizons_coincide(
    extremal_kerr: KerrParameters,
) -> None:
    assert outer_horizon_radius(extremal_kerr) == 1.0
    assert inner_horizon_radius(extremal_kerr) == 1.0


def test_extremal_horizon_separation_is_zero(
    extremal_kerr: KerrParameters,
) -> None:
    assert horizon_separation(extremal_kerr) == 0.0


def test_extremal_surface_gravity_is_zero(
    extremal_kerr: KerrParameters,
) -> None:
    assert horizon_surface_gravity(extremal_kerr) == 0.0


def test_extremal_horizon_area(
    extremal_kerr: KerrParameters,
) -> None:
    expected = 8.0 * math.pi

    assert math.isclose(
        horizon_area(extremal_kerr),
        expected,
        rel_tol=1e-14,
    )


def test_extremal_angular_velocity(
    extremal_kerr: KerrParameters,
) -> None:
    expected = 0.5

    assert math.isclose(
        horizon_angular_velocity(extremal_kerr),
        expected,
        rel_tol=1e-14,
    )


def test_extremal_stationary_limit_at_equator(
    extremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        math.pi / 2.0,
        extremal_kerr,
    )

    assert math.isclose(radius, 2.0, abs_tol=1e-14)


def test_extremal_stationary_limit_at_pole(
    extremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        0.0,
        extremal_kerr,
    )

    assert math.isclose(radius, 1.0, abs_tol=1e-14)


# ---------------------------------------------------------------------
# Subextremal horizon radii
# ---------------------------------------------------------------------

def test_subextremal_horizon_radii(
    subextremal_kerr: KerrParameters,
) -> None:
    expected_outer = 1.0 + math.sqrt(1.0 - 0.8**2)
    expected_inner = 1.0 - math.sqrt(1.0 - 0.8**2)

    assert math.isclose(
        outer_horizon_radius(subextremal_kerr),
        expected_outer,
        rel_tol=1e-14,
    )

    assert math.isclose(
        inner_horizon_radius(subextremal_kerr),
        expected_inner,
        rel_tol=1e-14,
    )


def test_outer_horizon_is_outside_inner_horizon(
    subextremal_kerr: KerrParameters,
) -> None:
    assert (
        outer_horizon_radius(subextremal_kerr)
        > inner_horizon_radius(subextremal_kerr)
    )


def test_horizon_radii_sum_to_twice_mass(
    subextremal_kerr: KerrParameters,
) -> None:
    total = (
        outer_horizon_radius(subextremal_kerr)
        + inner_horizon_radius(subextremal_kerr)
    )

    assert math.isclose(
        total,
        2.0 * subextremal_kerr.M,
        rel_tol=1e-14,
    )


def test_horizon_radii_product_equals_spin_squared(
    subextremal_kerr: KerrParameters,
) -> None:
    product = (
        outer_horizon_radius(subextremal_kerr)
        * inner_horizon_radius(subextremal_kerr)
    )

    assert math.isclose(
        product,
        subextremal_kerr.a**2,
        rel_tol=1e-14,
    )


def test_horizon_separation_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    expected = 2.0 * math.sqrt(
        subextremal_kerr.M**2
        - subextremal_kerr.a**2
    )

    assert math.isclose(
        horizon_separation(subextremal_kerr),
        expected,
        rel_tol=1e-14,
    )


# ---------------------------------------------------------------------
# Delta function and horizon roots
# ---------------------------------------------------------------------

def test_delta_function_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    r = 4.0
    expected = (
        r**2
        - 2.0 * subextremal_kerr.M * r
        + subextremal_kerr.a**2
    )

    assert delta_function(r, subextremal_kerr) == expected


def test_outer_horizon_is_root_of_delta(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    assert math.isclose(
        delta_function(radius, subextremal_kerr),
        0.0,
        abs_tol=1e-14,
    )


def test_inner_horizon_is_root_of_delta(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = inner_horizon_radius(subextremal_kerr)

    assert math.isclose(
        delta_function(radius, subextremal_kerr),
        0.0,
        abs_tol=1e-14,
    )


def test_horizon_root_verification(
    subextremal_kerr: KerrParameters,
) -> None:
    assert verify_horizon_roots(subextremal_kerr)


def test_extremal_double_root(
    extremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(extremal_kerr)

    assert math.isclose(
        delta_function(radius, extremal_kerr),
        0.0,
        abs_tol=1e-14,
    )


def test_delta_rejects_non_finite_radius(
    subextremal_kerr: KerrParameters,
) -> None:
    for radius in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            delta_function(float(radius), subextremal_kerr)


# ---------------------------------------------------------------------
# Stationary-limit surface
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "theta",
    [0.0, math.pi],
)
def test_stationary_limit_coincides_with_outer_horizon_at_poles(
    theta: float,
    subextremal_kerr: KerrParameters,
) -> None:
    stationary = stationary_limit_radius(
        theta,
        subextremal_kerr,
    )

    horizon = outer_horizon_radius(subextremal_kerr)

    assert math.isclose(
        stationary,
        horizon,
        rel_tol=1e-14,
    )


def test_stationary_limit_is_outside_horizon_at_equator(
    subextremal_kerr: KerrParameters,
) -> None:
    stationary = stationary_limit_radius(
        math.pi / 2.0,
        subextremal_kerr,
    )

    horizon = outer_horizon_radius(subextremal_kerr)

    assert stationary > horizon


def test_equatorial_stationary_limit_equals_two_mass(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        math.pi / 2.0,
        subextremal_kerr,
    )

    assert math.isclose(
        radius,
        2.0 * subextremal_kerr.M,
        rel_tol=1e-14,
    )


def test_stationary_limit_is_symmetric_about_equator(
    subextremal_kerr: KerrParameters,
) -> None:
    theta = 0.37

    north = stationary_limit_radius(
        theta,
        subextremal_kerr,
    )

    south = stationary_limit_radius(
        math.pi - theta,
        subextremal_kerr,
    )

    assert math.isclose(north, south, rel_tol=1e-14)


def test_stationary_limit_is_bounded_by_horizon_and_two_mass(
    subextremal_kerr: KerrParameters,
) -> None:
    horizon = outer_horizon_radius(subextremal_kerr)

    for theta in np.linspace(0.0, math.pi, 101):
        stationary = stationary_limit_radius(
            float(theta),
            subextremal_kerr,
        )

        assert stationary >= horizon - 1e-14
        assert stationary <= 2.0 * subextremal_kerr.M + 1e-14


def test_stationary_limit_rejects_non_finite_angle(
    subextremal_kerr: KerrParameters,
) -> None:
    for theta in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            stationary_limit_radius(
                float(theta),
                subextremal_kerr,
            )


# ---------------------------------------------------------------------
# Ergregion classification
# ---------------------------------------------------------------------

def test_equatorial_point_inside_ergoregion(
    subextremal_kerr: KerrParameters,
) -> None:
    assert is_inside_ergoregion(
        r=1.5,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_point_outside_stationary_limit_is_not_inside_ergoregion(
    subextremal_kerr: KerrParameters,
) -> None:
    assert not is_inside_ergoregion(
        r=2.1,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_point_inside_outer_horizon_is_not_classified_as_ergoregion(
    subextremal_kerr: KerrParameters,
) -> None:
    assert not is_inside_ergoregion(
        r=1.0,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_outer_horizon_boundary_is_included_at_equator(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    assert is_inside_ergoregion(
        r=radius,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_stationary_limit_boundary_is_excluded(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        math.pi / 2.0,
        subextremal_kerr,
    )

    assert not is_inside_ergoregion(
        r=radius,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_polar_axis_has_no_open_ergoregion(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    assert not is_inside_ergoregion(
        r=radius,
        theta=0.0,
        params=subextremal_kerr,
    )


def test_ergoregion_rejects_non_finite_radius(
    subextremal_kerr: KerrParameters,
) -> None:
    for radius in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            is_inside_ergoregion(
                r=float(radius),
                theta=math.pi / 2.0,
                params=subextremal_kerr,
            )


# ---------------------------------------------------------------------
# Horizon area identity
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "mass,spin",
    [
        (1.0, 0.0),
        (1.0, 0.5),
        (1.0, 0.8),
        (1.0, 1.0),
        (2.0, 1.5),
        (5.0, -4.0),
    ],
)
def test_horizon_area_identity(
    mass: float,
    spin: float,
) -> None:
    params = KerrParameters(M=mass, a=spin)

    assert verify_area_identity(params)


def test_horizon_area_is_positive(
    subextremal_kerr: KerrParameters,
) -> None:
    assert horizon_area(subextremal_kerr) > 0.0


def test_horizon_area_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    expected = (
        4.0
        * math.pi
        * (radius**2 + subextremal_kerr.a**2)
    )

    assert math.isclose(
        horizon_area(subextremal_kerr),
        expected,
        rel_tol=1e-14,
    )


# ---------------------------------------------------------------------
# Angular velocity and surface gravity
# ---------------------------------------------------------------------

def test_angular_velocity_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    expected = (
        subextremal_kerr.a
        / (radius**2 + subextremal_kerr.a**2)
    )

    assert math.isclose(
        horizon_angular_velocity(subextremal_kerr),
        expected,
        rel_tol=1e-14,
    )


def test_angular_velocity_changes_sign_with_spin() -> None:
    positive = KerrParameters(M=1.0, a=0.8)
    negative = KerrParameters(M=1.0, a=-0.8)

    omega_positive = horizon_angular_velocity(positive)
    omega_negative = horizon_angular_velocity(negative)

    assert math.isclose(
        omega_positive,
        -omega_negative,
        rel_tol=1e-14,
    )


def test_surface_gravity_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    outer = outer_horizon_radius(subextremal_kerr)
    inner = inner_horizon_radius(subextremal_kerr)

    expected = (
        (outer - inner)
        / (2.0 * (outer**2 + subextremal_kerr.a**2))
    )

    assert math.isclose(
        horizon_surface_gravity(subextremal_kerr),
        expected,
        rel_tol=1e-14,
    )


def test_subextremal_surface_gravity_is_positive(
    subextremal_kerr: KerrParameters,
) -> None:
    assert horizon_surface_gravity(subextremal_kerr) > 0.0


def test_surface_gravity_approaches_zero_near_extremality() -> None:
    spin = 1.0 - 1e-8
    params = KerrParameters(M=1.0, a=spin)

    gravity = horizon_surface_gravity(params)

    assert gravity > 0.0
    assert gravity < 1e-3


# ---------------------------------------------------------------------
# Scaling with mass
# ---------------------------------------------------------------------

def test_horizon_radii_scale_linearly_with_mass() -> None:
    first = KerrParameters(M=1.0, a=0.5)
    second = KerrParameters(M=3.0, a=1.5)

    assert math.isclose(
        outer_horizon_radius(second),
        3.0 * outer_horizon_radius(first),
        rel_tol=1e-14,
    )

    assert math.isclose(
        inner_horizon_radius(second),
        3.0 * inner_horizon_radius(first),
        rel_tol=1e-14,
    )


def test_horizon_area_scales_quadratically_with_mass() -> None:
    first = KerrParameters(M=1.0, a=0.5)
    second = KerrParameters(M=3.0, a=1.5)

    assert math.isclose(
        horizon_area(second),
        9.0 * horizon_area(first),
        rel_tol=1e-14,
    )


def test_surface_gravity_scales_inversely_with_mass() -> None:
    first = KerrParameters(M=1.0, a=0.5)
    second = KerrParameters(M=3.0, a=1.5)

    assert math.isclose(
        horizon_surface_gravity(second),
        horizon_surface_gravity(first) / 3.0,
        rel_tol=1e-14,
    )


def test_angular_velocity_scales_inversely_with_mass() -> None:
    first = KerrParameters(M=1.0, a=0.5)
    second = KerrParameters(M=3.0, a=1.5)

    assert math.isclose(
        horizon_angular_velocity(second),
        horizon_angular_velocity(first) / 3.0,
        rel_tol=1e-14,
    )


# ---------------------------------------------------------------------
# Aggregated diagnostic
# ---------------------------------------------------------------------

def test_horizon_geometry_returns_expected_type(
    subextremal_kerr: KerrParameters,
) -> None:
    result = horizon_geometry(subextremal_kerr)

    assert isinstance(result, HorizonGeometry)


def test_horizon_geometry_consistency(
    subextremal_kerr: KerrParameters,
) -> None:
    result = horizon_geometry(subextremal_kerr)

    assert result.r_plus == outer_horizon_radius(subextremal_kerr)
    assert result.r_minus == inner_horizon_radius(subextremal_kerr)
    assert result.separation == horizon_separation(subextremal_kerr)
    assert result.dimensionless_spin == dimensionless_spin(
        subextremal_kerr
    )
    assert result.extremality == extremality_parameter(
        subextremal_kerr
    )
    assert result.area == horizon_area(subextremal_kerr)
    assert result.angular_velocity == horizon_angular_velocity(
        subextremal_kerr
    )
    assert result.surface_gravity == horizon_surface_gravity(
        subextremal_kerr
    )
    assert result.extremal == is_extremal(subextremal_kerr)


def test_extremal_diagnostic_has_zero_separation_and_gravity(
    extremal_kerr: KerrParameters,
) -> None:
    result = horizon_geometry(extremal_kerr)

    assert result.extremal
    assert result.separation == 0.0
    assert result.surface_gravity == 0.0


# ---------------------------------------------------------------------
# Module self-test
# ---------------------------------------------------------------------

def test_module_self_test() -> None:
    from kno.spacetime.horizon_geometry import _self_test

    _self_test()
