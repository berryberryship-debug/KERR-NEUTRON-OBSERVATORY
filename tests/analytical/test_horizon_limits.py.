
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analytical tests for Kerr horizon geometry.

Module tested:
    kno.spacetime.horizon_geometry

Coverage:
    - Kerr parameter validation.
    - Dimensionless spin and extremality.
    - Scale invariance of extremality classification.
    - Schwarzschild and extremal Kerr limits.
    - Inner and outer horizon identities.
    - Factorized Kerr Delta and independent root verification.
    - Horizon area and independent area identity.
    - Stationary-limit surface and ergoregion boundaries.
    - Horizon angular velocity and surface gravity.
    - Dimensional scaling.
    - Numerical behavior at extreme but representable scales.
    - Internal consistency of HorizonGeometry.

These tests concern analytical Kerr expressions only.
They do not validate perturbed metrics or numerical
spacetime reconstruction.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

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


# =====================================================================
# Fixtures and numerical helpers
# =====================================================================

@pytest.fixture
def schwarzschild() -> KerrParameters:
    return KerrParameters(M=1.0, a=0.0)


@pytest.fixture
def subextremal_kerr() -> KerrParameters:
    return KerrParameters(M=1.0, a=0.8)


@pytest.fixture
def extremal_kerr() -> KerrParameters:
    return KerrParameters(M=1.0, a=1.0)


@pytest.fixture
def subextremal_diagnostic(
    subextremal_kerr: KerrParameters,
) -> HorizonGeometry:
    return horizon_geometry(subextremal_kerr)


def assert_close(
    actual: float,
    expected: float,
    *,
    rel: float = 1e-12,
    abs_: float = 0.0,
) -> None:
    """Comparaison explicite de deux résultats numériques."""

    assert math.isclose(
        actual,
        expected,
        rel_tol=rel,
        abs_tol=abs_,
    ), (
        f"Valeur obtenue : {actual!r}; "
        f"valeur attendue : {expected!r}"
    )


# =====================================================================
# Parameter validation
# =====================================================================

@pytest.mark.parametrize(
    "mass, spin",
    [
        (0.0, 0.0),
        (-1.0, 0.0),
        (1.0, 1.01),
        (1.0, -1.01),
        (np.nan, 0.0),
        (np.inf, 0.0),
        (1.0, np.nan),
        (1.0, np.inf),
        (1.0, -np.inf),
    ],
)
def test_invalid_kerr_parameters_are_rejected(
    mass: Any,
    spin: Any,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        validate_parameters(
            KerrParameters(M=mass, a=spin)
        )


@pytest.mark.parametrize(
    "mass, spin",
    [
        (True, 0.0),
        (1.0, False),
        ("1.0", 0.0),
        (1.0, "0.5"),
        (1.0 + 0j, 0.0),
        (1.0, 0.5j),
        (None, 0.0),
    ],
)
def test_non_real_kerr_parameters_are_rejected(
    mass: Any,
    spin: Any,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        validate_parameters(
            KerrParameters(M=mass, a=spin)
        )


def test_valid_subextremal_parameters_are_accepted(
    subextremal_kerr: KerrParameters,
) -> None:
    validate_parameters(subextremal_kerr)


def test_valid_extremal_parameters_are_accepted(
    extremal_kerr: KerrParameters,
) -> None:
    validate_parameters(extremal_kerr)


# =====================================================================
# Dimensionless spin and extremality
# =====================================================================

@pytest.mark.parametrize(
    "mass, spin, expected",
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

    assert_close(
        dimensionless_spin(params),
        expected,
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

    assert_close(
        extremality_parameter(subextremal_kerr),
        expected,
    )


@pytest.mark.parametrize("spin", [1.0, -1.0])
def test_both_extremal_spin_signs_are_recognized(
    spin: float,
) -> None:
    assert is_extremal(
        KerrParameters(M=1.0, a=spin)
    )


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


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-5,
        np.nan,
        np.inf,
        -np.inf,
        "1e-5",
        True,
        1j,
    ],
)
def test_invalid_extremality_tolerances_are_rejected(
    tolerance: Any,
) -> None:
    params = KerrParameters(M=1.0, a=1.0)

    with pytest.raises((ValueError, TypeError)):
        is_extremal(params, atol=tolerance)


@pytest.mark.parametrize(
    "mass",
    [
        1e-100,
        1e-20,
        1.0,
        1e20,
        1e100,
    ],
)
def test_extremality_classification_is_scale_invariant(
    mass: float,
) -> None:
    schwarzschild = KerrParameters(
        M=mass,
        a=0.0,
    )

    subextremal = KerrParameters(
        M=mass,
        a=0.8 * mass,
    )

    extremal = KerrParameters(
        M=mass,
        a=mass,
    )

    assert not is_extremal(schwarzschild)
    assert not is_extremal(subextremal)
    assert is_extremal(extremal)


def test_near_extremal_classification_is_scale_invariant() -> None:
    for mass in (1e-100, 1.0, 1e100):
        params = KerrParameters(
            M=mass,
            a=mass * (1.0 - 5e-13),
        )

        assert is_extremal(params, atol=1e-12)
        assert not is_extremal(params, atol=1e-14)


# =====================================================================
# Schwarzschild analytical limit
# =====================================================================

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
    assert_close(
        horizon_area(schwarzschild),
        16.0 * math.pi,
    )


def test_schwarzschild_angular_velocity_is_zero(
    schwarzschild: KerrParameters,
) -> None:
    assert horizon_angular_velocity(schwarzschild) == 0.0


def test_schwarzschild_surface_gravity(
    schwarzschild: KerrParameters,
) -> None:
    assert_close(
        horizon_surface_gravity(schwarzschild),
        0.25,
    )


def test_schwarzschild_stationary_limit_is_spherical(
    schwarzschild: KerrParameters,
) -> None:
    angles = np.linspace(0.0, math.pi, 101)

    radii = [
        stationary_limit_radius(
            float(theta),
            schwarzschild,
        )
        for theta in angles
    ]

    assert np.allclose(
        radii,
        2.0,
        rtol=1e-14,
        atol=1e-14,
    )


# =====================================================================
# Extremal Kerr analytical limit
# =====================================================================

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
    assert_close(
        horizon_area(extremal_kerr),
        8.0 * math.pi,
    )


def test_extremal_angular_velocity(
    extremal_kerr: KerrParameters,
) -> None:
    assert_close(
        horizon_angular_velocity(extremal_kerr),
        0.5,
    )


def test_extremal_stationary_limit_at_equator(
    extremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        math.pi / 2.0,
        extremal_kerr,
    )

    assert_close(radius, 2.0)


def test_extremal_stationary_limit_at_pole(
    extremal_kerr: KerrParameters,
) -> None:
    radius = stationary_limit_radius(
        0.0,
        extremal_kerr,
    )

    assert_close(radius, 1.0)


def test_negative_extremal_spin_reverses_angular_velocity() -> None:
    params = KerrParameters(
        M=1.0,
        a=-1.0,
    )

    assert is_extremal(params)
    assert_close(
        horizon_angular_velocity(params),
        -0.5,
    )


# =====================================================================
# Subextremal horizon radii and identities
# =====================================================================

def test_subextremal_horizon_radii(
    subextremal_kerr: KerrParameters,
) -> None:
    expected_outer = 1.0 + math.sqrt(1.0 - 0.8**2)
    expected_inner = 1.0 - math.sqrt(1.0 - 0.8**2)

    assert_close(
        outer_horizon_radius(subextremal_kerr),
        expected_outer,
    )

    assert_close(
        inner_horizon_radius(subextremal_kerr),
        expected_inner,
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

    assert_close(
        total,
        2.0 * subextremal_kerr.M,
    )


def test_horizon_radii_product_equals_spin_squared(
    subextremal_kerr: KerrParameters,
) -> None:
    product = (
        outer_horizon_radius(subextremal_kerr)
        * inner_horizon_radius(subextremal_kerr)
    )

    assert_close(
        product,
        subextremal_kerr.a**2,
    )


def test_horizon_separation_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    expected = 2.0 * math.sqrt(
        subextremal_kerr.M**2
        - subextremal_kerr.a**2
    )

    assert_close(
        horizon_separation(subextremal_kerr),
        expected,
    )


def test_horizon_separation_equals_radius_difference(
    subextremal_kerr: KerrParameters,
) -> None:
    expected = (
        outer_horizon_radius(subextremal_kerr)
        - inner_horizon_radius(subextremal_kerr)
    )

    assert_close(
        horizon_separation(subextremal_kerr),
        expected,
    )


# =====================================================================
# Delta function and horizon roots
# =====================================================================

def test_delta_function_matches_expanded_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = 4.0

    expected = (
        radius**2
        - 2.0 * subextremal_kerr.M * radius
        + subextremal_kerr.a**2
    )

    assert_close(
        delta_function(radius, subextremal_kerr),
        expected,
        rel=1e-14,
        abs_=1e-14,
    )


def test_outer_horizon_is_root_of_delta(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    assert_close(
        delta_function(radius, subextremal_kerr),
        0.0,
        rel=0.0,
        abs_=1e-14,
    )


def test_inner_horizon_is_root_of_delta(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = inner_horizon_radius(subextremal_kerr)

    assert_close(
        delta_function(radius, subextremal_kerr),
        0.0,
        rel=0.0,
        abs_=1e-14,
    )


def test_horizon_root_verification(
    subextremal_kerr: KerrParameters,
) -> None:
    assert verify_horizon_roots(subextremal_kerr)


def test_extremal_double_root(
    extremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(extremal_kerr)

    assert delta_function(radius, extremal_kerr) == 0.0


@pytest.mark.parametrize(
    "radius",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_delta_rejects_non_finite_radius(
    radius: float,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        delta_function(
            float(radius),
            subextremal_kerr,
        )


@pytest.mark.parametrize(
    "radius",
    [
        "2.0",
        True,
        2.0j,
        None,
    ],
)
def test_delta_rejects_non_real_radius(
    radius: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        delta_function(
            radius,
            subextremal_kerr,
        )


def test_root_verification_uses_normalized_tolerances(
    subextremal_kerr: KerrParameters,
) -> None:
    assert verify_horizon_roots(
        subextremal_kerr,
        atol=1e-12,
        rtol=1e-12,
    )

    # Une tolérance strictement nulle exige un résidu
    # exactement nul en arithmétique flottante.
    assert not verify_horizon_roots(
        subextremal_kerr,
        atol=0.0,
        rtol=0.0,
    )


def test_root_verification_is_scale_invariant() -> None:
    for mass in (1e-100, 1.0, 1e100):
        params = KerrParameters(
            M=mass,
            a=0.8 * mass,
        )

        assert verify_horizon_roots(params)


# =====================================================================
# Stationary-limit surface
# =====================================================================

@pytest.mark.parametrize(
    "theta",
    [
        0.0,
        math.pi,
    ],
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

    assert_close(
        stationary,
        horizon,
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

    assert_close(
        radius,
        2.0 * subextremal_kerr.M,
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

    assert_close(north, south)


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


@pytest.mark.parametrize(
    "theta",
    [
        -0.01,
        -math.pi / 2.0,
        math.pi + 0.01,
        2.0 * math.pi,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_stationary_limit_rejects_invalid_angles(
    theta: float,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        stationary_limit_radius(
            theta,
            subextremal_kerr,
        )


@pytest.mark.parametrize(
    "theta",
    [
        "pi/2",
        True,
        1.0j,
        None,
    ],
)
def test_stationary_limit_rejects_non_real_angles(
    theta: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        stationary_limit_radius(
            theta,
            subextremal_kerr,
        )


def test_stationary_limit_is_stable_at_extremal_pole() -> None:
    params = KerrParameters(
        M=1.0,
        a=1.0,
    )

    assert_close(
        stationary_limit_radius(0.0, params),
        1.0,
    )


# =====================================================================
# Ergoregion classification
# =====================================================================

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


def test_point_inside_outer_horizon_is_not_ergoregion(
    subextremal_kerr: KerrParameters,
) -> None:
    assert not is_inside_ergoregion(
        r=1.0,
        theta=math.pi / 2.0,
        params=subextremal_kerr,
    )


def test_outer_horizon_boundary_is_included(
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


def test_ergoregion_radial_tolerance() -> None:
    params = KerrParameters(
        M=1.0,
        a=0.8,
    )

    r_plus = outer_horizon_radius(params)
    r_erg = stationary_limit_radius(
        math.pi / 2.0,
        params,
    )

    tolerance = 1e-4

    # La tolérance élargit la frontière intérieure.
    assert is_inside_ergoregion(
        r=r_plus - 0.5 * tolerance,
        theta=math.pi / 2.0,
        params=params,
        atol=tolerance,
    )

    # Elle resserre la frontière extérieure.
    assert not is_inside_ergoregion(
        r=r_erg - 0.5 * tolerance,
        theta=math.pi / 2.0,
        params=params,
        atol=tolerance,
    )


@pytest.mark.parametrize(
    "radius",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_ergoregion_rejects_non_finite_radius(
    radius: float,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        is_inside_ergoregion(
            r=float(radius),
            theta=math.pi / 2.0,
            params=subextremal_kerr,
        )


@pytest.mark.parametrize(
    "theta",
    [
        -0.01,
        math.pi + 0.01,
        np.nan,
        np.inf,
    ],
)
def test_ergoregion_rejects_invalid_angles(
    theta: float,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        is_inside_ergoregion(
            r=1.5,
            theta=theta,
            params=subextremal_kerr,
        )


@pytest.mark.parametrize(
    "radius",
    [
        "1.5",
        True,
        1.5j,
        None,
    ],
)
def test_ergoregion_rejects_non_real_radii(
    radius: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        is_inside_ergoregion(
            r=radius,
            theta=math.pi / 2.0,
            params=subextremal_kerr,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-5,
        np.nan,
        np.inf,
        "1e-5",
        True,
        1j,
    ],
)
def test_ergoregion_rejects_invalid_tolerances(
    tolerance: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        is_inside_ergoregion(
            r=1.5,
            theta=math.pi / 2.0,
            params=subextremal_kerr,
            atol=tolerance,
        )


# =====================================================================
# Horizon area and independent area identity
# =====================================================================

@pytest.mark.parametrize(
    "mass, spin",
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
    params = KerrParameters(
        M=mass,
        a=spin,
    )

    assert verify_area_identity(params)


def test_horizon_area_is_positive(
    subextremal_kerr: KerrParameters,
) -> None:
    assert horizon_area(subextremal_kerr) > 0.0


def test_horizon_area_matches_independent_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    expected = (
        4.0
        * math.pi
        * (
            radius**2
            + subextremal_kerr.a**2
        )
    )

    assert_close(
        horizon_area(subextremal_kerr),
        expected,
    )


@pytest.mark.parametrize(
    "mass",
    [
        1e-100,
        1.0,
        1e100,
    ],
)
def test_area_identity_is_scale_invariant(
    mass: float,
) -> None:
    params = KerrParameters(
        M=mass,
        a=0.8 * mass,
    )

    assert verify_area_identity(params)


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-5,
        np.nan,
        np.inf,
        "1e-5",
        True,
        1j,
    ],
)
def test_area_identity_rejects_invalid_absolute_tolerance(
    tolerance: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        verify_area_identity(
            subextremal_kerr,
            atol=tolerance,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-5,
        np.nan,
        np.inf,
        "1e-5",
        True,
        1j,
    ],
)
def test_area_identity_rejects_invalid_relative_tolerance(
    tolerance: Any,
    subextremal_kerr: KerrParameters,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        verify_area_identity(
            subextremal_kerr,
            rtol=tolerance,
        )


# =====================================================================
# Angular velocity and surface gravity
# =====================================================================

def test_angular_velocity_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    radius = outer_horizon_radius(subextremal_kerr)

    expected = (
        subextremal_kerr.a
        / (
            radius**2
            + subextremal_kerr.a**2
        )
    )

    assert_close(
        horizon_angular_velocity(subextremal_kerr),
        expected,
    )


def test_angular_velocity_changes_sign_with_spin() -> None:
    positive = KerrParameters(
        M=1.0,
        a=0.8,
    )

    negative = KerrParameters(
        M=1.0,
        a=-0.8,
    )

    assert_close(
        horizon_angular_velocity(positive),
        -horizon_angular_velocity(negative),
    )


def test_surface_gravity_formula(
    subextremal_kerr: KerrParameters,
) -> None:
    outer = outer_horizon_radius(subextremal_kerr)
    inner = inner_horizon_radius(subextremal_kerr)

    expected = (
        (outer - inner)
        / (
            2.0
            * (
                outer**2
                + subextremal_kerr.a**2
            )
        )
    )

    assert_close(
        horizon_surface_gravity(subextremal_kerr),
        expected,
    )


def test_subextremal_surface_gravity_is_positive(
    subextremal_kerr: KerrParameters,
) -> None:
    assert horizon_surface_gravity(subextremal_kerr) > 0.0


def test_surface_gravity_approaches_zero_near_extremality() -> None:
    params = KerrParameters(
        M=1.0,
        a=1.0 - 1e-8,
    )

    gravity = horizon_surface_gravity(params)

    assert gravity > 0.0
    assert gravity < 1e-3


@pytest.mark.parametrize(
    "mass",
    [
        1e-100,
        1.0,
        1e100,
    ],
)
def test_angular_velocity_remains_finite_across_scales(
    mass: float,
) -> None:
    params = KerrParameters(
        M=mass,
        a=0.8 * mass,
    )

    result = horizon_angular_velocity(params)

    assert math.isfinite(result)
    assert result > 0.0


@pytest.mark.parametrize(
    "mass",
    [
        1e-100,
        1.0,
        1e100,
    ],
)
def test_surface_gravity_remains_finite_across_scales(
    mass: float,
) -> None:
    params = KerrParameters(
        M=mass,
        a=0.8 * mass,
    )

    result = horizon_surface_gravity(params)

    assert math.isfinite(result)
    assert result > 0.0


# =====================================================================
# Dimensional scaling
# =====================================================================

def test_horizon_radii_scale_linearly_with_mass() -> None:
    first = KerrParameters(
        M=1.0,
        a=0.5,
    )

    second = KerrParameters(
        M=3.0,
        a=1.5,
    )

    assert_close(
        outer_horizon_radius(second),
        3.0 * outer_horizon_radius(first),
    )

    assert_close(
        inner_horizon_radius(second),
        3.0 * inner_horizon_radius(first),
    )


def test_horizon_separation_scales_linearly_with_mass() -> None:
    first = KerrParameters(
        M=1.0,
        a=0.5,
    )

    second = KerrParameters(
        M=3.0,
        a=1.5,
    )

    assert_close(
        horizon_separation(second),
        3.0 * horizon_separation(first),
    )


def test_horizon_area_scales_quadratically_with_mass() -> None:
    first = KerrParameters(
        M=1.0,
        a=0.5,
    )

    second = KerrParameters(
        M=3.0,
        a=1.5,
    )

    assert_close(
        horizon_area(second),
        9.0 * horizon_area(first),
    )


def test_surface_gravity_scales_inversely_with_mass() -> None:
    first = KerrParameters(
        M=1.0,
        a=0.5,
    )

    second = KerrParameters(
        M=3.0,
        a=1.5,
    )

    assert_close(
        horizon_surface_gravity(second),
        horizon_surface_gravity(first) / 3.0,
    )


def test_angular_velocity_scales_inversely_with_mass() -> None:
    first = KerrParameters(
        M=1.0,
        a=0.5,
    )

    second = KerrParameters(
        M=3.0,
        a=1.5,
    )

    assert_close(
        horizon_angular_velocity(second),
        horizon_angular_velocity(first) / 3.0,
    )


# =====================================================================
# Numerical edge cases
# =====================================================================

def test_large_mass_does_not_overflow_angular_velocity() -> None:
    params = KerrParameters(
        M=1e200,
        a=0.8e200,
    )

    result = horizon_angular_velocity(params)

    assert math.isfinite(result)
    assert result > 0.0


def test_large_mass_does_not_overflow_surface_gravity() -> None:
    params = KerrParameters(
        M=1e200,
        a=0.8e200,
    )

    result = horizon_surface_gravity(params)

    assert math.isfinite(result)
    assert result > 0.0


def test_large_mass_does_not_overflow_horizon_separation() -> None:
    params = KerrParameters(
        M=1e200,
        a=0.8e200,
    )

    result = horizon_separation(params)

    assert math.isfinite(result)
    assert result > 0.0


def test_inner_horizon_avoids_intermediate_spin_square_underflow() -> None:
    mass = 1e308
    chi = 1e-200
    spin = mass * chi

    params = KerrParameters(
        M=mass,
        a=spin,
    )

    result = inner_horizon_radius(params)

    # r_minus est approximativement M * chi^2 / 2.
    expected = 0.5 * mass * chi * chi

    assert result > 0.0
    assert math.isfinite(result)

    assert_close(
        result,
        expected,
        rel=1e-12,
    )


# =====================================================================
# Aggregated HorizonGeometry diagnostic
# =====================================================================

def test_horizon_geometry_returns_expected_type(
    subextremal_kerr: KerrParameters,
) -> None:
    result = horizon_geometry(subextremal_kerr)

    assert isinstance(result, HorizonGeometry)


def test_horizon_geometry_contains_expected_values(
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


def test_near_extremal_diagnostic_preserves_extremality_convention() -> None:
    params = KerrParameters(
        M=1.0,
        a=1.0 - 5e-13,
    )

    result = horizon_geometry(params)

    assert result.extremal
    assert result.extremality > 0.0
    assert result.extremality < 2e-6


# =====================================================================
# HorizonGeometry internal consistency
# =====================================================================

def test_diagnostic_rejects_zero_outer_radius(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            r_plus=0.0,
        )


def test_diagnostic_rejects_negative_inner_radius(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            r_minus=-0.1,
        )


def test_diagnostic_rejects_inner_radius_above_outer_radius(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            r_minus=2.0,
        )


def test_diagnostic_rejects_inconsistent_separation(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            separation=subextremal_diagnostic.separation + 0.1,
        )


def test_diagnostic_rejects_inconsistent_dimensionless_spin(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            dimensionless_spin=0.0,
        )


def test_diagnostic_rejects_inconsistent_extremality(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            extremality=0.5,
        )


def test_diagnostic_rejects_inconsistent_area(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            area=subextremal_diagnostic.area * 1.1,
        )


def test_diagnostic_rejects_inconsistent_angular_velocity(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            angular_velocity=(
                subextremal_diagnostic.angular_velocity + 0.1
            ),
        )


def test_diagnostic_rejects_inconsistent_surface_gravity(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            surface_gravity=(
                subextremal_diagnostic.surface_gravity + 0.1
            ),
        )


def test_diagnostic_rejects_inconsistent_extremal_flag(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(ValueError):
        replace(
            subextremal_diagnostic,
            extremal=True,
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("r_plus", True),
        ("r_minus", 1j),
        ("separation", "1.0"),
        ("dimensionless_spin", None),
        ("extremality", np.nan),
        ("area", np.inf),
        ("angular_velocity", False),
        ("surface_gravity", -np.inf),
    ],
)
def test_diagnostic_rejects_invalid_scalar_fields(
    subextremal_diagnostic: HorizonGeometry,
    field: str,
    value: Any,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        replace(
            subextremal_diagnostic,
            **{field: value},
        )


def test_diagnostic_requires_native_boolean(
    subextremal_diagnostic: HorizonGeometry,
) -> None:
    with pytest.raises(TypeError):
        replace(
            subextremal_diagnostic,
            extremal=1,
        )
