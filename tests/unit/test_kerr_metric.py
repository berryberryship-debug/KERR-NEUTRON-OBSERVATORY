
"""Tests unitaires de la géométrie de Kerr.

Module testé :
    src/kno/spacetime/kerr_metric.py

Conventions :
    - Coordonnées de Boyer-Lindquist (t, r, theta, phi).
    - Signature (-, +, +, +).
    - Unités géométriques G = c = 1.

Ces tests vérifient les propriétés analytiques et numériques
des fonctions publiques du module.
"""

import math

import numpy as np
import pytest

from kno.spacetime.kerr_metric import (
    KerrMetric,
    KerrParameters,
    delta,
    ergosurface_radius,
    frame_dragging_angular_velocity,
    inner_horizon_radius,
    inverse_metric,
    metric,
    metric_determinant,
    outer_horizon_radius,
    sigma,
    verify_determinant,
    verify_metric_inverse,
    verify_symmetry,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def kerr_parameters():
    """Trou noir de Kerr sous-extrémal."""
    return KerrParameters(M=1.0, a=0.5)


@pytest.fixture
def exterior_point():
    """Point extérieur à l'horizon, hors de l'axe polaire."""
    return 10.0, math.pi / 3.0


@pytest.fixture
def schwarzschild_parameters():
    """Limite Schwarzschild : a = 0."""
    return KerrParameters(M=1.0, a=0.0)


@pytest.fixture
def extremal_parameters():
    """Solution de Kerr extrémale : a = M."""
    return KerrParameters(M=1.0, a=1.0)


# ---------------------------------------------------------------------------
# Paramètres physiques
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("mass", "spin"),
    [
        (1.0, 0.0),
        (1.0, 0.5),
        (2.0, 1.0),
        (1.0, -0.5),
        (1.0, 1.0),
        (1.0, -1.0),
    ],
)
def test_valid_kerr_parameters(mass, spin):
    params = KerrParameters(M=mass, a=spin)

    assert params.M == mass
    assert params.a == spin


@pytest.mark.parametrize(
    ("mass", "spin"),
    [
        (0.0, 0.0),
        (-1.0, 0.0),
        (1.0, 1.1),
        (1.0, -1.1),
        (float("nan"), 0.0),
        (1.0, float("nan")),
        (float("inf"), 0.0),
        (1.0, float("-inf")),
    ],
)
def test_invalid_kerr_parameters_raise_value_error(mass, spin):
    with pytest.raises(ValueError):
        KerrParameters(M=mass, a=spin)


def test_dimensionless_spin(kerr_parameters):
    assert math.isclose(
        kerr_parameters.dimensionless_spin,
        0.5,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_angular_momentum(kerr_parameters):
    assert math.isclose(
        kerr_parameters.angular_momentum,
        0.5,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_kerr_parameters_are_immutable(kerr_parameters):
    with pytest.raises((AttributeError, TypeError)):
        kerr_parameters.M = 2.0


# ---------------------------------------------------------------------------
# Fonctions Sigma et Delta
# ---------------------------------------------------------------------------

def test_sigma_matches_analytic_expression(kerr_parameters):
    r = 10.0
    theta = math.pi / 3.0

    expected = r**2 + kerr_parameters.a**2 * math.cos(theta)**2

    assert math.isclose(
        sigma(r, theta, kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_delta_matches_analytic_expression(kerr_parameters):
    r = 10.0

    expected = (
        r**2
        - 2.0 * kerr_parameters.M * r
        + kerr_parameters.a**2
    )

    assert math.isclose(
        delta(r, kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


# ---------------------------------------------------------------------------
# Horizons
# ---------------------------------------------------------------------------

def test_outer_horizon_matches_analytic_expression(kerr_parameters):
    expected = (
        kerr_parameters.M
        + math.sqrt(
            kerr_parameters.M**2 - kerr_parameters.a**2
        )
    )

    assert math.isclose(
        outer_horizon_radius(kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_inner_horizon_matches_analytic_expression(kerr_parameters):
    expected = (
        kerr_parameters.M
        - math.sqrt(
            kerr_parameters.M**2 - kerr_parameters.a**2
        )
    )

    assert math.isclose(
        inner_horizon_radius(kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_outer_horizon_is_outside_inner_horizon(kerr_parameters):
    assert (
        outer_horizon_radius(kerr_parameters)
        > inner_horizon_radius(kerr_parameters)
    )


def test_horizons_coincide_for_extremal_kerr(extremal_parameters):
    r_plus = outer_horizon_radius(extremal_parameters)
    r_minus = inner_horizon_radius(extremal_parameters)

    assert math.isclose(
        r_plus,
        r_minus,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )

    assert math.isclose(r_plus, 1.0)


def test_schwarzschild_horizon(schwarzschild_parameters):
    assert math.isclose(
        outer_horizon_radius(schwarzschild_parameters),
        2.0,
    )

    assert math.isclose(
        inner_horizon_radius(schwarzschild_parameters),
        0.0,
    )


# ---------------------------------------------------------------------------
# Surface ergosphérique
# ---------------------------------------------------------------------------

def test_ergosurface_at_equator(kerr_parameters):
    theta = math.pi / 2.0

    expected = 2.0 * kerr_parameters.M

    assert math.isclose(
        ergosurface_radius(theta, kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_ergosurface_on_rotation_axis(kerr_parameters):
    theta = 0.0

    expected = kerr_parameters.M + math.sqrt(
        kerr_parameters.M**2 - kerr_parameters.a**2
    )

    assert math.isclose(
        ergosurface_radius(theta, kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_ergosurface_is_not_inside_outer_horizon(kerr_parameters):
    r_plus = outer_horizon_radius(kerr_parameters)

    for theta in np.linspace(0.0, math.pi, 21):
        r_ergo = ergosurface_radius(float(theta), kerr_parameters)

        assert r_ergo >= r_plus - 1e-12


# ---------------------------------------------------------------------------
# Métrique covariante
# ---------------------------------------------------------------------------

def test_metric_has_correct_shape(kerr_parameters, exterior_point):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    assert isinstance(g, np.ndarray)
    assert g.shape == (4, 4)


def test_metric_is_symmetric(kerr_parameters, exterior_point):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    assert np.allclose(g, g.T, atol=1e-13, rtol=0.0)


def test_metric_symmetry_verification_function(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    assert verify_symmetry(r, theta, kerr_parameters)


def test_metric_has_expected_zero_components(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    # Les termes croisés autres que t-phi sont nuls.
    assert g[0, 1] == 0.0
    assert g[0, 2] == 0.0
    assert g[1, 2] == 0.0
    assert g[1, 3] == 0.0
    assert g[2, 3] == 0.0


def test_metric_t_phi_component_matches_convention(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    expected = (
        -2.0
        * kerr_parameters.M
        * kerr_parameters.a
        * r
        * math.sin(theta) ** 2
        / sigma(r, theta, kerr_parameters)
    )

    assert math.isclose(
        g[0, 3],
        expected,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )

    assert math.isclose(g[3, 0], expected)


def test_metric_is_finite_at_regular_exterior_point(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    assert np.all(np.isfinite(g))


# ---------------------------------------------------------------------------
# Limite Schwarzschild
# ---------------------------------------------------------------------------

def test_schwarzschild_metric_components(
    schwarzschild_parameters,
):
    r = 10.0
    theta = math.pi / 2.0

    g = metric(r, theta, schwarzschild_parameters)

    expected_gtt = -(1.0 - 2.0 / r)
    expected_grr = 1.0 / (1.0 - 2.0 / r)
    expected_gthetatheta = r**2
    expected_gphiphi = r**2 * math.sin(theta)**2

    assert math.isclose(g[0, 0], expected_gtt)
    assert math.isclose(g[1, 1], expected_grr)
    assert math.isclose(g[2, 2], expected_gthetatheta)
    assert math.isclose(g[3, 3], expected_gphiphi)


def test_schwarzschild_has_no_t_phi_cross_term(
    schwarzschild_parameters,
):
    g = metric(10.0, math.pi / 2.0, schwarzschild_parameters)

    assert math.isclose(g[0, 3], 0.0, abs_tol=1e-14)


# ---------------------------------------------------------------------------
# Métrique inverse
# ---------------------------------------------------------------------------

def test_inverse_metric_has_correct_shape(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g_inv = inverse_metric(r, theta, kerr_parameters)

    assert isinstance(g_inv, np.ndarray)
    assert g_inv.shape == (4, 4)


def test_inverse_metric_is_symmetric(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g_inv = inverse_metric(r, theta, kerr_parameters)

    assert np.allclose(g_inv, g_inv.T, atol=1e-13, rtol=0.0)


def test_metric_and_inverse_multiply_to_identity(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)
    g_inv = inverse_metric(r, theta, kerr_parameters)

    product = g @ g_inv

    assert np.allclose(
        product,
        np.eye(4),
        atol=1e-10,
        rtol=1e-10,
    )


def test_inverse_verification_function(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    assert verify_metric_inverse(r, theta, kerr_parameters)


# ---------------------------------------------------------------------------
# Déterminant
# ---------------------------------------------------------------------------

def test_analytic_metric_determinant(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    expected = (
        -sigma(r, theta, kerr_parameters) ** 2
        * math.sin(theta) ** 2
    )

    assert math.isclose(
        metric_determinant(r, theta, kerr_parameters),
        expected,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_numerical_determinant_matches_analytic_expression(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    g = metric(r, theta, kerr_parameters)

    numerical = float(np.linalg.det(g))
    analytical = metric_determinant(r, theta, kerr_parameters)

    assert math.isclose(
        numerical,
        analytical,
        rel_tol=1e-10,
        abs_tol=1e-10,
    )


def test_determinant_verification_function(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    assert verify_determinant(r, theta, kerr_parameters)


# ---------------------------------------------------------------------------
# Dragage des référentiels
# ---------------------------------------------------------------------------

def test_frame_dragging_is_finite(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    omega = frame_dragging_angular_velocity(
        r,
        theta,
        kerr_parameters,
    )

    assert math.isfinite(omega)


def test_frame_dragging_is_zero_for_schwarzschild(
    schwarzschild_parameters,
):
    omega = frame_dragging_angular_velocity(
        10.0,
        math.pi / 2.0,
        schwarzschild_parameters,
    )

    assert math.isclose(omega, 0.0, abs_tol=1e-14)


def test_frame_dragging_reverses_with_spin():
    positive = KerrParameters(M=1.0, a=0.5)
    negative = KerrParameters(M=1.0, a=-0.5)

    omega_positive = frame_dragging_angular_velocity(
        10.0,
        math.pi / 3.0,
        positive,
    )

    omega_negative = frame_dragging_angular_velocity(
        10.0,
        math.pi / 3.0,
        negative,
    )

    assert math.isclose(
        omega_positive,
        -omega_negative,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# Singularités et dégénérescences coordonnées
# ---------------------------------------------------------------------------

def test_metric_raises_at_outer_horizon(kerr_parameters):
    r_plus = outer_horizon_radius(kerr_parameters)

    with pytest.raises(ZeroDivisionError):
        metric(r_plus, math.pi / 3.0, kerr_parameters)


def test_inverse_metric_raises_at_outer_horizon(kerr_parameters):
    r_plus = outer_horizon_radius(kerr_parameters)

    with pytest.raises(ZeroDivisionError):
        inverse_metric(r_plus, math.pi / 3.0, kerr_parameters)


def test_inverse_metric_raises_on_rotation_axis(kerr_parameters):
    with pytest.raises(ZeroDivisionError):
        inverse_metric(10.0, 0.0, kerr_parameters)


def test_metric_raises_at_ring_singularity():
    params = KerrParameters(M=1.0, a=0.5)

    with pytest.raises(ZeroDivisionError):
        metric(0.0, math.pi / 2.0, params)


# ---------------------------------------------------------------------------
# Objet KerrMetric
# ---------------------------------------------------------------------------

def test_kerr_metric_object_exposes_parameters(kerr_parameters):
    geometry = KerrMetric(kerr_parameters)

    assert geometry.params is kerr_parameters


def test_kerr_metric_object_matches_public_functions(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    geometry = KerrMetric(kerr_parameters)

    assert math.isclose(
        geometry.sigma(r, theta),
        sigma(r, theta, kerr_parameters),
    )

    assert math.isclose(
        geometry.delta(r),
        delta(r, kerr_parameters),
    )

    assert math.isclose(
        geometry.outer_horizon(),
        outer_horizon_radius(kerr_parameters),
    )

    assert math.isclose(
        geometry.inner_horizon(),
        inner_horizon_radius(kerr_parameters),
    )

    assert math.isclose(
        geometry.ergosurface(theta),
        ergosurface_radius(theta, kerr_parameters),
    )

    assert np.allclose(
        geometry.covariant(r, theta),
        metric(r, theta, kerr_parameters),
    )

    assert np.allclose(
        geometry.contravariant(r, theta),
        inverse_metric(r, theta, kerr_parameters),
    )

    assert math.isclose(
        geometry.determinant(r, theta),
        metric_determinant(r, theta, kerr_parameters),
    )


def test_kerr_metric_object_frame_dragging(
    kerr_parameters,
    exterior_point,
):
    r, theta = exterior_point

    geometry = KerrMetric(kerr_parameters)

    expected = frame_dragging_angular_velocity(
        r,
        theta,
        kerr_parameters,
    )

    assert math.isclose(
        geometry.frame_dragging(r, theta),
        expected,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )
