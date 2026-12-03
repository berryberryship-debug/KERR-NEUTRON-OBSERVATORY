
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_kerr_christoffel.py
========================

Tests pytest du module kerr_christoffel.

Vérifie :
- la référence analytique Schwarzschild ;
- la symétrie des indices inférieurs ;
- la cohérence des interfaces ;
- le cas Kerr en rotation ;
- la validation des coordonnées ;
- la protection contre le franchissement de l'horizon ;
- le rejet des valeurs non finies.
"""

import numpy as np
import pytest

from kno.spacetime.kerr_metric import KerrParameters
from kno.spacetime.kerr_christoffel import (
    ChristoffelError,
    christoffel_at_point,
    numerical_christoffel,
    verify_christoffel_symmetry,
)


@pytest.fixture
def schwarzschild():
    return KerrParameters(M=1.0, a=0.0)


@pytest.fixture
def kerr_rotating():
    return KerrParameters(M=1.0, a=0.8)


def test_schwarzschild_analytic_gamma_r_tt(schwarzschild):
    r = 10.0
    theta = np.pi / 2.0

    Gamma = numerical_christoffel(
        r,
        theta,
        schwarzschild,
        eps=1e-7,
    )

    expected = (
        schwarzschild.M
        * (r - 2.0 * schwarzschild.M)
        / r**3
    )

    assert np.isclose(
        Gamma[1, 0, 0],
        expected,
        rtol=1e-5,
        atol=1e-8,
    )


def test_christoffel_shape_and_finiteness(schwarzschild):
    Gamma = numerical_christoffel(
        10.0,
        np.pi / 2.0,
        schwarzschild,
    )

    assert Gamma.shape == (4, 4, 4)
    assert np.all(np.isfinite(Gamma))


def test_lower_indices_symmetry(schwarzschild):
    Gamma = numerical_christoffel(
        10.0,
        np.pi / 2.0,
        schwarzschild,
    )

    assert verify_christoffel_symmetry(Gamma)


def test_symmetry_verifier_rejects_asymmetric_tensor():
    Gamma = np.zeros((4, 4, 4), dtype=np.float64)
    Gamma[0, 0, 1] = 1.0

    assert not verify_christoffel_symmetry(Gamma)


def test_symmetry_verifier_rejects_nonfinite_tensor():
    Gamma = np.zeros((4, 4, 4), dtype=np.float64)
    Gamma[0, 0, 0] = np.nan

    assert not verify_christoffel_symmetry(Gamma)


def test_position_interface_matches_direct_interface(schwarzschild):
    r = 10.0
    theta = np.pi / 2.0

    direct = numerical_christoffel(
        r,
        theta,
        schwarzschild,
    )

    position = np.array(
        [0.0, r, theta, 0.0],
        dtype=np.float64,
    )

    through_position = christoffel_at_point(
        position,
        schwarzschild,
    )

    assert np.allclose(
        direct,
        through_position,
        rtol=0.0,
        atol=1e-12,
    )


def test_rotating_kerr_values_are_finite(kerr_rotating):
    Gamma = numerical_christoffel(
        10.0,
        np.pi / 3.0,
        kerr_rotating,
    )

    assert Gamma.shape == (4, 4, 4)
    assert np.all(np.isfinite(Gamma))
    assert verify_christoffel_symmetry(Gamma)


@pytest.mark.parametrize(
    "r, theta",
    [
        (-1.0, np.pi / 2.0),
        (0.0, np.pi / 2.0),
        (10.0, -0.1),
        (10.0, np.pi + 0.1),
        (10.0, 0.0),
        (10.0, np.pi),
    ],
)
def test_invalid_coordinates_are_rejected(
    schwarzschild,
    r,
    theta,
):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            r,
            theta,
            schwarzschild,
        )


@pytest.mark.parametrize(
    "eps",
    [
        0.0,
        -1e-7,
        1e-13,
        1e-2,
    ],
)
def test_invalid_eps_is_rejected(schwarzschild, eps):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            np.pi / 2.0,
            schwarzschild,
            eps=eps,
        )


def test_horizon_crossing_stencil_is_rejected(schwarzschild):
    r_plus = 2.0

    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            r_plus + 0.5e-7,
            np.pi / 2.0,
            schwarzschild,
            eps=1e-7,
        )


def test_invalid_parameter_type_is_rejected():
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            np.pi / 2.0,
            object(),
        )


@pytest.mark.parametrize(
    "position",
    [
        [0.0, 10.0, np.pi / 2.0],
        [0.0, 10.0, np.pi / 2.0, 0.0, 1.0],
        [0.0, 10.0, np.nan, 0.0],
    ],
)
def test_invalid_position_is_rejected(schwarzschild, position):
    with pytest.raises(ChristoffelError):
        christoffel_at_point(
            position,
            schwarzschild,
        )


def test_invalid_gamma_shape_is_rejected():
    with pytest.raises(ChristoffelError):
        verify_christoffel_symmetry(
            np.zeros((3, 3, 3))
        )


def test_angular_stencil_boundary_is_rejected(schwarzschild):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            0.5e-7,
            schwarzschild,
            eps=1e-7,
        )
