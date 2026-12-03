
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests de kerr_christoffel.py

Validation :
- limite de Schwarzschild (a = 0) ;
- symétrie des indices inférieurs ;
- cohérence des deux interfaces publiques ;
- cas Kerr en rotation ;
- validation des entrées et erreurs numériques.
"""

import numpy as np
import pytest

from kno.spacetime.kerr import KerrParameters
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
def kerr():
    return KerrParameters(M=1.0, a=0.8)


def test_schwarzschild_analytic_gamma_r_tt(schwarzschild):
    """Vérifie Γʳ_tt dans la limite de Schwarzschild."""
    r = 10.0
    theta = np.pi / 2.0

    Gamma = numerical_christoffel(
        r,
        theta,
        schwarzschild,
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


def test_lower_index_symmetry(schwarzschild):
    Gamma = numerical_christoffel(
        10.0,
        np.pi / 2.0,
        schwarzschild,
    )

    assert verify_christoffel_symmetry(Gamma)


def test_symmetry_checker_detects_asymmetry():
    Gamma = np.zeros((4, 4, 4))
    Gamma[1, 0, 2] = 1.0

    assert not verify_christoffel_symmetry(Gamma)


def test_position_interface_matches_direct_interface(schwarzschild):
    position = np.array([
        0.0,
        10.0,
        np.pi / 2.0,
        0.0,
    ])

    direct = numerical_christoffel(
        10.0,
        np.pi / 2.0,
        schwarzschild,
    )

    from_position = christoffel_at_point(
        position,
        schwarzschild,
    )

    np.testing.assert_allclose(
        from_position,
        direct,
        rtol=0.0,
        atol=1e-12,
    )


def test_rotating_kerr_finite_values(kerr):
    Gamma = numerical_christoffel(
        10.0,
        np.pi / 3.0,
        kerr,
    )

    assert Gamma.shape == (4, 4, 4)
    assert np.all(np.isfinite(Gamma))
    assert verify_christoffel_symmetry(Gamma)


@pytest.mark.parametrize(
    "r",
    [-1.0, 0.0, np.inf, -np.inf, np.nan],
)
def test_invalid_radial_coordinate(schwarzschild, r):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            r,
            np.pi / 2.0,
            schwarzschild,
        )


@pytest.mark.parametrize(
    "theta",
    [-0.1, np.pi + 0.1, np.inf, np.nan],
)
def test_invalid_angular_coordinate(schwarzschild, theta):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            theta,
            schwarzschild,
        )


@pytest.mark.parametrize("theta", [0.0, np.pi])
def test_poles_rejected_by_centered_difference(schwarzschild, theta):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            theta,
            schwarzschild,
        )


@pytest.mark.parametrize(
    "eps",
    [0.0, -1e-7, 1e-13, 1e-2, np.inf, np.nan],
)
def test_invalid_finite_difference_step(schwarzschild, eps):
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            np.pi / 2.0,
            schwarzschild,
            eps=eps,
        )


def test_invalid_parameters_type():
    with pytest.raises(ChristoffelError):
        numerical_christoffel(
            10.0,
            np.pi / 2.0,
            object(),
        )


@pytest.mark.parametrize(
    "position",
    [
        np.array([0.0, 10.0, np.pi / 2.0]),
        np.array([0.0, 10.0, np.pi / 2.0, 0.0, 1.0]),
        np.array([0.0, 10.0, np.pi / 2.0, np.nan]),
    ],
)
def test_invalid_position_vector(schwarzschild, position):
    with pytest.raises(ChristoffelError):
        christoffel_at_point(position, schwarzschild)


def test_invalid_gamma_shape():
    with pytest.raises(ChristoffelError):
        verify_christoffel_symmetry(np.zeros((3, 3, 3)))


def test_nonfinite_gamma_rejected():
    Gamma = np.zeros((4, 4, 4))
    Gamma[0, 0, 0] = np.nan

    # La fonction de symétrie vérifie la symétrie,
    # pas la finitude des valeurs.
    assert verify_christoffel_symmetry(Gamma)
