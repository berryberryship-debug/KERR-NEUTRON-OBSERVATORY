
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests unitaires de src/kno/binary_system/orbital_dynamics.py

Les tests vérifient :
    - la validation des paramètres ;
    - les grandeurs orbitales newtoniennes ;
    - les relations entre masses ;
    - les distances barycentriques ;
    - les conversions d'unités ;
    - la construction d'un système depuis des unités solaires ;
    - la structure du résumé numérique.

Ces tests ne valident pas une dynamique relativiste.
"""

from __future__ import annotations

import math

import pytest

from kno.binary_system.orbital_dynamics import (
    BinaryParameters,
    NewtonianBinaryModel,
    OrbitalDynamicsError,
    create_binary_from_solar_units,
    frequency_geometric_to_hz,
    solar_masses_to_geometric_mass,
)


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def parameters() -> BinaryParameters:
    return BinaryParameters(
        mass_1=10.0,
        mass_2=1.4,
        separation=100.0,
        eccentricity=0.0,
    )


@pytest.fixture
def binary(
    parameters: BinaryParameters,
) -> NewtonianBinaryModel:
    return NewtonianBinaryModel(parameters)


# ---------------------------------------------------------------------
# BinaryParameters : validation
# ---------------------------------------------------------------------

def test_valid_parameters_are_accepted() -> None:
    parameters = BinaryParameters(
        mass_1=10.0,
        mass_2=1.4,
        separation=100.0,
    )

    parameters.validate()


@pytest.mark.parametrize(
    ("mass_1", "mass_2"),
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
    ],
)
def test_non_positive_masses_are_rejected(
    mass_1: float,
    mass_2: float,
) -> None:
    parameters = BinaryParameters(
        mass_1=mass_1,
        mass_2=mass_2,
        separation=10.0,
    )

    with pytest.raises(
        OrbitalDynamicsError,
        match="masses doivent être positives",
    ):
        parameters.validate()


@pytest.mark.parametrize(
    "separation",
    [
        0.0,
        -1.0,
    ],
)
def test_non_positive_separation_is_rejected(
    separation: float,
) -> None:
    parameters = BinaryParameters(
        mass_1=1.0,
        mass_2=1.0,
        separation=separation,
    )

    with pytest.raises(
        OrbitalDynamicsError,
        match="séparation doit être positive",
    ):
        parameters.validate()


@pytest.mark.parametrize(
    "eccentricity",
    [
        -0.1,
        1.0,
        1.1,
    ],
)
def test_invalid_eccentricity_is_rejected(
    eccentricity: float,
) -> None:
    parameters = BinaryParameters(
        mass_1=1.0,
        mass_2=1.0,
        separation=10.0,
        eccentricity=eccentricity,
    )

    with pytest.raises(
        OrbitalDynamicsError,
        match="excentricité",
    ):
        parameters.validate()


@pytest.mark.parametrize(
    "field",
    [
        "mass_1",
        "mass_2",
        "separation",
        "eccentricity",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_non_finite_parameters_are_rejected(
    field: str,
    invalid_value: float,
) -> None:
    values = {
        "mass_1": 1.0,
        "mass_2": 2.0,
        "separation": 10.0,
        "eccentricity": 0.0,
    }

    values[field] = invalid_value

    parameters = BinaryParameters(**values)

    with pytest.raises(
        OrbitalDynamicsError,
        match="doivent être finis",
    ):
        parameters.validate()


def test_model_validates_parameters_at_construction() -> None:
    invalid_parameters = BinaryParameters(
        mass_1=0.0,
        mass_2=1.0,
        separation=10.0,
    )

    with pytest.raises(OrbitalDynamicsError):
        NewtonianBinaryModel(invalid_parameters)


def test_binary_parameters_are_immutable(
    parameters: BinaryParameters,
) -> None:
    with pytest.raises(AttributeError):
        parameters.mass_1 = 20.0


def test_binary_model_is_immutable(
    binary: NewtonianBinaryModel,
) -> None:
    with pytest.raises(AttributeError):
        binary.parameters = BinaryParameters(
            mass_1=1.0,
            mass_2=1.0,
            separation=10.0,
        )


# ---------------------------------------------------------------------
# Masses et rapports
# ---------------------------------------------------------------------

def test_total_mass(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.total_mass == pytest.approx(11.4)


def test_reduced_mass(
    binary: NewtonianBinaryModel,
) -> None:
    expected = (10.0 * 1.4) / 11.4

    assert binary.reduced_mass == pytest.approx(expected)


def test_symmetric_mass_ratio(
    binary: NewtonianBinaryModel,
) -> None:
    expected = (10.0 * 1.4) / (11.4**2)

    assert binary.symmetric_mass_ratio == pytest.approx(expected)


def test_symmetric_mass_ratio_is_bounded(
    binary: NewtonianBinaryModel,
) -> None:
    eta = binary.symmetric_mass_ratio

    assert 0.0 < eta <= 0.25


def test_equal_masses_give_maximum_symmetric_mass_ratio() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=5.0,
            mass_2=5.0,
            separation=20.0,
        )
    )

    assert model.symmetric_mass_ratio == pytest.approx(0.25)


def test_mass_ratio(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.mass_ratio == pytest.approx(1.4 / 10.0)


def test_mass_ratio_is_asymmetric_under_mass_exchange() -> None:
    model_12 = NewtonianBinaryModel(
        BinaryParameters(10.0, 2.0, 50.0)
    )

    model_21 = NewtonianBinaryModel(
        BinaryParameters(2.0, 10.0, 50.0)
    )

    assert model_12.mass_ratio == pytest.approx(0.2)
    assert model_21.mass_ratio == pytest.approx(5.0)

    assert (
        model_12.symmetric_mass_ratio
        == pytest.approx(model_21.symmetric_mass_ratio)
    )


# ---------------------------------------------------------------------
# Fréquences et période orbitales
# ---------------------------------------------------------------------

def test_keplerian_angular_frequency(
    binary: NewtonianBinaryModel,
) -> None:
    expected = math.sqrt(11.4 / 100.0**3)

    assert binary.orbital_angular_frequency == pytest.approx(
        expected
    )


def test_orbital_frequency_is_angular_frequency_over_two_pi(
    binary: NewtonianBinaryModel,
) -> None:
    expected = binary.orbital_angular_frequency / (
        2.0 * math.pi
    )

    assert binary.orbital_frequency == pytest.approx(expected)


def test_gravitational_wave_frequency_is_twice_orbital_frequency(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.gravitational_wave_frequency == pytest.approx(
        2.0 * binary.orbital_frequency
    )


def test_orbital_period_is_inverse_frequency_in_angular_form(
    binary: NewtonianBinaryModel,
) -> None:
    expected = (
        2.0 * math.pi
        / binary.orbital_angular_frequency
    )

    assert binary.orbital_period == pytest.approx(expected)


def test_orbital_period_and_frequency_are_consistent(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.orbital_period * binary.orbital_frequency == (
        pytest.approx(1.0)
    )


# ---------------------------------------------------------------------
# Vitesses et grandeurs énergétiques
# ---------------------------------------------------------------------

def test_relative_orbital_velocity(
    binary: NewtonianBinaryModel,
) -> None:
    expected = math.sqrt(11.4 / 100.0)

    assert binary.relative_orbital_velocity == pytest.approx(
        expected
    )


def test_newtonian_binding_energy(
    binary: NewtonianBinaryModel,
) -> None:
    expected = -(10.0 * 1.4) / (2.0 * 100.0)

    assert binary.newtonian_binding_energy == pytest.approx(
        expected
    )


def test_binding_energy_is_negative(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.newtonian_binding_energy < 0.0


def test_orbital_angular_momentum(
    binary: NewtonianBinaryModel,
) -> None:
    expected = (
        binary.reduced_mass
        * math.sqrt(binary.total_mass * 100.0)
    )

    assert binary.orbital_angular_momentum == pytest.approx(
        expected
    )


def test_orbital_angular_momentum_is_positive(
    binary: NewtonianBinaryModel,
) -> None:
    assert binary.orbital_angular_momentum > 0.0


# ---------------------------------------------------------------------
# Périastre et apoastre
# ---------------------------------------------------------------------

def test_periastron_distance_for_circular_orbit() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=2.0,
            mass_2=1.0,
            separation=30.0,
            eccentricity=0.0,
        )
    )

    assert model.periastron_distance == pytest.approx(30.0)


def test_apastron_distance_for_circular_orbit() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=2.0,
            mass_2=1.0,
            separation=30.0,
            eccentricity=0.0,
        )
    )

    assert model.apastron_distance == pytest.approx(30.0)


def test_periastron_and_apastron_for_nonzero_eccentricity() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=2.0,
            mass_2=1.0,
            separation=30.0,
            eccentricity=0.2,
        )
    )

    assert model.periastron_distance == pytest.approx(24.0)
    assert model.apastron_distance == pytest.approx(36.0)


def test_periastron_is_smaller_than_apastron() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=2.0,
            mass_2=1.0,
            separation=30.0,
            eccentricity=0.5,
        )
    )

    assert model.periastron_distance < model.apastron_distance


# ---------------------------------------------------------------------
# Positions barycentriques
# ---------------------------------------------------------------------

def test_centre_of_mass_positions_sum_to_separation(
    binary: NewtonianBinaryModel,
) -> None:
    r1, r2 = binary.centre_of_mass_positions()

    assert r1 + r2 == pytest.approx(
        binary.parameters.separation
    )


def test_centre_of_mass_positions_balance_mass_moments(
    binary: NewtonianBinaryModel,
) -> None:
    r1, r2 = binary.centre_of_mass_positions()

    moment_1 = binary.parameters.mass_1 * r1
    moment_2 = binary.parameters.mass_2 * r2

    assert moment_1 == pytest.approx(moment_2)


def test_barycentric_distance_is_inverse_to_mass() -> None:
    model = NewtonianBinaryModel(
        BinaryParameters(
            mass_1=8.0,
            mass_2=2.0,
            separation=100.0,
        )
    )

    r1, r2 = model.centre_of_mass_positions()

    assert r1 == pytest.approx(20.0)
    assert r2 == pytest.approx(80.0)


# ---------------------------------------------------------------------
# Résumé numérique
# ---------------------------------------------------------------------

def test_summary_contains_expected_keys(
    binary: NewtonianBinaryModel,
) -> None:
    expected_keys = {
        "total_mass",
        "reduced_mass",
        "symmetric_mass_ratio",
        "mass_ratio",
        "separation",
        "orbital_angular_frequency",
        "orbital_frequency",
        "gravitational_wave_frequency",
        "orbital_period",
        "relative_orbital_velocity",
        "binding_energy",
        "orbital_angular_momentum",
    }

    assert set(binary.summary()) == expected_keys


def test_summary_values_match_model_properties(
    binary: NewtonianBinaryModel,
) -> None:
    summary = binary.summary()

    assert summary["total_mass"] == pytest.approx(
        binary.total_mass
    )

    assert summary["reduced_mass"] == pytest.approx(
        binary.reduced_mass
    )

    assert summary["orbital_frequency"] == pytest.approx(
        binary.orbital_frequency
    )

    assert summary["binding_energy"] == pytest.approx(
        binary.newtonian_binding_energy
    )


def test_summary_values_are_finite(
    binary: NewtonianBinaryModel,
) -> None:
    for value in binary.summary().values():
        assert math.isfinite(value)


# ---------------------------------------------------------------------
# Conversion des masses solaires
# ---------------------------------------------------------------------

def test_solar_mass_conversion_is_positive() -> None:
    result = solar_masses_to_geometric_mass(1.0)

    assert result > 0.0


def test_solar_mass_conversion_matches_physical_constants() -> None:
    G = 6.67430e-11
    c = 299792458.0
    solar_mass_kg = 1.98847e30

    expected = (
        G * solar_mass_kg
        / c**2
        / 1000.0
    )

    result = solar_masses_to_geometric_mass(1.0)

    assert result == pytest.approx(expected, rel=1e-14)


def test_solar_mass_conversion_is_linear() -> None:
    mass_1 = solar_masses_to_geometric_mass(1.0)
    mass_10 = solar_masses_to_geometric_mass(10.0)

    assert mass_10 == pytest.approx(10.0 * mass_1)


@pytest.mark.parametrize(
    "mass",
    [
        0.0,
        -1.0,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_solar_mass_is_rejected(
    mass: float,
) -> None:
    with pytest.raises(OrbitalDynamicsError):
        solar_masses_to_geometric_mass(mass)


# ---------------------------------------------------------------------
# Conversion des fréquences géométriques
# ---------------------------------------------------------------------

def test_geometric_frequency_conversion() -> None:
    frequency_geo = 1.0

    expected = 299792458.0 / 1000.0

    result = frequency_geometric_to_hz(frequency_geo)

    assert result == pytest.approx(expected)


def test_geometric_frequency_conversion_is_linear() -> None:
    result_1 = frequency_geometric_to_hz(1.0)
    result_2 = frequency_geometric_to_hz(2.0)

    assert result_2 == pytest.approx(2.0 * result_1)


def test_zero_geometric_frequency_converts_to_zero() -> None:
    assert frequency_geometric_to_hz(0.0) == 0.0


@pytest.mark.parametrize(
    "frequency",
    [
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_non_finite_geometric_frequency_is_rejected(
    frequency: float,
) -> None:
    with pytest.raises(OrbitalDynamicsError):
        frequency_geometric_to_hz(frequency)


# ---------------------------------------------------------------------
# Construction depuis les unités solaires
# ---------------------------------------------------------------------

def test_create_binary_from_solar_units_returns_model() -> None:
    model = create_binary_from_solar_units(
        mass_1_solar=10.0,
        mass_2_solar=1.4,
        separation_km=100.0,
    )

    assert isinstance(model, NewtonianBinaryModel)


def test_create_binary_from_solar_units_converts_masses() -> None:
    model = create_binary_from_solar_units(
        mass_1_solar=10.0,
        mass_2_solar=1.4,
        separation_km=100.0,
    )

    expected_mass_1 = solar_masses_to_geometric_mass(10.0)
    expected_mass_2 = solar_masses_to_geometric_mass(1.4)

    assert model.parameters.mass_1 == pytest.approx(
        expected_mass_1
    )

    assert model.parameters.mass_2 == pytest.approx(
        expected_mass_2
    )


def test_create_binary_from_solar_units_preserves_separation() -> None:
    model = create_binary_from_solar_units(
        mass_1_solar=10.0,
        mass_2_solar=1.4,
        separation_km=100.0,
    )

    assert model.parameters.separation == pytest.approx(100.0)


def test_create_binary_from_solar_units_preserves_eccentricity() -> None:
    model = create_binary_from_solar_units(
        mass_1_solar=10.0,
        mass_2_solar=1.4,
        separation_km=100.0,
        eccentricity=0.25,
    )

    assert model.parameters.eccentricity == pytest.approx(0.25)


def test_create_binary_from_solar_units_rejects_invalid_eccentricity() -> None:
    with pytest.raises(OrbitalDynamicsError):
        create_binary_from_solar_units(
            mass_1_solar=10.0,
            mass_2_solar=1.4,
            separation_km=100.0,
            eccentricity=1.0,
        )


def test_create_binary_from_solar_units_rejects_invalid_separation() -> None:
    with pytest.raises(OrbitalDynamicsError):
        create_binary_from_solar_units(
            mass_1_solar=10.0,
            mass_2_solar=1.4,
            separation_km=0.0,
        )


# ---------------------------------------------------------------------
# Cohérence du modèle circulaire
# ---------------------------------------------------------------------

def test_keplerian_velocity_matches_frequency_relation(
    binary: NewtonianBinaryModel,
) -> None:
    velocity = binary.relative_orbital_velocity
    separation = binary.parameters.separation

    expected_omega = velocity / separation

    assert binary.orbital_angular_frequency == pytest.approx(
        expected_omega
    )


def test_circular_orbit_energy_relation(
    binary: NewtonianBinaryModel,
) -> None:
    mu = binary.reduced_mass
    velocity = binary.relative_orbital_velocity

    kinetic_energy = 0.5 * mu * velocity**2
    potential_energy = -(
        binary.parameters.mass_1
        * binary.parameters.mass_2
        / binary.parameters.separation
    )

    total_energy = kinetic_energy + potential_energy

    assert total_energy == pytest.approx(
        binary.newtonian_binding_energy
    )


def test_self_test_function() -> None:
    from kno.binary_system.orbital_dynamics import self_test

    self_test()
