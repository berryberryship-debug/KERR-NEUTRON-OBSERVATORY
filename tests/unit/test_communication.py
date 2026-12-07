
# -*- coding: utf-8 -*-

"""
Unit tests for the idealized optical communication link.

Tested module:
    kno.communication.optical_link

Scope:
    - physical parameter validation;
    - geometric capture fraction;
    - Beer-Lambert attenuation;
    - photon energy and photon counts;
    - received power and energy;
    - consistency of summary quantities;
    - numerical edge cases.

These tests validate the implemented idealized model.
They do not validate relativistic propagation, diffraction,
laser beam profiles, or detector statistics.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kno.communication.optical_link import (
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    OpticalLink,
    OpticalLinkError,
    beer_lambert_transmission,
    geometric_capture_fraction,
)


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def default_link() -> OpticalLink:
    return OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=2.0,
        receiver_diameter=0.1,
        optical_efficiency=0.8,
        attenuation_coefficient=0.0,
    )


# ---------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------

def test_physical_constants_are_positive() -> None:
    assert SPEED_OF_LIGHT > 0.0
    assert PLANCK_CONSTANT > 0.0


def test_physical_constants_have_expected_values() -> None:
    assert SPEED_OF_LIGHT == 299_792_458.0
    assert PLANCK_CONSTANT == 6.626_070_15e-34


# ---------------------------------------------------------------------
# OpticalLink parameter validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "parameter,value",
    [
        ("wavelength", 0.0),
        ("wavelength", -1.0),
        ("wavelength", np.nan),
        ("wavelength", np.inf),
        ("distance", 0.0),
        ("distance", -1.0),
        ("distance", np.nan),
        ("distance", np.inf),
        ("transmitted_power", 0.0),
        ("transmitted_power", -1.0),
        ("transmitted_power", np.nan),
        ("transmitted_power", np.inf),
        ("duration", 0.0),
        ("duration", -1.0),
        ("duration", np.nan),
        ("duration", np.inf),
        ("receiver_diameter", 0.0),
        ("receiver_diameter", -1.0),
        ("receiver_diameter", np.nan),
        ("receiver_diameter", np.inf),
    ],
)
def test_positive_parameters_are_validated(
    parameter: str,
    value: float,
) -> None:
    parameters = {
        "wavelength": 500e-9,
        "distance": 1_000.0,
        "transmitted_power": 1.0,
        "duration": 1.0,
        "receiver_diameter": 0.1,
    }

    parameters[parameter] = value

    with pytest.raises(OpticalLinkError):
        OpticalLink(**parameters)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("optical_efficiency", -0.01),
        ("optical_efficiency", 1.01),
        ("optical_efficiency", np.nan),
        ("optical_efficiency", np.inf),
        ("attenuation_coefficient", -0.01),
        ("attenuation_coefficient", np.nan),
        ("attenuation_coefficient", np.inf),
    ],
)
def test_efficiency_and_attenuation_are_validated(
    parameter: str,
    value: float,
) -> None:
    parameters = {
        "wavelength": 500e-9,
        "distance": 1_000.0,
        "transmitted_power": 1.0,
        "duration": 1.0,
        "receiver_diameter": 0.1,
    }

    parameters[parameter] = value

    with pytest.raises(OpticalLinkError):
        OpticalLink(**parameters)


def test_zero_optical_efficiency_is_allowed() -> None:
    link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
        optical_efficiency=0.0,
    )

    assert link.optical_efficiency == 0.0
    assert link.received_power == 0.0


def test_zero_attenuation_is_allowed() -> None:
    link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
        attenuation_coefficient=0.0,
    )

    assert link.propagation_transmission == 1.0


# ---------------------------------------------------------------------
# Geometric receiver aperture
# ---------------------------------------------------------------------

def test_receiver_area(default_link: OpticalLink) -> None:
    expected = math.pi * (0.1 / 2.0) ** 2

    assert np.isclose(
        default_link.receiver_area,
        expected,
        rtol=1e-14,
    )


def test_geometric_capture_fraction(default_link: OpticalLink) -> None:
    expected = default_link.receiver_area / (
        4.0 * math.pi * default_link.distance**2
    )

    assert np.isclose(
        default_link.geometric_capture_fraction,
        expected,
        rtol=1e-14,
    )


def test_geometric_capture_matches_independent_function(
    default_link: OpticalLink,
) -> None:
    independent = geometric_capture_fraction(
        default_link.distance,
        default_link.receiver_diameter,
    )

    assert np.isclose(
        default_link.geometric_capture_fraction,
        independent,
        rtol=1e-14,
    )


def test_geometric_capture_is_capped_at_one() -> None:
    fraction = geometric_capture_fraction(
        distance=0.01,
        receiver_diameter=10.0,
    )

    assert fraction == 1.0


@pytest.mark.parametrize(
    "distance,diameter",
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (np.nan, 1.0),
        (np.inf, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, np.nan),
        (1.0, np.inf),
    ],
)
def test_geometric_capture_rejects_invalid_parameters(
    distance: float,
    diameter: float,
) -> None:
    with pytest.raises(OpticalLinkError):
        geometric_capture_fraction(distance, diameter)


def test_geometric_capture_decreases_with_distance() -> None:
    near = geometric_capture_fraction(100.0, 0.1)
    far = geometric_capture_fraction(200.0, 0.1)

    assert far < near


def test_geometric_capture_scales_with_inverse_square_distance() -> None:
    first = geometric_capture_fraction(100.0, 0.1)
    second = geometric_capture_fraction(200.0, 0.1)

    assert np.isclose(second / first, 0.25, rtol=1e-12)


def test_geometric_capture_scales_with_aperture_area() -> None:
    small = geometric_capture_fraction(1_000.0, 0.1)
    large = geometric_capture_fraction(1_000.0, 0.2)

    assert np.isclose(large / small, 4.0, rtol=1e-12)


# ---------------------------------------------------------------------
# Beer-Lambert attenuation
# ---------------------------------------------------------------------

def test_zero_attenuation_gives_unit_transmission() -> None:
    assert beer_lambert_transmission(1_000.0, 0.0) == 1.0


def test_zero_distance_gives_unit_transmission() -> None:
    assert beer_lambert_transmission(0.0, 0.5) == 1.0


def test_beer_lambert_formula() -> None:
    distance = 100.0
    alpha = 1e-3

    expected = math.exp(-alpha * distance)

    actual = beer_lambert_transmission(distance, alpha)

    assert np.isclose(actual, expected, rtol=1e-14)


def test_attenuation_increases_with_coefficient() -> None:
    weak = beer_lambert_transmission(100.0, 1e-4)
    strong = beer_lambert_transmission(100.0, 1e-2)

    assert strong < weak


def test_attenuation_increases_with_distance() -> None:
    near = beer_lambert_transmission(100.0, 1e-3)
    far = beer_lambert_transmission(200.0, 1e-3)

    assert far < near


def test_extreme_attenuation_underflows_to_zero() -> None:
    assert beer_lambert_transmission(1e6, 1.0) == 0.0


@pytest.mark.parametrize(
    "distance,alpha",
    [
        (-1.0, 0.1),
        (np.nan, 0.1),
        (np.inf, 0.1),
        (1.0, -0.1),
        (1.0, np.nan),
        (1.0, np.inf),
    ],
)
def test_beer_lambert_rejects_invalid_parameters(
    distance: float,
    alpha: float,
) -> None:
    with pytest.raises(OpticalLinkError):
        beer_lambert_transmission(distance, alpha)


# ---------------------------------------------------------------------
# Photon energy
# ---------------------------------------------------------------------

def test_photon_energy_formula(default_link: OpticalLink) -> None:
    expected = (
        PLANCK_CONSTANT
        * SPEED_OF_LIGHT
        / default_link.wavelength
    )

    assert np.isclose(
        default_link.photon_energy,
        expected,
        rtol=1e-14,
    )


def test_photon_energy_is_positive(default_link: OpticalLink) -> None:
    assert default_link.photon_energy > 0.0


def test_shorter_wavelength_has_higher_photon_energy() -> None:
    short = OpticalLink(
        wavelength=400e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
    )

    long = OpticalLink(
        wavelength=800e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
    )

    assert short.photon_energy > long.photon_energy


# ---------------------------------------------------------------------
# Received power and energy
# ---------------------------------------------------------------------

def test_received_fraction_is_product_of_factors(
    default_link: OpticalLink,
) -> None:
    expected = (
        default_link.geometric_capture_fraction
        * default_link.propagation_transmission
        * default_link.optical_efficiency
    )

    assert np.isclose(
        default_link.received_fraction,
        expected,
        rtol=1e-14,
    )


def test_received_fraction_is_in_unit_interval(
    default_link: OpticalLink,
) -> None:
    assert 0.0 <= default_link.received_fraction <= 1.0


def test_received_power_formula(default_link: OpticalLink) -> None:
    expected = (
        default_link.transmitted_power
        * default_link.received_fraction
    )

    assert np.isclose(
        default_link.received_power,
        expected,
        rtol=1e-14,
    )


def test_received_power_does_not_exceed_transmitted_power(
    default_link: OpticalLink,
) -> None:
    assert (
        0.0
        <= default_link.received_power
        <= default_link.transmitted_power
    )


def test_received_energy_formula(default_link: OpticalLink) -> None:
    expected = (
        default_link.received_power
        * default_link.duration
    )

    assert np.isclose(
        default_link.received_energy,
        expected,
        rtol=1e-14,
    )


def test_transmitted_energy_formula(default_link: OpticalLink) -> None:
    expected = (
        default_link.transmitted_power
        * default_link.duration
    )

    assert np.isclose(
        default_link.transmitted_energy,
        expected,
        rtol=1e-14,
    )


def test_received_energy_does_not_exceed_transmitted_energy(
    default_link: OpticalLink,
) -> None:
    assert (
        0.0
        <= default_link.received_energy
        <= default_link.transmitted_energy
    )


def test_received_power_is_zero_when_efficiency_is_zero() -> None:
    link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
        optical_efficiency=0.0,
    )

    assert link.received_power == 0.0
    assert link.received_energy == 0.0


def test_received_power_is_zero_under_extreme_attenuation() -> None:
    link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
        attenuation_coefficient=1.0,
    )

    assert link.propagation_transmission == 0.0
    assert link.received_power == 0.0


# ---------------------------------------------------------------------
# Photon counts and photon rate
# ---------------------------------------------------------------------

def test_transmitted_photon_count(default_link: OpticalLink) -> None:
    expected = (
        default_link.transmitted_energy
        / default_link.photon_energy
    )

    assert np.isclose(
        default_link.transmitted_photon_count,
        expected,
        rtol=1e-14,
    )


def test_received_photon_count(default_link: OpticalLink) -> None:
    expected = (
        default_link.received_energy
        / default_link.photon_energy
    )

    assert np.isclose(
        default_link.received_photon_count,
        expected,
        rtol=1e-14,
    )


def test_received_photon_rate(default_link: OpticalLink) -> None:
    expected = (
        default_link.received_power
        / default_link.photon_energy
    )

    assert np.isclose(
        default_link.photon_rate_received,
        expected,
        rtol=1e-14,
    )


def test_photon_count_scales_with_duration() -> None:
    short = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
    )

    long = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=2.0,
        receiver_diameter=0.1,
    )

    assert np.isclose(
        long.received_photon_count / short.received_photon_count,
        2.0,
        rtol=1e-12,
    )


def test_received_photon_count_does_not_exceed_transmitted_count(
    default_link: OpticalLink,
) -> None:
    assert (
        0.0
        <= default_link.received_photon_count
        <= default_link.transmitted_photon_count
    )


# ---------------------------------------------------------------------
# Summary interface
# ---------------------------------------------------------------------

def test_summary_contains_expected_keys(
    default_link: OpticalLink,
) -> None:
    expected_keys = {
        "wavelength_m",
        "distance_m",
        "receiver_area_m2",
        "photon_energy_j",
        "geometric_capture_fraction",
        "propagation_transmission",
        "optical_efficiency",
        "received_fraction",
        "transmitted_power_w",
        "received_power_w",
        "transmitted_energy_j",
        "received_energy_j",
        "transmitted_photons",
        "received_photons",
        "received_photon_rate_s-1",
    }

    assert set(default_link.summary()) == expected_keys


def test_summary_values_match_properties(
    default_link: OpticalLink,
) -> None:
    summary = default_link.summary()

    assert summary["wavelength_m"] == default_link.wavelength
    assert summary["distance_m"] == default_link.distance
    assert summary["receiver_area_m2"] == default_link.receiver_area
    assert summary["photon_energy_j"] == default_link.photon_energy

    assert (
        summary["geometric_capture_fraction"]
        == default_link.geometric_capture_fraction
    )

    assert (
        summary["propagation_transmission"]
        == default_link.propagation_transmission
    )

    assert summary["received_fraction"] == default_link.received_fraction
    assert summary["received_power_w"] == default_link.received_power
    assert summary["received_energy_j"] == default_link.received_energy
    assert summary["received_photons"] == default_link.received_photon_count


def test_summary_contains_only_finite_values(
    default_link: OpticalLink,
) -> None:
    for value in default_link.summary().values():
        assert np.isfinite(value)


# ---------------------------------------------------------------------
# Dataclass behavior
# ---------------------------------------------------------------------

def test_optical_link_is_frozen(default_link: OpticalLink) -> None:
    with pytest.raises((AttributeError, TypeError)):
        default_link.distance = 2_000.0


def test_optical_link_is_hashable(default_link: OpticalLink) -> None:
    assert isinstance(hash(default_link), int)


# ---------------------------------------------------------------------
# Self-test function
# ---------------------------------------------------------------------

def test_module_self_tests() -> None:
    from kno.communication.optical_link import _run_self_tests

    _run_self_tests()
