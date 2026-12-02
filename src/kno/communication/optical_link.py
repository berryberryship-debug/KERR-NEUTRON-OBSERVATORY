
"""
Idealized optical link budget between a transmitter and a receiver.

The module estimates the fraction of isotropically emitted optical power
intercepted by a receiver aperture, then applies exponential attenuation
and instrumental efficiency.

Physical model
--------------
Geometric capture fraction:

    f_geo = min(1, A_rx / (4 pi D^2))

Beer-Lambert attenuation:

    T = exp(-alpha D)

Received power:

    P_rx = P_tx * f_geo * T * eta

Photon energy:

    E_photon = h c / lambda

Expected received photon count:

    N_rx = P_rx * duration / E_photon

Conventions
-----------
- SI units throughout.
- Distance is the Euclidean source-receiver separation.
- Receiver aperture is assumed perpendicular to the incoming ray.
- The transmitter is treated as an isotropic point source.
- Attenuation coefficient alpha is expressed in inverse metres.

Scope and limitations
---------------------
This is a baseline geometric model, not a complete optical propagation
solver. It does not include diffraction, beam divergence, pointing error,
polarization, detector dark counts, gravitational lensing, relativistic
frequency shifts, or curved-spacetime ray tracing.

The isotropic-emission approximation is generally unsuitable for a
narrowly directed laser link without an appropriate beam model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi

import numpy as np


SPEED_OF_LIGHT = 299_792_458.0
PLANCK_CONSTANT = 6.626_070_15e-34


class OpticalLinkError(ValueError):
    """Raised when optical link parameters are physically invalid."""


def _positive_finite(value: float, name: str) -> float:
    """Return a finite, strictly positive scalar."""

    result = float(value)

    if not np.isfinite(result) or result <= 0.0:
        raise OpticalLinkError(
            f"{name} must be finite and strictly positive."
        )

    return result


def _nonnegative_finite(value: float, name: str) -> float:
    """Return a finite, non-negative scalar."""

    result = float(value)

    if not np.isfinite(result) or result < 0.0:
        raise OpticalLinkError(
            f"{name} must be finite and non-negative."
        )

    return result


def _unit_interval(value: float, name: str) -> float:
    """Return a finite scalar in the interval [0, 1]."""

    result = float(value)

    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise OpticalLinkError(
            f"{name} must be finite and lie in [0, 1]."
        )

    return result


@dataclass(frozen=True, slots=True)
class OpticalLink:
    """
    Parameters defining an idealized isotropic optical link.

    Parameters
    ----------
    wavelength:
        Optical wavelength in metres.
    distance:
        Source-receiver separation in metres.
    transmitted_power:
        Emitted optical power in watts.
    duration:
        Transmission duration in seconds.
    receiver_diameter:
        Circular receiver aperture diameter in metres.
    optical_efficiency:
        Combined dimensionless transmission and detection efficiency,
        excluding geometric capture and propagation attenuation.
    attenuation_coefficient:
        Beer-Lambert attenuation coefficient in inverse metres.
    """

    wavelength: float
    distance: float
    transmitted_power: float
    duration: float
    receiver_diameter: float
    optical_efficiency: float = 1.0
    attenuation_coefficient: float = 0.0

    def __post_init__(self) -> None:
        _positive_finite(self.wavelength, "Wavelength")
        _positive_finite(self.distance, "Distance")
        _positive_finite(self.transmitted_power, "Transmitted power")
        _positive_finite(self.duration, "Duration")
        _positive_finite(self.receiver_diameter, "Receiver diameter")

        _unit_interval(
            self.optical_efficiency,
            "Optical efficiency",
        )

        _nonnegative_finite(
            self.attenuation_coefficient,
            "Attenuation coefficient",
        )

    @property
    def receiver_area(self) -> float:
        """Geometric area of the circular receiver aperture in m²."""

        radius = self.receiver_diameter / 2.0
        return float(pi * radius**2)

    @property
    def photon_energy(self) -> float:
        """Energy of one photon at the specified wavelength, in joules."""

        return float(
            PLANCK_CONSTANT * SPEED_OF_LIGHT / self.wavelength
        )

    @property
    def geometric_capture_fraction(self) -> float:
        """
        Fraction of isotropically emitted power intercepted by the aperture.

        The expression assumes a small receiver aperture relative to
        the spherical propagation surface. The result is capped at one.
        """

        fraction = self.receiver_area / (
            4.0 * pi * self.distance**2
        )

        return float(min(1.0, fraction))

    @property
    def propagation_transmission(self) -> float:
        """Beer-Lambert transmission factor exp(-alpha * distance)."""

        exponent = -self.attenuation_coefficient * self.distance

        # Avoid unnecessary underflow in extreme attenuation regimes.
        if exponent < -745.0:
            return 0.0

        return float(exp(exponent))

    @property
    def received_fraction(self) -> float:
        """Total received-power fraction in this simplified model."""

        fraction = (
            self.geometric_capture_fraction
            * self.propagation_transmission
            * self.optical_efficiency
        )

        return float(np.clip(fraction, 0.0, 1.0))

    @property
    def received_power(self) -> float:
        """Received optical power in watts."""

        return float(
            self.transmitted_power * self.received_fraction
        )

    @property
    def transmitted_energy(self) -> float:
        """Total emitted optical energy in joules."""

        return float(self.transmitted_power * self.duration)

    @property
    def received_energy(self) -> float:
        """Total received optical energy in joules."""

        return float(self.received_power * self.duration)

    @property
    def transmitted_photon_count(self) -> float:
        """Expected number of emitted photons."""

        return float(
            self.transmitted_energy / self.photon_energy
        )

    @property
    def received_photon_count(self) -> float:
        """Expected number of received photons before detector statistics."""

        return float(
            self.received_energy / self.photon_energy
        )

    @property
    def photon_rate_received(self) -> float:
        """Expected received photon rate in photons per second."""

        return float(
            self.received_power / self.photon_energy
        )

    def summary(self) -> dict[str, float]:
        """Return the principal link-budget quantities."""

        return {
            "wavelength_m": float(self.wavelength),
            "distance_m": float(self.distance),
            "receiver_area_m2": self.receiver_area,
            "photon_energy_j": self.photon_energy,
            "geometric_capture_fraction": (
                self.geometric_capture_fraction
            ),
            "propagation_transmission": (
                self.propagation_transmission
            ),
            "optical_efficiency": float(self.optical_efficiency),
            "received_fraction": self.received_fraction,
            "transmitted_power_w": float(self.transmitted_power),
            "received_power_w": self.received_power,
            "transmitted_energy_j": self.transmitted_energy,
            "received_energy_j": self.received_energy,
            "transmitted_photons": self.transmitted_photon_count,
            "received_photons": self.received_photon_count,
            "received_photon_rate_s-1": self.photon_rate_received,
        }


def geometric_capture_fraction(
    distance: float,
    receiver_diameter: float,
) -> float:
    """Compute the isotropic geometric capture fraction independently."""

    d = _positive_finite(distance, "Distance")
    diameter = _positive_finite(
        receiver_diameter,
        "Receiver diameter",
    )

    area = pi * (diameter / 2.0) ** 2
    fraction = area / (4.0 * pi * d**2)

    return float(min(1.0, fraction))


def beer_lambert_transmission(
    distance: float,
    attenuation_coefficient: float,
) -> float:
    """Compute the Beer-Lambert transmission factor."""

    d = _nonnegative_finite(distance, "Distance")
    alpha = _nonnegative_finite(
        attenuation_coefficient,
        "Attenuation coefficient",
    )

    exponent = -alpha * d

    if exponent < -745.0:
        return 0.0

    return float(exp(exponent))


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

    link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=2.0,
        receiver_diameter=0.1,
        optical_efficiency=0.8,
        attenuation_coefficient=0.0,
    )

    # The geometric capture fraction must match the independent function.
    expected_fraction = geometric_capture_fraction(
        link.distance,
        link.receiver_diameter,
    )

    assert np.isclose(
        link.geometric_capture_fraction,
        expected_fraction,
        rtol=1e-12,
        atol=0.0,
    )

    # With zero attenuation, transmission is exactly one.
    assert link.propagation_transmission == 1.0

    # Received power must not exceed transmitted power.
    assert 0.0 <= link.received_power <= link.transmitted_power

    # Received energy must equal received power multiplied by duration.
    assert np.isclose(
        link.received_energy,
        link.received_power * link.duration,
        rtol=1e-12,
    )

    # Received photon count must equal energy divided by photon energy.
    assert np.isclose(
        link.received_photon_count,
        link.received_energy / link.photon_energy,
        rtol=1e-12,
    )

    # Increasing attenuation must not increase transmission.
    weak_attenuation = beer_lambert_transmission(100.0, 1e-4)
    strong_attenuation = beer_lambert_transmission(100.0, 1e-2)

    assert strong_attenuation < weak_attenuation
    assert 0.0 < weak_attenuation <= 1.0

    # Increasing distance must reduce geometric capture.
    near_fraction = geometric_capture_fraction(100.0, 0.1)
    far_fraction = geometric_capture_fraction(200.0, 0.1)

    assert far_fraction < near_fraction

    # Zero optical efficiency produces zero received signal.
    blocked_link = OpticalLink(
        wavelength=500e-9,
        distance=1_000.0,
        transmitted_power=1.0,
        duration=1.0,
        receiver_diameter=0.1,
        optical_efficiency=0.0,
    )

    assert blocked_link.received_power == 0.0
    assert blocked_link.received_photon_count == 0.0

    # Invalid physical parameters must be rejected.
    invalid_parameters = (
        {"wavelength": 0.0},
        {"distance": -1.0},
        {"transmitted_power": -1.0},
        {"duration": 0.0},
        {"receiver_diameter": 0.0},
        {"optical_efficiency": 1.1},
        {"attenuation_coefficient": -0.1},
    )

    base = {
        "wavelength": 500e-9,
        "distance": 1_000.0,
        "transmitted_power": 1.0,
        "duration": 1.0,
        "receiver_diameter": 0.1,
    }

    for override in invalid_parameters:
        parameters = {**base, **override}

        try:
            OpticalLink(**parameters)
        except OpticalLinkError:
            pass
        else:
            raise AssertionError(
                f"Invalid parameters were accepted: {override}"
            )


if __name__ == "__main__":
    _run_self_tests()
    print("optical_link.py: self-tests passed.")
