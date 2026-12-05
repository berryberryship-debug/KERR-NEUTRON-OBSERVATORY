
from __future__ import annotations

import math
from dataclasses import dataclass

from kno.spacetime.kerr_horizon_geometry import (
    KerrHorizonGeometry,
)


class ReflectionConfigurationError(ValueError):
    """Invalid geometric reflection configuration."""


@dataclass(frozen=True)
class ReflectionConfiguration:
    """
    Geometric configuration for a Kerr reflection experiment.

    All radii are Boyer-Lindquist radial coordinates.

    This module defines geometry only. It does not calculate
    photon trajectories, reflection dynamics or redshift.
    """

    geometry: KerrHorizonGeometry
    r_mirror: float
    r_observer: float
    theta_mirror: float = math.pi / 2.0
    theta_observer: float = math.pi / 2.0
    phi_mirror: float = 0.0
    phi_observer: float = 0.0

    def __post_init__(self) -> None:
        self._validate_finite(
            self.r_mirror,
            "r_mirror",
        )
        self._validate_finite(
            self.r_observer,
            "r_observer",
        )
        self._validate_finite(
            self.theta_mirror,
            "theta_mirror",
        )
        self._validate_finite(
            self.theta_observer,
            "theta_observer",
        )
        self._validate_finite(
            self.phi_mirror,
            "phi_mirror",
        )
        self._validate_finite(
            self.phi_observer,
            "phi_observer",
        )

        if self.r_mirror <= self.geometry.r_plus:
            raise ReflectionConfigurationError(
                "The mirror must be strictly outside the outer horizon."
            )

        if self.r_observer <= self.geometry.r_plus:
            raise ReflectionConfigurationError(
                "The observer must be strictly outside the outer horizon."
            )

        self._validate_angle(
            self.theta_mirror,
            "theta_mirror",
        )
        self._validate_angle(
            self.theta_observer,
            "theta_observer",
        )

    @staticmethod
    def _validate_finite(
        value: float,
        name: str,
    ) -> None:
        if not math.isfinite(value):
            raise ReflectionConfigurationError(
                f"{name} must be finite."
            )

    @staticmethod
    def _validate_angle(
        theta: float,
        name: str,
    ) -> None:
        if not 0.0 <= theta <= math.pi:
            raise ReflectionConfigurationError(
                f"{name} must belong to [0, pi]."
            )

    @property
    def mirror_horizon_gap(self) -> float:
        """Coordinate separation between mirror and outer horizon."""
        return self.r_mirror - self.geometry.r_plus

    @property
    def observer_horizon_gap(self) -> float:
        """Coordinate separation between observer and outer horizon."""
        return self.r_observer - self.geometry.r_plus

    @property
    def mirror_is_inside_ergosphere(self) -> bool:
        return self.geometry.is_inside_ergosphere(
            self.r_mirror,
            self.theta_mirror,
        )

    @property
    def observer_is_inside_ergosphere(self) -> bool:
        return self.geometry.is_inside_ergosphere(
            self.r_observer,
            self.theta_observer,
        )

    @property
    def mirror_is_static_allowed(self) -> bool:
        """
        A stationary worldline along the Boyer-Lindquist
        time coordinate is timelike only where g_tt < 0.

        Outside the outer stationary-limit surface, this
        condition is satisfied. On or inside the ergosphere,
        a static observer is not physically admissible.
        """
        r_ergo = self.geometry.outer_ergosphere_radius(
            self.theta_mirror
        )
        return self.r_mirror > r_ergo

    @property
    def observer_is_static_allowed(self) -> bool:
        r_ergo = self.geometry.outer_ergosphere_radius(
            self.theta_observer
        )
        return self.r_observer > r_ergo

    def validate_static_observers(self) -> None:
        """
        Require both mirror and observer to be static.

        This is a stricter experimental configuration.
        It is not required for general rotating observers.
        """
        if not self.mirror_is_static_allowed:
            raise ReflectionConfigurationError(
                "A static mirror worldline is not timelike "
                "at or inside the stationary-limit surface."
            )

        if not self.observer_is_static_allowed:
            raise ReflectionConfigurationError(
                "A static observer worldline is not timelike "
                "at or inside the stationary-limit surface."
            )


def print_configuration(
    configuration: ReflectionConfiguration,
) -> None:
    geometry = configuration.geometry

    print("=" * 76)
    print("KERR REFLECTION CONFIGURATION")
    print("=" * 76)

    print(f"Outer horizon       : {geometry.r_plus:.12e}")
    print(f"Mirror radius       : {configuration.r_mirror:.12e}")
    print(f"Observer radius     : {configuration.r_observer:.12e}")

    print(
        f"Mirror horizon gap  : "
        f"{configuration.mirror_horizon_gap:.12e}"
    )
    print(
        f"Observer horizon gap: "
        f"{configuration.observer_horizon_gap:.12e}"
    )

    print(
        f"Mirror in ergosphere: "
        f"{configuration.mirror_is_inside_ergosphere}"
    )
    print(
        f"Observer in ergosphere: "
        f"{configuration.observer_is_inside_ergosphere}"
    )

    print(
        f"Static mirror allowed: "
        f"{configuration.mirror_is_static_allowed}"
    )
    print(
        f"Static observer allowed: "
        f"{configuration.observer_is_static_allowed}"
    )


def _self_test() -> None:
    geometry = KerrHorizonGeometry(
        M=1.0,
        a=0.5,
    )

    configuration = ReflectionConfiguration(
        geometry=geometry,
        r_mirror=3.0,
        r_observer=20.0,
    )

    assert configuration.mirror_horizon_gap > 0.0
    assert configuration.observer_horizon_gap > 0.0

    assert configuration.mirror_is_static_allowed
    assert configuration.observer_is_static_allowed

    configuration.validate_static_observers()

    # At the equator, r_ergo = 2M.
    # A mirror at r=1.8 is outside the horizon but inside
    # the ergosphere: a static worldline is not admissible.
    ergosphere_configuration = ReflectionConfiguration(
        geometry=geometry,
        r_mirror=1.8,
        r_observer=20.0,
    )

    assert ergosphere_configuration.mirror_is_inside_ergosphere
    assert not ergosphere_configuration.mirror_is_static_allowed

    try:
        ergosphere_configuration.validate_static_observers()
    except ReflectionConfigurationError:
        pass
    else:
        raise AssertionError(
            "Static observer validation should reject the mirror."
        )

    # The mirror cannot be placed on or inside the horizon.
    try:
        ReflectionConfiguration(
            geometry=geometry,
            r_mirror=geometry.r_plus,
            r_observer=20.0,
        )
    except ReflectionConfigurationError:
        pass
    else:
        raise AssertionError(
            "A mirror on the horizon must be rejected."
        )

    print("reflection_configuration.py : self-test OK")


if __name__ == "__main__":
    _self_test()

    geometry = KerrHorizonGeometry(
        M=1.0,
        a=0.5,
    )

    configuration = ReflectionConfiguration(
        geometry=geometry,
        r_mirror=3.0,
        r_observer=20.0,
    )

    print_configuration(configuration)
