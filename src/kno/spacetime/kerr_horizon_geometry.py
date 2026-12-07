
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class KerrHorizonGeometry:
    """
    Geometric properties of a Kerr black hole.

    Units: G = c = 1.

    Parameters
    ----------
    M : mass parameter
    a : specific angular momentum, with |a| <= M
    """

    M: float
    a: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.M) or self.M <= 0.0:
            raise ValueError("M must be finite and strictly positive.")

        if not math.isfinite(self.a):
            raise ValueError("a must be finite.")

        if abs(self.a) > self.M:
            raise ValueError("Kerr condition |a| <= M is required.")

    @property
    def dimensionless_spin(self) -> float:
        return self.a / self.M

    @property
    def is_extremal(self) -> bool:
        return abs(self.a) == self.M

    @property
    def delta_discriminant(self) -> float:
        return self.M**2 - self.a**2

    @property
    def r_plus(self) -> float:
        return self.M + math.sqrt(self.delta_discriminant)

    @property
    def r_minus(self) -> float:
        return self.M - math.sqrt(self.delta_discriminant)

    @property
    def horizon_gap(self) -> float:
        return self.r_plus - self.r_minus

    @property
    def horizon_area(self) -> float:
        return 4.0 * math.pi * (
            self.r_plus**2 + self.a**2
        )

    @property
    def angular_velocity(self) -> float:
        """
        Angular velocity of the outer horizon:
        Omega_H = a / (r_+² + a²).
        """
        return self.a / (
            self.r_plus**2 + self.a**2
        )

    @property
    def surface_gravity(self) -> float:
        """
        Surface gravity in geometrized units:
        kappa = (r_+ - r_-) / [2(r_+² + a²)].
        """
        return self.horizon_gap / (
            2.0 * (self.r_plus**2 + self.a**2)
        )

    def delta(self, r: float) -> float:
        """
        Kerr radial function:
        Delta = r² - 2Mr + a².
        """
        self._validate_radius(r)

        return (
            r**2
            - 2.0 * self.M * r
            + self.a**2
        )

    def sigma(self, r: float, theta: float) -> float:
        """
        Sigma = r² + a² cos²(theta).
        """
        self._validate_radius(r)
        self._validate_angle(theta)

        return (
            r**2
            + self.a**2 * math.cos(theta)**2
        )

    def outer_ergosphere_radius(
        self,
        theta: float,
    ) -> float:
        """
        Outer stationary-limit surface:
        r_ergo = M + sqrt(M² - a² cos²(theta)).
        """
        self._validate_angle(theta)

        radicand = (
            self.M**2
            - self.a**2 * math.cos(theta)**2
        )

        return self.M + math.sqrt(
            max(0.0, radicand)
        )

    def ergosphere_thickness(
        self,
        theta: float,
    ) -> float:
        """
        Coordinate radial separation between the
        outer stationary-limit surface and horizon.
        """
        return (
            self.outer_ergosphere_radius(theta)
            - self.r_plus
        )

    def is_outside_horizon(self, r: float) -> bool:
        self._validate_radius(r)
        return r > self.r_plus

    def is_inside_ergosphere(
        self,
        r: float,
        theta: float,
    ) -> bool:
        self._validate_radius(r)
        self._validate_angle(theta)

        return (
            self.r_plus < r
            < self.outer_ergosphere_radius(theta)
        )

    def radial_coordinate_gap(self, r: float) -> float:
        """
        Coordinate distance r - r_+.

        This is not a proper radial distance.
        """
        self._validate_radius(r)
        return r - self.r_plus

    @staticmethod
    def _validate_radius(r: float) -> None:
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(
                "r must be finite and strictly positive."
            )

    @staticmethod
    def _validate_angle(theta: float) -> None:
        if not math.isfinite(theta):
            raise ValueError("theta must be finite.")

        if not 0.0 <= theta <= math.pi:
            raise ValueError(
                "theta must belong to [0, pi]."
            )


def print_horizon_report(
    geometry: KerrHorizonGeometry,
) -> None:
    print("=" * 76)
    print("KERR HORIZON GEOMETRY")
    print("=" * 76)

    print(f"M                    = {geometry.M:.12e}")
    print(f"a                    = {geometry.a:.12e}")
    print(
        f"a/M                  = "
        f"{geometry.dimensionless_spin:.12e}"
    )
    print(f"Extremal              = {geometry.is_extremal}")
    print(f"r_plus                = {geometry.r_plus:.12e}")
    print(f"r_minus               = {geometry.r_minus:.12e}")
    print(f"Horizon gap           = {geometry.horizon_gap:.12e}")
    print(f"Horizon area          = {geometry.horizon_area:.12e}")
    print(
        f"Angular velocity      = "
        f"{geometry.angular_velocity:.12e}"
    )
    print(
        f"Surface gravity       = "
        f"{geometry.surface_gravity:.12e}"
    )

    print()
    print("ERGOSPHERE PROFILE")
    print("theta                r_ergo              thickness")

    for theta in (
        0.0,
        math.pi / 6.0,
        math.pi / 4.0,
        math.pi / 3.0,
        math.pi / 2.0,
    ):
        r_ergo = geometry.outer_ergosphere_radius(theta)
        thickness = geometry.ergosphere_thickness(theta)

        print(
            f"{theta:18.10e} "
            f"{r_ergo:18.10e} "
            f"{thickness:18.10e}"
        )


def _self_test() -> None:
    # Schwarzschild: a = 0.
    schwarzschild = KerrHorizonGeometry(
        M=1.0,
        a=0.0,
    )

    assert math.isclose(
        schwarzschild.r_plus,
        2.0,
        rel_tol=1e-13,
    )

    assert math.isclose(
        schwarzschild.r_minus,
        0.0,
        abs_tol=1e-13,
    )

    assert math.isclose(
        schwarzschild.horizon_area,
        16.0 * math.pi,
        rel_tol=1e-13,
    )

    assert math.isclose(
        schwarzschild.surface_gravity,
        0.25,
        rel_tol=1e-13,
    )

    assert math.isclose(
        schwarzschild.angular_velocity,
        0.0,
        abs_tol=1e-14,
    )

    # Extremal Kerr: a = M.
    extremal = KerrHorizonGeometry(
        M=1.0,
        a=1.0,
    )

    assert extremal.is_extremal
    assert math.isclose(extremal.r_plus, 1.0)
    assert math.isclose(extremal.r_minus, 1.0)
    assert math.isclose(extremal.surface_gravity, 0.0)
    assert math.isclose(
        extremal.angular_velocity,
        0.5,
        rel_tol=1e-13,
    )

    # Subextremal Kerr.
    kerr = KerrHorizonGeometry(
        M=1.0,
        a=0.5,
    )

    assert kerr.r_plus > kerr.r_minus
    assert kerr.surface_gravity > 0.0

    # The ergosphere meets the horizon at the poles.
    assert math.isclose(
        kerr.outer_ergosphere_radius(0.0),
        kerr.r_plus,
        rel_tol=1e-13,
    )

    # At the equator, the outer ergosphere is at r = 2M.
    assert math.isclose(
        kerr.outer_ergosphere_radius(math.pi / 2.0),
        2.0,
        rel_tol=1e-13,
    )

    assert math.isclose(
        kerr.ergosphere_thickness(0.0),
        0.0,
        abs_tol=1e-13,
    )

    assert kerr.ergosphere_thickness(
        math.pi / 2.0
    ) > 0.0

    # Delta vanishes at both horizons.
    assert math.isclose(
        kerr.delta(kerr.r_plus),
        0.0,
        abs_tol=1e-12,
    )

    assert math.isclose(
        kerr.delta(kerr.r_minus),
        0.0,
        abs_tol=1e-12,
    )

    print("kerr_horizon_geometry.py : self-test OK")


if __name__ == "__main__":
    _self_test()

    parameters = KerrHorizonGeometry(
        M=1.0,
        a=0.5,
    )

    print_horizon_report(parameters)
