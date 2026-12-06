
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/spacetime/binary_system/black_hole_model.py

Modèle macroscopique d'un trou noir de Kerr.

Conventions :
    Signature : (-, +, +, +)
    Unités géométriques : G = c = 1
    Masse M et spin spécifique a = J/M en unités de longueur.

Relations :
    chi = a/M = J/M²
    r_plus  = M + sqrt(M²-a²)
    r_minus = M - sqrt(M²-a²)
    A_H = 4 pi (r_plus²+a²)
    Omega_H = a/(r_plus²+a²)
    kappa = (r_plus-r_minus)/(2(r_plus²+a²))

Ce module décrit les paramètres globaux de Kerr.
Il ne modélise ni l'accrétion, ni les perturbations,
ni l'évolution dynamique du trou noir.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from kno.units import (
    G_SI,
    C_SI,
    SOLAR_MASS_KG,
    UnitsError,
    solar_masses_to_geometric_mass as _solar_mass_conversion,
)


class BlackHoleError(ValueError):
    """Erreur de paramètres ou de calcul du trou noir."""


@dataclass(frozen=True)
class BlackHoleParameters:
    """
    Paramètres géométriques du trou noir.

    mass:
        Masse M en kilomètres géométriques.

    spin:
        Paramètre spécifique a = J/M, en kilomètres.
    """

    mass: float
    spin: float = 0.0

    def validate(self) -> None:
        try:
            mass_finite = math.isfinite(self.mass)
            spin_finite = math.isfinite(self.spin)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BlackHoleError(
                "La masse et le spin doivent être numériques."
            ) from exc

        if not mass_finite:
            raise BlackHoleError("La masse doit être finie.")

        if not spin_finite:
            raise BlackHoleError("Le spin doit être fini.")

        if self.mass <= 0.0:
            raise BlackHoleError("La masse doit être positive.")

        if abs(self.spin) > self.mass:
            raise BlackHoleError(
                "Solution Kerr interdite : "
                "|a| doit être inférieur ou égal à M."
            )


@dataclass(frozen=True)
class BlackHoleModel:
    """Interface de calcul des propriétés globales de Kerr."""

    parameters: BlackHoleParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def mass(self) -> float:
        return self.parameters.mass

    @property
    def spin(self) -> float:
        return self.parameters.spin

    @property
    def dimensionless_spin(self) -> float:
        """chi = a/M = J/M²."""
        return self.spin / self.mass

    @property
    def is_extremal(self) -> bool:
        return math.isclose(
            abs(self.spin),
            self.mass,
            rel_tol=1e-12,
            abs_tol=1e-14,
        )

    @property
    def horizon_radii(self) -> tuple[float, float]:
        """Retourne (r_plus, r_minus)."""
        discriminant = math.sqrt(
            max(0.0, self.mass**2 - self.spin**2)
        )

        return (
            self.mass + discriminant,
            self.mass - discriminant,
        )

    @property
    def outer_horizon(self) -> float:
        return self.horizon_radii[0]

    @property
    def inner_horizon(self) -> float:
        return self.horizon_radii[1]

    @property
    def horizon_area(self) -> float:
        """A_H = 4 pi (r_plus² + a²)."""
        rp = self.outer_horizon

        return 4.0 * math.pi * (
            rp**2 + self.spin**2
        )

    @property
    def horizon_angular_velocity(self) -> float:
        """Omega_H = a/(r_plus²+a²)."""
        rp = self.outer_horizon

        return self.spin / (
            rp**2 + self.spin**2
        )

    @property
    def surface_gravity(self) -> float:
        """
        Gravité de surface de Kerr.

        Elle s'annule à la limite extrémale.
        """
        rp, rm = self.horizon_radii

        return (
            rp - rm
        ) / (
            2.0 * (rp**2 + self.spin**2)
        )

    @property
    def irreducible_mass(self) -> float:
        """
        Masse irréductible :

            M_irr = sqrt(A_H / 16 pi)
        """
        return math.sqrt(
            self.horizon_area / (16.0 * math.pi)
        )

    @property
    def rotational_energy(self) -> float:
        """
        Énergie rotationnelle disponible selon la définition
        de masse irréductible :

            E_rot = M - M_irr

        En unités géométriques.
        """
        return self.mass - self.irreducible_mass

    @property
    def ergosurface_radius_equator(self) -> float:
        """
        Rayon de la surface limite stationnaire à l'équateur :

            r_erg(theta=pi/2) = 2M
        """
        return 2.0 * self.mass

    def ergosurface_radius(self, theta: float) -> float:
        """
        Surface limite stationnaire :

            r_erg(theta) = M + sqrt(M² - a² cos²(theta))
        """
        try:
            theta = float(theta)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BlackHoleError("Angle invalide.") from exc

        if not math.isfinite(theta):
            raise BlackHoleError("Angle non fini.")

        radicand = (
            self.mass**2
            - self.spin**2 * math.cos(theta)**2
        )

        return self.mass + math.sqrt(
            max(0.0, radicand)
        )

    def delta(self, radius: float) -> float:
        """Fonction Delta de Kerr."""
        try:
            radius = float(radius)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BlackHoleError("Rayon invalide.") from exc

        if not math.isfinite(radius):
            raise BlackHoleError("Rayon non fini.")

        return (
            radius**2
            - 2.0 * self.mass * radius
            + self.spin**2
        )

    def is_outside_outer_horizon(
        self,
        radius: float,
        tolerance: float = 0.0,
    ) -> bool:
        """Indique si le rayon dépasse l'horizon externe et sa tolérance."""
        try:
            radius = float(radius)
            tolerance = float(tolerance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BlackHoleError(
                "Rayon et tolérance doivent être numériques."
            ) from exc

        if not math.isfinite(radius):
            raise BlackHoleError("Rayon non fini.")

        if not math.isfinite(tolerance):
            raise BlackHoleError("Tolérance non finie.")

        if tolerance < 0.0:
            raise BlackHoleError("Tolérance négative.")

        return radius > self.outer_horizon + tolerance

    def summary(self) -> dict[str, float | bool]:
        rp, rm = self.horizon_radii

        return {
            "mass": self.mass,
            "spin": self.spin,
            "dimensionless_spin": self.dimensionless_spin,
            "is_extremal": self.is_extremal,
            "outer_horizon": rp,
            "inner_horizon": rm,
            "horizon_area": self.horizon_area,
            "horizon_angular_velocity": (
                self.horizon_angular_velocity
            ),
            "surface_gravity": self.surface_gravity,
            "irreducible_mass": self.irreducible_mass,
            "rotational_energy": self.rotational_energy,
        }


def solar_masses_to_geometric_mass(
    mass_solar: float,
) -> float:
    """
    Convertit une masse solaire en kilomètres géométriques.

    La conversion physique est centralisée dans kno.units.
    L'exception publique reste BlackHoleError.
    """
    try:
        return _solar_mass_conversion(mass_solar)
    except UnitsError as exc:
        raise BlackHoleError(str(exc)) from exc


def create_black_hole_from_solar_units(
    mass_solar: float,
    dimensionless_spin: float = 0.0,
) -> BlackHoleModel:
    """
    Construit un trou noir de Kerr à partir de M/M_solaire
    et du spin sans dimension chi.

        a = chi M
    """
    try:
        dimensionless_spin = float(dimensionless_spin)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BlackHoleError("Spin invalide.") from exc

    if not math.isfinite(dimensionless_spin):
        raise BlackHoleError("Spin non fini.")

    if abs(dimensionless_spin) > 1.0:
        raise BlackHoleError(
            "Le spin sans dimension doit satisfaire |chi| <= 1."
        )

    mass_geo = solar_masses_to_geometric_mass(mass_solar)

    parameters = BlackHoleParameters(
        mass=mass_geo,
        spin=dimensionless_spin * mass_geo,
    )

    return BlackHoleModel(parameters)


def self_test() -> None:
    """Tests élémentaires des limites de Schwarzschild et Kerr."""

    schwarzschild = create_black_hole_from_solar_units(
        mass_solar=10.0,
        dimensionless_spin=0.0,
    )

    assert math.isclose(
        schwarzschild.outer_horizon,
        2.0 * schwarzschild.mass,
    )

    assert math.isclose(
        schwarzschild.inner_horizon,
        0.0,
        abs_tol=1e-12,
    )

    assert math.isclose(
        schwarzschild.horizon_angular_velocity,
        0.0,
        abs_tol=1e-12,
    )

    rotating = create_black_hole_from_solar_units(
        mass_solar=10.0,
        dimensionless_spin=0.8,
    )

    assert rotating.outer_horizon > rotating.inner_horizon
    assert rotating.horizon_area > 0.0
    assert rotating.surface_gravity > 0.0
    assert rotating.irreducible_mass <= rotating.mass

    extremal = create_black_hole_from_solar_units(
        mass_solar=10.0,
        dimensionless_spin=1.0,
    )

    assert extremal.is_extremal

    assert math.isclose(
        extremal.surface_gravity,
        0.0,
        abs_tol=1e-12,
    )

    assert math.isclose(
        solar_masses_to_geometric_mass(10.0),
        schwarzschild.mass,
        rel_tol=1e-12,
    )

    print("black_hole_model.py : tests élémentaires réussis.")


if __name__ == "__main__":
    self_test()
