#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/binary_system/neutron_star_model.py

Modèle paramétrique d'une étoile à neutrons.

Unités :
    G = c = 1
    Masse et rayon exprimés dans les mêmes unités géométriques.

Ce module définit :
    - les paramètres macroscopiques de l'étoile ;
    - sa compacité ;
    - sa densité moyenne ;
    - son rayon gravitationnel ;
    - des conversions SI / unités géométriques.

IMPORTANT
---------
Ce module ne résout pas les équations TOV.
Il ne construit pas une équation d'état nucléaire.
Il ne calcule pas une structure interne réaliste.

Les propriétés internes ne peuvent être déterminées sans
équation d'état et conditions physiques supplémentaires.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


# Constantes SI
G_SI = 6.67430e-11
C_SI = 299792458.0
SOLAR_MASS_KG = 1.98847e30


class NeutronStarError(ValueError):
    """Erreur de paramètres ou de calcul du modèle."""


@dataclass(frozen=True)
class NeutronStarParameters:
    """
    Paramètres macroscopiques de l'étoile.

    mass:
        Masse en unités géométriques.

    radius:
        Rayon en unités géométriques.

    spin:
        Paramètre de spin angulaire spécifique J/M,
        en unités géométriques.

    moment_of_inertia:
        Moment d'inertie en unités géométriques.
        Optionnel : sa valeur dépend du modèle de structure.
    """

    mass: float
    radius: float
    spin: float = 0.0
    moment_of_inertia: float | None = None

    def validate(self) -> None:
        values = (self.mass, self.radius, self.spin)

        if not all(math.isfinite(value) for value in values):
            raise NeutronStarError(
                "Les paramètres doivent être finis."
            )

        if self.mass <= 0.0:
            raise NeutronStarError(
                "La masse doit être strictement positive."
            )

        if self.radius <= 0.0:
            raise NeutronStarError(
                "Le rayon doit être strictement positif."
            )

        if abs(self.spin) > self.mass * self.radius:
            raise NeutronStarError(
                "Le spin spécifique dépasse la borne dimensionnelle "
                "J/M <= R."
            )

        if self.moment_of_inertia is not None:
            if (
                not math.isfinite(self.moment_of_inertia)
                or self.moment_of_inertia <= 0.0
            ):
                raise NeutronStarError(
                    "Le moment d'inertie doit être fini et positif."
                )


@dataclass(frozen=True)
class NeutronStarModel:
    """
    Interface de calcul des propriétés macroscopiques.
    """

    parameters: NeutronStarParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def compactness(self) -> float:
        """
        Compacité relativiste :

            C = GM/(Rc²)

        En unités géométriques :

            C = M/R
        """

        return self.parameters.mass / self.parameters.radius

    @property
    def schwarzschild_radius(self) -> float:
        """
        Rayon de Schwarzschild associé à la masse :

            r_s = 2M
        """

        return 2.0 * self.parameters.mass

    @property
    def mean_density_geometric(self) -> float:
        """
        Densité moyenne en unités géométriques :

            rho_bar = 3M/(4 pi R³)

        Cette quantité est une moyenne globale.
        Elle ne représente pas le profil radial de densité.
        """

        return (
            3.0 * self.parameters.mass
            / (4.0 * math.pi * self.parameters.radius**3)
        )

    @property
    def dimensionless_spin(self) -> float:
        """
        Paramètre sans dimension :

            chi = J/M²

        Avec spin = J/M :
            chi = spin/M
        """

        return self.parameters.spin / self.parameters.mass

    @property
    def is_below_schwarzschild_radius(self) -> bool:
        """
        Indique si le rayon fourni est inférieur à 2M.

        Ce contrôle géométrique ne constitue pas un modèle
        d'équilibre hydrostatique.
        """

        return self.parameters.radius < self.schwarzschild_radius

    def summary(self) -> dict[str, float | bool | None]:
        return {
            "mass": self.parameters.mass,
            "radius": self.parameters.radius,
            "compactness": self.compactness,
            "schwarzschild_radius": self.schwarzschild_radius,
            "mean_density_geometric": self.mean_density_geometric,
            "dimensionless_spin": self.dimensionless_spin,
            "moment_of_inertia": self.parameters.moment_of_inertia,
            "below_schwarzschild_radius": (
                self.is_below_schwarzschild_radius
            ),
        }


def solar_masses_to_geometric_mass(mass_solar: float) -> float:
    """
    Convertit une masse solaire en kilomètres géométriques :

        M_geo = G M_SI / c²

    Résultat exprimé en kilomètres.
    """

    if not math.isfinite(mass_solar) or mass_solar <= 0.0:
        raise NeutronStarError(
            "La masse solaire doit être finie et positive."
        )

    mass_kg = mass_solar * SOLAR_MASS_KG

    return G_SI * mass_kg / C_SI**2 / 1000.0


def kilometres_to_geometric_length(length_km: float) -> float:
    """
    En unités géométriques exprimées en kilomètres,
    une longueur conserve sa valeur numérique.
    """

    if not math.isfinite(length_km) or length_km <= 0.0:
        raise NeutronStarError(
            "La longueur doit être finie et positive."
        )

    return float(length_km)


def geometric_density_to_si(
    density_geometric: float,
) -> float:
    """
    Convertit une densité géométrique M/L³ en kg/m³.

    En unités G=c=1 :

        rho_geo = G rho_SI / c²

    Donc :

        rho_SI = rho_geo c² / G

    Entrée :
        densité exprimée en km^-2.

    Sortie :
        densité en kg/m³.
    """

    if not math.isfinite(density_geometric) or density_geometric < 0.0:
        raise NeutronStarError(
            "La densité doit être finie et non négative."
        )

    # km^-2 -> m^-2
    density_per_m2 = density_geometric / 1e6

    return density_per_m2 * C_SI**2 / G_SI


def create_neutron_star_from_solar_units(
    mass_solar: float,
    radius_km: float,
    spin_dimensionless: float = 0.0,
) -> NeutronStarModel:
    """
    Construit un modèle à partir de masses solaires et kilomètres.

    Convention :
        chi = J/M²
        spin = J/M = chi M

    Le spin est donc stocké comme longueur géométrique.
    """

    mass_geo = solar_masses_to_geometric_mass(mass_solar)

    if not math.isfinite(spin_dimensionless):
        raise NeutronStarError("Le spin doit être fini.")

    spin_geo = spin_dimensionless * mass_geo

    parameters = NeutronStarParameters(
        mass=mass_geo,
        radius=kilometres_to_geometric_length(radius_km),
        spin=spin_geo,
    )

    return NeutronStarModel(parameters)


def self_test() -> None:
    """
    Vérifications élémentaires des dimensions et conversions.
    """

    star = create_neutron_star_from_solar_units(
        mass_solar=1.4,
        radius_km=12.0,
        spin_dimensionless=0.1,
    )

    assert star.parameters.mass > 0.0
    assert star.parameters.radius == 12.0
    assert star.compactness > 0.0
    assert star.dimensionless_spin == 0.1

    # Pour 1 masse solaire, GM/c² est approximativement 1.477 km.
    solar_mass_length = solar_masses_to_geometric_mass(1.0)

    assert math.isclose(
        solar_mass_length,
        1.4766,
        rel_tol=5e-4,
    )

    assert star.mean_density_geometric > 0.0

    density_si = geometric_density_to_si(
        star.mean_density_geometric
    )

    assert density_si > 0.0

    print("neutron_star_model.py : tests élémentaires réussis.")


if __name__ == "__main__":
    self_test()
