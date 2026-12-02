#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/binary_system/disruption_limit.py

Estimation de la limite de disruption d'une étoile à neutrons
par un trou noir.

Unités :
    G = c = 1
    Masses et distances en kilomètres géométriques.

Modèle principal :
    r_t ~ R_NS (M_BH / M_NS)^(1/3)

Cette relation est une estimation newtonienne de l'échelle
de marée. Elle ne constitue pas une prédiction relativiste
de la disruption.

Le module compare :
    - rayon de marée estimé ;
    - horizon externe de Kerr ;
    - ISCO équatorial de Kerr, prograde ou rétrograde.

LIMITES
-------
La disruption réelle dépend notamment :
    - de l'équation d'état de l'étoile ;
    - de son nombre de Love ;
    - de sa rotation ;
    - du spin du trou noir ;
    - de l'inclinaison orbitale ;
    - de la dynamique relativiste et hydrodynamique.

L'ISCO équatorial n'est pas une frontière universelle
pour les orbites inclinées ou les systèmes dynamiques.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


class DisruptionLimitError(ValueError):
    """Erreur de paramètres de disruption."""


@dataclass(frozen=True)
class DisruptionParameters:
    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    black_hole_spin: float = 0.0
    orbit_orientation: str = "prograde"

    def validate(self) -> None:
        values = (
            self.black_hole_mass,
            self.neutron_star_mass,
            self.neutron_star_radius,
            self.black_hole_spin,
        )

        if not all(math.isfinite(value) for value in values):
            raise DisruptionLimitError(
                "Tous les paramètres doivent être finis."
            )

        if self.black_hole_mass <= 0.0:
            raise DisruptionLimitError(
                "La masse du trou noir doit être positive."
            )

        if self.neutron_star_mass <= 0.0:
            raise DisruptionLimitError(
                "La masse de l'étoile doit être positive."
            )

        if self.neutron_star_radius <= 0.0:
            raise DisruptionLimitError(
                "Le rayon de l'étoile doit être positif."
            )

        if abs(self.black_hole_spin) > self.black_hole_mass:
            raise DisruptionLimitError(
                "Le spin du trou noir doit satisfaire |a| <= M."
            )

        if self.orbit_orientation not in (
            "prograde",
            "retrograde",
        ):
            raise DisruptionLimitError(
                "L'orientation doit être prograde ou rétrograde."
            )


@dataclass(frozen=True)
class DisruptionLimitModel:
    parameters: DisruptionParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def mass_ratio(self) -> float:
        return (
            self.parameters.black_hole_mass
            / self.parameters.neutron_star_mass
        )

    @property
    def neutron_star_compactness(self) -> float:
        return (
            self.parameters.neutron_star_mass
            / self.parameters.neutron_star_radius
        )

    @property
    def tidal_radius_newtonian(self) -> float:
        """
        Estimation classique :

            r_t = R_NS (M_BH/M_NS)^(1/3)

        Le coefficient numérique dépend de la définition
        retenue pour la limite de disruption.
        """
        p = self.parameters

        return (
            p.neutron_star_radius
            * self.mass_ratio ** (1.0 / 3.0)
        )

    @property
    def horizon_radius(self) -> float:
        """
        Rayon externe de l'horizon de Kerr :

            r_+ = M + sqrt(M²-a²)
        """
        p = self.parameters

        return (
            p.black_hole_mass
            + math.sqrt(
                max(
                    0.0,
                    p.black_hole_mass**2
                    - p.black_hole_spin**2,
                )
            )
        )

    @property
    def dimensionless_spin(self) -> float:
        p = self.parameters

        return (
            p.black_hole_spin
            / p.black_hole_mass
        )

    @property
    def isco_radius(self) -> float:
        """
        Rayon ISCO équatorial de Kerr.

        Formule de Bardeen, Press et Teukolsky.

        Le signe du spin effectif dépend de l'orientation :
            prograde  : a_eff = +|a|
            rétrograde: a_eff = -|a|

        Le rayon retourné est en unités géométriques.
        """
        p = self.parameters

        mass = p.black_hole_mass

        spin_magnitude = abs(
            p.black_hole_spin / mass
        )

        if p.orbit_orientation == "prograde":
            a_eff = spin_magnitude
        else:
            a_eff = -spin_magnitude

        z1 = (
            1.0
            + (1.0 - a_eff**2) ** (1.0 / 3.0)
            * (
                (1.0 + a_eff) ** (1.0 / 3.0)
                + (1.0 - a_eff) ** (1.0 / 3.0)
            )
        )

        z2 = math.sqrt(
            3.0 * a_eff**2 + z1**2
        )

        sign = 1.0 if a_eff >= 0.0 else -1.0

        r_isco_dimensionless = (
            3.0
            + z2
            - sign
            * math.sqrt(
                (3.0 - z1)
                * (3.0 + z1 + 2.0 * z2)
            )
        )

        return mass * r_isco_dimensionless

    @property
    def tidal_radius_to_horizon_ratio(self) -> float:
        return (
            self.tidal_radius_newtonian
            / self.horizon_radius
        )

    @property
    def tidal_radius_to_isco_ratio(self) -> float:
        return (
            self.tidal_radius_newtonian
            / self.isco_radius
        )

    @property
    def disruption_outside_horizon_estimate(self) -> bool:
        """
        Indique uniquement si le rayon de marée newtonien
        est supérieur au rayon de l'horizon.

        Ce résultat n'est pas une preuve de disruption observable.
        """
        return (
            self.tidal_radius_newtonian
            > self.horizon_radius
        )

    @property
    def disruption_outside_isco_estimate(self) -> bool:
        """
        Indique si l'échelle de marée estimée dépasse l'ISCO.

        Ce critère est indicatif et ne constitue pas une condition
        suffisante de disruption.
        """
        return (
            self.tidal_radius_newtonian
            > self.isco_radius
        )

    def summary(self) -> dict[str, float | bool | str]:
        return {
            "mass_ratio": self.mass_ratio,
            "neutron_star_compactness": (
                self.neutron_star_compactness
            ),
            "tidal_radius_newtonian": (
                self.tidal_radius_newtonian
            ),
            "horizon_radius": self.horizon_radius,
            "isco_radius": self.isco_radius,
            "tidal_radius_to_horizon_ratio": (
                self.tidal_radius_to_horizon_ratio
            ),
            "tidal_radius_to_isco_ratio": (
                self.tidal_radius_to_isco_ratio
            ),
            "disruption_outside_horizon_estimate": (
                self.disruption_outside_horizon_estimate
            ),
            "disruption_outside_isco_estimate": (
                self.disruption_outside_isco_estimate
            ),
            "orbit_orientation": (
                self.parameters.orbit_orientation
            ),
        }


def self_test() -> None:
    """
    Vérifications algébriques élémentaires.
    """

    non_rotating = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=0.0,
        )
    )

    assert non_rotating.tidal_radius_newtonian > 0.0

    assert math.isclose(
        non_rotating.horizon_radius,
        20.0,
    )

    assert math.isclose(
        non_rotating.isco_radius,
        60.0,
        rel_tol=1e-12,
    )

    prograde = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=8.0,
            orbit_orientation="prograde",
        )
    )

    retrograde = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=8.0,
            orbit_orientation="retrograde",
        )
    )

    assert prograde.isco_radius < retrograde.isco_radius

    extremal = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=10.0,
            orbit_orientation="prograde",
        )
    )

    assert extremal.horizon_radius == 10.0

    assert extremal.isco_radius < non_rotating.isco_radius

    print("disruption_limit.py : tests algébriques élémentaires réussis.")


if __name__ == "__main__":
    self_test()
