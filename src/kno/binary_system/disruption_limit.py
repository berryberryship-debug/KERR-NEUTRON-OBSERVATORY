
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/binary_system/disruption_limit.py

Estimation de l'échelle de disruption d'une étoile à neutrons
par un trou noir de Kerr.

Unités
------
G = c = 1.
Masses, rayons et distances exprimés en kilomètres géométriques.
Le paramètre de spin de Kerr a possède la dimension d'une longueur.

Modèle newtonien
---------------
    r_t = R_NS (M_BH / M_NS)^(1/3)

Cette expression estime une échelle de marée. Elle ne constitue
pas une prédiction relativiste de la disruption.

Comparaisons géométriques
-------------------------
- rayon externe de l'horizon de Kerr ;
- ISCO équatorial de Kerr, prograde ou rétrograde.

Convention d'orientation
------------------------
"prograde" signifie que l'orbite est dans le sens de rotation
du trou noir.
"retrograde" signifie qu'elle est dans le sens opposé.

Le signe effectif utilisé dans la formule de l'ISCO est donc
déterminé par l'orientation et la magnitude du spin.

Limites physiques
-----------------
La disruption réelle dépend notamment :
- de l'équation d'état de l'étoile ;
- de sa compacité et de sa réponse aux marées ;
- de sa rotation ;
- du spin et de l'inclinaison orbitale ;
- de la dynamique relativiste et hydrodynamique.

L'ISCO équatorial n'est pas une frontière universelle pour
les orbites inclinées ou les systèmes dynamiques.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any


class DisruptionLimitError(ValueError):
    """Erreur de paramètres ou de calcul du modèle de disruption."""


def _validate_real(
    name: str,
    value: Any,
    *,
    strictly_positive: bool = False,
) -> float:
    """Valide une valeur réelle finie et la convertit en float."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise DisruptionLimitError(
            f"{name} doit être un nombre réel."
        )

    result = float(value)

    if not math.isfinite(result):
        raise DisruptionLimitError(
            f"{name} doit être fini."
        )

    if strictly_positive and result <= 0.0:
        raise DisruptionLimitError(
            f"{name} doit être strictement positif."
        )

    return result


def _finite_result(name: str, value: float) -> float:
    """Refuse les résultats numériques non finis."""

    if not math.isfinite(value):
        raise DisruptionLimitError(
            f"Le calcul de {name} produit une valeur non finie."
        )

    if value <= 0.0:
        raise DisruptionLimitError(
            f"Le calcul de {name} produit une valeur non positive."
        )

    return value


@dataclass(frozen=True)
class DisruptionParameters:
    """Paramètres physiques du système trou noir–étoile à neutrons."""

    black_hole_mass: float
    neutron_star_mass: float
    neutron_star_radius: float
    black_hole_spin: float = 0.0
    orbit_orientation: str = "prograde"

    def validate(self) -> None:
        """Valide les paramètres physiques."""

        mass_bh = _validate_real(
            "black_hole_mass",
            self.black_hole_mass,
            strictly_positive=True,
        )
        mass_ns = _validate_real(
            "neutron_star_mass",
            self.neutron_star_mass,
            strictly_positive=True,
        )
        radius_ns = _validate_real(
            "neutron_star_radius",
            self.neutron_star_radius,
            strictly_positive=True,
        )
        spin = _validate_real(
            "black_hole_spin",
            self.black_hole_spin,
        )

        if abs(spin) > mass_bh:
            raise DisruptionLimitError(
                "Le spin doit satisfaire |a| <= M_BH."
            )

        if self.orbit_orientation not in (
            "prograde",
            "retrograde",
        ):
            raise DisruptionLimitError(
                "orbit_orientation doit être 'prograde' "
                "ou 'retrograde'."
            )

        # Vérification des valeurs représentables après conversion.
        _finite_result("masse du trou noir", mass_bh)
        _finite_result("masse de l'étoile", mass_ns)
        _finite_result("rayon de l'étoile", radius_ns)


@dataclass(frozen=True)
class DisruptionLimitModel:
    """Modèle d'estimation de l'échelle de disruption."""

    parameters: DisruptionParameters

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, DisruptionParameters):
            raise DisruptionLimitError(
                "parameters doit être une instance de DisruptionParameters."
            )
        self.parameters.validate()

    @property
    def mass_ratio(self) -> float:
        """Rapport M_BH / M_NS."""

        p = self.parameters
        try:
            value = p.black_hole_mass / p.neutron_star_mass
        except (OverflowError, ZeroDivisionError) as exc:
            raise DisruptionLimitError(
                "Impossible de calculer le rapport des masses."
            ) from exc

        return _finite_result("rapport des masses", value)

    @property
    def neutron_star_compactness(self) -> float:
        """Compacité C = M_NS / R_NS en unités G = c = 1."""

        p = self.parameters
        try:
            value = p.neutron_star_mass / p.neutron_star_radius
        except (OverflowError, ZeroDivisionError) as exc:
            raise DisruptionLimitError(
                "Impossible de calculer la compacité."
            ) from exc

        return _finite_result("compacité de l'étoile", value)

    @property
    def tidal_radius_newtonian(self) -> float:
        """
        Échelle de marée newtonienne :

            r_t = R_NS (M_BH / M_NS)^(1/3)

        Le coefficient numérique dépend de la définition
        retenue pour la limite de disruption.
        """

        p = self.parameters

        # Forme logarithmique pour limiter les débordements
        # intermédiaires lors du calcul du rapport des masses.
        log_radius = (
            math.log(p.neutron_star_radius)
            + (
                math.log(p.black_hole_mass)
                - math.log(p.neutron_star_mass)
            ) / 3.0
        )

        if log_radius > math.log(float.fromhex("0x1.fffffffffffffp+1023")):
            raise DisruptionLimitError(
                "Le rayon de marée dépasse la plage numérique représentable."
            )

        value = math.exp(log_radius)

        return _finite_result("rayon de marée newtonien", value)

    @property
    def dimensionless_spin(self) -> float:
        """Spin adimensionnel chi = a / M_BH."""

        p = self.parameters
        value = p.black_hole_spin / p.black_hole_mass

        if not math.isfinite(value):
            raise DisruptionLimitError(
                "Le spin adimensionnel n'est pas fini."
            )

        return value

    @property
    def horizon_radius(self) -> float:
        """
        Rayon externe de l'horizon de Kerr :

            r_+ = M (1 + sqrt(1 - chi²))

        où chi = a / M.
        """

        p = self.parameters
        chi = self.dimensionless_spin

        # Factorisation qui évite de former M² - a².
        radicand = max(0.0, (1.0 - abs(chi)) * (1.0 + abs(chi)))

        value = p.black_hole_mass * (
            1.0 + math.sqrt(radicand)
        )

        return _finite_result("rayon de l'horizon", value)

    @property
    def isco_radius(self) -> float:
        """
        Rayon ISCO équatorial de Kerr.

        Formule de Bardeen, Press et Teukolsky.

        Le spin effectif est :
            chi_eff = +|chi| pour une orbite prograde ;
            chi_eff = -|chi| pour une orbite rétrograde.

        Le résultat est exprimé en kilomètres géométriques.
        """

        p = self.parameters
        chi = abs(self.dimensionless_spin)

        if p.orbit_orientation == "prograde":
            a_eff = chi
        else:
            a_eff = -chi

        one_plus = max(0.0, 1.0 + a_eff)
        one_minus = max(0.0, 1.0 - a_eff)

        z1 = (
            1.0
            + (1.0 - a_eff**2) ** (1.0 / 3.0)
            * (
                one_plus ** (1.0 / 3.0)
                + one_minus ** (1.0 / 3.0)
            )
        )

        z2 = math.sqrt(
            3.0 * a_eff**2 + z1**2
        )

        sign = 1.0 if a_eff >= 0.0 else -1.0

        radicand = (
            (3.0 - z1)
            * (3.0 + z1 + 2.0 * z2)
        )

        # La formule exacte donne un radicand non négatif.
        # La protection ne masque qu'une éventuelle erreur
        # d'arrondi de très faible amplitude.
        tolerance = 1e-14 * max(1.0, abs(z1))

        if radicand < -tolerance:
            raise DisruptionLimitError(
                "Radicand négatif dans le calcul de l'ISCO."
            )

        radicand = max(0.0, radicand)

        r_isco_dimensionless = (
            3.0
            + z2
            - sign * math.sqrt(radicand)
        )

        value = p.black_hole_mass * r_isco_dimensionless

        return _finite_result("rayon ISCO", value)

    @property
    def tidal_radius_to_horizon_ratio(self) -> float:
        """Rapport entre l'échelle de marée et l'horizon."""

        value = self.tidal_radius_newtonian / self.horizon_radius
        return _finite_result("rapport rayon de marée/horizon", value)

    @property
    def tidal_radius_to_isco_ratio(self) -> float:
        """Rapport entre l'échelle de marée et l'ISCO."""

        value = self.tidal_radius_newtonian / self.isco_radius
        return _finite_result("rapport rayon de marée/ISCO", value)

    @property
    def disruption_outside_horizon_estimate(self) -> bool:
        """
        Indicateur géométrique simplifié :

        True si l'échelle de marée newtonienne dépasse le rayon
        externe de l'horizon.

        Ce résultat ne prouve pas qu'une disruption observable
        se produit.
        """

        return (
            self.tidal_radius_newtonian
            > self.horizon_radius
        )

    @property
    def disruption_outside_isco_estimate(self) -> bool:
        """
        Indicateur simplifié comparant l'échelle de marée à l'ISCO
        équatorial.

        Ce critère n'est ni nécessaire ni suffisant pour établir
        une disruption observable.
        """

        return (
            self.tidal_radius_newtonian
            > self.isco_radius
        )

    def summary(self) -> dict[str, float | bool | str]:
        """Retourne les résultats principaux sous forme de dictionnaire."""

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
    """Tests algébriques élémentaires et vérifications de robustesse."""

    non_rotating = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=0.0,
        )
    )

    assert math.isclose(
        non_rotating.horizon_radius,
        20.0,
        rel_tol=1e-12,
    )

    assert math.isclose(
        non_rotating.isco_radius,
        60.0,
        rel_tol=1e-12,
    )

    expected_tidal_radius = (
        12.0 * (10.0 / 1.4) ** (1.0 / 3.0)
    )

    assert math.isclose(
        non_rotating.tidal_radius_newtonian,
        expected_tidal_radius,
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

    extremal_prograde = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=10.0,
            orbit_orientation="prograde",
        )
    )

    extremal_retrograde = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=10.0,
            orbit_orientation="retrograde",
        )
    )

    assert math.isclose(
        extremal_prograde.horizon_radius,
        10.0,
        rel_tol=1e-12,
    )

    assert math.isclose(
        extremal_prograde.isco_radius,
        10.0,
        rel_tol=1e-10,
    )

    assert math.isclose(
        extremal_retrograde.isco_radius,
        90.0,
        rel_tol=1e-10,
    )

    # Le rayon ISCO ne doit pas dépendre du signe fourni
    # pour a lorsque l'orientation est définie séparément.
    negative_spin = DisruptionLimitModel(
        DisruptionParameters(
            black_hole_mass=10.0,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            black_hole_spin=-8.0,
            orbit_orientation="prograde",
        )
    )

    assert math.isclose(
        negative_spin.isco_radius,
        prograde.isco_radius,
        rel_tol=1e-12,
    )

    # Les valeurs booléennes et non réelles doivent être refusées.
    invalid_cases = (
        {"black_hole_mass": True},
        {"neutron_star_mass": "1.4"},
        {"neutron_star_radius": 12 + 1j},
        {"black_hole_spin": float("nan")},
    )

    defaults = {
        "black_hole_mass": 10.0,
        "neutron_star_mass": 1.4,
        "neutron_star_radius": 12.0,
        "black_hole_spin": 0.0,
    }

    for invalid in invalid_cases:
        values = defaults | invalid
        try:
            model = DisruptionLimitModel(
                DisruptionParameters(**values)
            )
        except DisruptionLimitError:
            pass
        else:
            raise AssertionError(
                f"Paramètre invalide accepté : {invalid}"
            )

    try:
        DisruptionLimitModel(
            DisruptionParameters(
                black_hole_mass=10.0,
                neutron_star_mass=1.4,
                neutron_star_radius=12.0,
                black_hole_spin=0.0,
                orbit_orientation="inclined",
            )
        )
    except DisruptionLimitError:
        pass
    else:
        raise AssertionError(
            "Une orientation orbitale invalide a été acceptée."
        )

    # Vérification du dictionnaire récapitulatif.
    result = non_rotating.summary()

    assert result["mass_ratio"] > 0.0
    assert result["horizon_radius"] == non_rotating.horizon_radius
    assert result["orbit_orientation"] == "prograde"

    print(
        "disruption_limit.py : "
        "tests algébriques et de validation réussis."
    )


if __name__ == "__main__":
    self_test()
