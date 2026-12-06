
"""Conventions et conversions physiques communes du projet KNO.

Convention interne :
    G = c = 1
    Les longueurs et masses géométriques sont exprimées en kilomètres.
    Les fréquences géométriques sont exprimées en km^-1.
    Les densités géométriques sont exprimées en km^-2.

Les conversions SI sont effectuées aux frontières des modèles.
"""

from __future__ import annotations

import math


# Constantes physiques SI
G_SI = 6.67430e-11                 # m^3 kg^-1 s^-2
C_SI = 299792458.0                 # m s^-1
SOLAR_MASS_KG = 1.98847e30         # kg


class UnitsError(ValueError):
    """Erreur de validation ou de conversion d'unité."""


def _finite(value: float, name: str) -> float:
    """Convertit une valeur en float et vérifie sa finitude."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise UnitsError(f"{name} doit être un nombre réel fini.") from exc

    if not math.isfinite(result):
        raise UnitsError(f"{name} doit être fini.")

    return result


def solar_masses_to_geometric_mass(mass_solar: float) -> float:
    """Convertit une masse solaire en kilomètres géométriques.

    Entrée : masse en unités de masse solaire.
    Sortie : masse géométrique en kilomètres.

    M_geo = G * M_SI / c²
    """
    mass_solar = _finite(mass_solar, "mass_solar")

    if mass_solar <= 0.0:
        raise UnitsError("La masse solaire doit être positive.")

    mass_kg = mass_solar * SOLAR_MASS_KG

    return G_SI * mass_kg / C_SI**2 / 1000.0


def frequency_geometric_to_hz(frequency_geo: float) -> float:
    """Convertit une fréquence géométrique en km^-1 vers les Hz.

    f_Hz = f_geo * c / 1000
    """
    frequency_geo = _finite(frequency_geo, "frequency_geo")

    if frequency_geo <= 0.0:
        raise UnitsError("La fréquence géométrique doit être positive.")

    return frequency_geo * C_SI / 1000.0


def geometric_density_to_si(density_geometric: float) -> float:
    """Convertit une densité géométrique en km^-2 vers kg/m^3.

    Convention :
        rho_geo = G * rho_SI / c²

    L'entrée km^-2 est d'abord convertie en m^-2.
    """
    density_geometric = _finite(
        density_geometric,
        "density_geometric",
    )

    if density_geometric < 0.0:
        raise UnitsError(
            "La densité géométrique doit être non négative."
        )

    density_per_m2 = density_geometric / 1e6

    return density_per_m2 * C_SI**2 / G_SI


def kilometres_to_geometric_length(length_km: float) -> float:
    """Valide une longueur en kilomètres géométriques.

    En unités G=c=1, sa valeur numérique reste inchangée.
    """
    length_km = _finite(length_km, "length_km")

    if length_km <= 0.0:
        raise UnitsError("La longueur doit être positive.")

    return length_km


def _self_test() -> None:
    """Vérifications élémentaires des conversions."""
    solar_mass_length = solar_masses_to_geometric_mass(1.0)

    assert math.isclose(
        solar_mass_length,
        1.4766250385,
        rel_tol=1e-8,
    )

    frequency = frequency_geometric_to_hz(1.0)
    assert math.isclose(frequency, C_SI / 1000.0)

    density = geometric_density_to_si(1.0)
    assert math.isclose(
        density,
        C_SI**2 / (G_SI * 1e6),
    )

    assert kilometres_to_geometric_length(10.0) == 10.0

    for invalid in (0.0, -1.0, float("nan"), float("inf")):
        try:
            solar_masses_to_geometric_mass(invalid)
        except UnitsError:
            pass
        else:
            raise AssertionError(
                f"La masse invalide {invalid!r} a été acceptée."
            )


if __name__ == "__main__":
    _self_test()
    print("UNITÉS : tests élémentaires réussis.")
