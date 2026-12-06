#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
baseline_kerr.py
================

KERR_NEUTRON_OBSERVATORY
Expérience E0 : banc cinématique de référence en géométrie de Kerr.

Rôle
----
Définit la cinématique équatoriale circulaire des émetteurs, miroirs
et observateurs dans la métrique de Kerr :
    - Rayons des horizons et surface limite stationnaire (ergosurface) ;
    - Vitesse angulaire géodésique Omega = dphi/dt ;
    - Facteur de dilatation temporelle dtau/dt ;
    - Quadrivitesse u^mu normalisée (u_mu u^mu = -1) ;
    - Diagnostics de résidu et détection des régimes non temporels (sphère de photons).

Conventions
-----------
- Unités géométrisées : G = c = 1.
- Signature métrique  : (-, +, +, +).
- Coordonnées         : Boyer-Lindquist (t, r, theta, phi).
- Masse du trou noir  : M > 0.
- Spin adimensionné   : a_star = a / M avec |a_star| <= 1.
- Géodésiques circulaires : strictement équatoriales (theta = pi/2, u^theta = 0).
- La stabilité orbitale (ISCO) n'est pas imposée, mais la condition
  de genre temps (au-dessus de la sphère de photons) est strictement vérifiée.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from kno.spacetime.kerr_metric import (
    KerrParameters,
    ergosurface_radius as _shared_ergosurface_radius,
    inner_horizon_radius as _shared_inner_horizon_radius,
    metric as _shared_metric,
    outer_horizon_radius as _shared_outer_horizon_radius,
)


class BaselineKerrError(ValueError):
    """Exception levée en cas de paramètre invalide ou d'échec cinématique dans Kerr."""


def _finite_float(value: float, name: str) -> float:
    """Convertit un scalaire en flottant et exige une valeur finie."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BaselineKerrError(f"{name} doit être un nombre fini.") from exc

    if not math.isfinite(result):
        raise BaselineKerrError(f"{name} doit être fini (non NaN, non Inf).")

    return result


def _shared_parameters(mass: float, spin_parameter: float) -> KerrParameters:
    """Construit et valide l'objet KerrParameters via le module partagé."""
    mass_value = _finite_float(mass, "Masse M")
    spin_value = _finite_float(spin_parameter, "Paramètre de spin a")

    try:
        return KerrParameters(M=mass_value, a=spin_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BaselineKerrError(f"Paramètres métriques invalides : {exc}") from exc


@dataclass(frozen=True, slots=True)
class KerrBaselineParameters:
    """
    Paramètres physiques de l'expérience cinématique dans Kerr.

    Attributs :
        mass               : Masse M du trou noir (M > 0).
        dimensionless_spin : Spin sans dimension chi = a / M (|chi| <= 1).
        radius             : Rayon orbital circulaire r > 0.
        prograde           : Sens orbital relatif au spin (+z).
        theta              : Colatitude d'évaluation de l'ergosurface (défaut pi/2).
    """

    mass: float
    dimensionless_spin: float
    radius: float
    prograde: bool = True
    theta: float = math.pi / 2.0

    def __post_init__(self) -> None:
        mass = _finite_float(self.mass, "Masse M")
        spin = _finite_float(self.dimensionless_spin, "Spin sans dimension chi")
        radius = _finite_float(self.radius, "Rayon orbital r")
        theta = _finite_float(self.theta, "Angle polaire theta")

        if mass <= 0.0:
            raise BaselineKerrError(
                "La masse du trou noir doit être strictement positive."
            )

        if abs(spin) > 1.0:
            raise BaselineKerrError(
                "Le spin sans dimension chi = a/M doit appartenir à [-1, 1]."
            )

        if radius <= 0.0:
            raise BaselineKerrError(
                "Le rayon orbital doit être strictement positif."
            )

        if not 0.0 <= theta <= math.pi:
            raise BaselineKerrError(
                "L'angle polaire theta doit appartenir à [0, pi]."
            )

        if not isinstance(self.prograde, bool):
            raise BaselineKerrError(
                "Le paramètre prograde doit être un booléen."
            )

        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "dimensionless_spin", spin)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "theta", theta)


@dataclass(frozen=True, slots=True)
class KerrBaselineResult:
    """Observables et états calculés pour l'expérience cinématique de base."""

    mass: float
    spin_parameter: float
    dimensionless_spin: float
    radius: float
    horizon_outer: float
    horizon_inner: float
    ergosurface_radius: float
    angular_velocity: float
    time_dilation_factor: float
    four_velocity: tuple[float, float, float, float]
    normalization_residual: float
    orbit_direction: str
    outside_outer_horizon: bool


def horizon_radii(
    mass: float,
    spin_parameter: float,
) -> tuple[float, float]:
    """
    Retourne les rayons des horizons interne (r-) et externe (r+).
    Ordre public de retour : (inner, outer).
    """
    params = _shared_parameters(mass, spin_parameter)

    try:
        inner = _shared_inner_horizon_radius(params)
        outer = _shared_outer_horizon_radius(params)
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(f"Échec du calcul des horizons : {exc}") from exc

    return float(inner), float(outer)


def ergosurface_radius(
    mass: float,
    spin_parameter: float,
    theta: float,
) -> float:
    """Retourne le rayon de la surface limite stationnaire externe r_E(theta)."""
    params = _shared_parameters(mass, spin_parameter)
    theta_value = _finite_float(theta, "Angle polaire theta")

    if not 0.0 <= theta_value <= math.pi:
        raise BaselineKerrError("L'angle polaire doit appartenir à [0, pi].")

    try:
        return float(_shared_ergosurface_radius(theta_value, params))
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(f"Échec du calcul de l'ergosurface : {exc}") from exc


def _effective_spin_sign(spin_parameter: float, *, prograde: bool) -> tuple[float, float]:
    """
    Extrait l'amplitude absolue du spin |a| et le signe d'orientation effective s.

    s = +1 si prograde (orbite dans le sens du moment cinétique du trou noir),
    s = -1 si rétrograde.
    """
    abs_a = abs(spin_parameter)
    sign = 1.0 if prograde else -1.0
    return abs_a, sign


def circular_orbit_angular_velocity(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """
    Retourne la vitesse angulaire géodésique dphi/dt pour une orbite circulaire équatoriale :

        Omega = s * sqrt(M) / (r^(3/2) + s * a * sqrt(M))

    où s = +1 (prograde) ou -1 (retrograde), avec a = |a|.
    """
    mass_value = _finite_float(mass, "Masse M")
    radius_value = _finite_float(radius, "Rayon r")
    spin_value = _finite_float(spin_parameter, "Spin a")

    _shared_parameters(mass_value, spin_value)

    if mass_value <= 0.0 or radius_value <= 0.0:
        raise BaselineKerrError("La masse et le rayon doivent être strictement positifs.")

    if not isinstance(prograde, bool):
        raise BaselineKerrError("prograde doit être un booléen.")

    abs_a, sign = _effective_spin_sign(spin_value, prograde=prograde)

    denominator = radius_value**1.5 + sign * abs_a * math.sqrt(mass_value)

    if not math.isfinite(denominator) or denominator <= 1e-14:
        raise BaselineKerrError(
            f"Vitesse angulaire indéfinie (dénominateur singulier : {denominator:.3e})."
        )

    return sign * math.sqrt(mass_value) / denominator


def circular_orbit_time_dilation(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> float:
    """
    Retourne le facteur de dilatation temporelle dtau/dt pour une orbite circulaire équatoriale :

        (dtau/dt)^2 = 1 - 3M/r + 2 * s * a * sqrt(M) / r^(3/2)

    Exige un radicande strictement positif (orbite de genre temps, r > r_ph).
    """
    mass_value = _finite_float(mass, "Masse M")
    radius_value = _finite_float(radius, "Rayon r")
    spin_value = _finite_float(spin_parameter, "Spin a")

    _shared_parameters(mass_value, spin_value)

    if mass_value <= 0.0 or radius_value <= 0.0:
        raise BaselineKerrError("La masse et le rayon doivent être strictement positifs.")

    if not isinstance(prograde, bool):
        raise BaselineKerrError("prograde doit être un booléen.")

    abs_a, sign = _effective_spin_sign(spin_value, prograde=prograde)

    radicand = (
        1.0
        - 3.0 * mass_value / radius_value
        + 2.0 * sign * abs_a * math.sqrt(mass_value) / (radius_value**1.5)
    )

    if not math.isfinite(radicand) or radicand <= 0.0:
        raise BaselineKerrError(
            f"L'orbite circulaire à r = {radius_value:.4f} n'est pas de genre temps "
            f"(radicande (dtau/dt)^2 = {radicand:.6e} <= 0). "
            f"Le rayon se situe sur ou sous la sphère de photons équatoriale."
        )

    return math.sqrt(radicand)


def _equatorial_metric_components(
    mass: float,
    spin_parameter: float,
    radius: float,
) -> tuple[float, float, float]:
    """
    Retourne g_tt, g_tphi et g_phiphi à theta = pi/2.
    La métrique est extraite du module partagé avec signature (-, +, +, +).
    """
    params = _shared_parameters(mass, spin_parameter)
    radius_value = _finite_float(radius, "Rayon r")

    if radius_value <= 0.0:
        raise BaselineKerrError("Le rayon doit être strictement positif.")

    try:
        tensor = _shared_metric(
            radius_value,
            math.pi / 2.0,
            params,
        )
    except (ValueError, ArithmeticError) as exc:
        raise BaselineKerrError(f"Erreur d'évaluation métrique : {exc}") from exc

    return (
        float(tensor[0, 0]),
        float(tensor[0, 3]),
        float(tensor[3, 3]),
    )


def circular_orbit_four_velocity(
    mass: float,
    radius: float,
    spin_parameter: float,
    *,
    prograde: bool = True,
) -> tuple[float, float, float, float]:
    """
    Retourne la quadrivitesse u^mu normalisée pour une orbite circulaire équatoriale.

    Ordre des coordonnées : (t, r, theta, phi).
    Pour une orbite circulaire plane :
        u^r = 0
        u^theta = 0
        u^t = dt/dtau = 1 / (dtau/dt)
        u^phi = Omega * u^t
    """
    omega = circular_orbit_angular_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=prograde,
    )

    dilation = circular_orbit_time_dilation(
        mass,
        radius,
        spin_parameter,
        prograde=prograde,
    )

    u_t = 1.0 / dilation
    u_phi = omega * u_t

    return (
        float(u_t),
        0.0,
        0.0,
        float(u_phi),
    )


def evaluate_baseline_kerr(
    parameters: KerrBaselineParameters,
) -> KerrBaselineResult:
    """
    Évalue le scénario cinématique de référence dans Kerr.

    L'orbite circulaire doit se situer strictement à l'extérieur de l'horizon externe r+.
    La condition temporelle (au-dessus de la sphère de photons) est vérifiée
    lors du calcul de la dilatation temporelle.
    """
    if not isinstance(parameters, KerrBaselineParameters):
        raise BaselineKerrError(
            "parameters doit être une instance de KerrBaselineParameters."
        )

    mass = parameters.mass
    a_star = parameters.dimensionless_spin
    radius = parameters.radius
    spin_parameter = a_star * mass

    r_inner, r_outer = horizon_radii(mass, spin_parameter)

    outside_horizon = radius > r_outer
    if not outside_horizon:
        raise BaselineKerrError(
            f"L'observateur circulaire (r = {radius:.4f}) doit être strictement "
            f"extérieur à l'horizon externe (r+ = {r_outer:.4f})."
        )

    omega = circular_orbit_angular_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    dilation = circular_orbit_time_dilation(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    four_velocity = circular_orbit_four_velocity(
        mass,
        radius,
        spin_parameter,
        prograde=parameters.prograde,
    )

    g_tt, g_tphi, g_phiphi = _equatorial_metric_components(
        mass,
        spin_parameter,
        radius,
    )

    u_t, _, _, u_phi = four_velocity

    # g_uv u^u u^v = -1
    norm = (
        g_tt * (u_t**2)
        + 2.0 * g_tphi * u_t * u_phi
        + g_phiphi * (u_phi**2)
    )

    normalization_residual = abs(norm + 1.0)

    r_ergo = ergosurface_radius(
        mass,
        spin_parameter,
        parameters.theta,
    )

    return KerrBaselineResult(
        mass=mass,
        spin_parameter=spin_parameter,
        dimensionless_spin=a_star,
        radius=radius,
        horizon_outer=r_outer,
        horizon_inner=r_inner,
        ergosurface_radius=r_ergo,
        angular_velocity=omega,
        time_dilation_factor=dilation,
        four_velocity=four_velocity,
        normalization_residual=normalization_residual,
        orbit_direction=("prograde" if parameters.prograde else "retrograde"),
        outside_outer_horizon=outside_horizon,
    )


# ============================================================
# TESTS D'AUTO-VALIDATION ANALYTIQUE ET NUMÉRIQUE
# ============================================================

def _run_self_tests() -> None:
    """Vérifications de cohérence analytique, asymptotique et numérique."""
    mass = 1.0

    # 1. Horizons de Schwarzschild (a = 0)
    inner, outer = horizon_radii(mass, 0.0)
    assert math.isclose(inner, 0.0, abs_tol=1e-14), f"r- attendu 0, reçu {inner}"
    assert math.isclose(outer, 2.0, rel_tol=1e-14), f"r+ attendu 2, reçu {outer}"

    # 2. Horizons de Kerr extrémal (a = M)
    inner_ext, outer_ext = horizon_radii(mass, 1.0)
    assert math.isclose(inner_ext, 1.0, rel_tol=1e-14)
    assert math.isclose(outer_ext, 1.0, rel_tol=1e-14)

    # 3. Ergosurface équatoriale de Schwarzschild
    assert math.isclose(
        ergosurface_radius(1.0, 0.0, math.pi / 2.0),
        2.0,
        rel_tol=1e-14,
    )

    # 4. Cinématique circulaire Schwarzschild à r = 10 M
    omega = circular_orbit_angular_velocity(1.0, 10.0, 0.0)
    assert math.isclose(omega, 1.0 / (10.0**1.5), rel_tol=1e-14)

    dilation = circular_orbit_time_dilation(1.0, 10.0, 0.0)
    assert math.isclose(dilation, math.sqrt(0.7), rel_tol=1e-14)

    # 5. Normalisation de la quadrivitesse en limite Schwarzschild
    schwarzschild = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.0,
            radius=10.0,
        )
    )
    assert schwarzschild.normalization_residual < 1e-12, (
        f"Résidu Schwarzschild trop grand : {schwarzschild.normalization_residual}"
    )

    # 6. Normalisation Kerr prograde (a = 0.5 M, r = 10 M)
    prograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.5,
            radius=10.0,
            prograde=True,
        )
    )
    assert prograde.outside_outer_horizon
    assert prograde.normalization_residual < 1e-12, (
        f"Résidu Kerr prograde trop grand : {prograde.normalization_residual}"
    )

    # 7. Normalisation Kerr rétrograde (a = 0.5 M, r = 10 M)
    retrograde = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=0.5,
            radius=10.0,
            prograde=False,
        )
    )
    assert retrograde.orbit_direction == "retrograde"
    assert retrograde.normalization_residual < 1e-12, (
        f"Résidu Kerr rétrograde trop grand : {retrograde.normalization_residual}"
    )

    # 8. Signature métrique : g_tt < 0 en régime asymptotique
    g_tt, _, _ = _equatorial_metric_components(1.0, 0.5, 10.0)
    assert g_tt < 0.0, f"g_tt doit être strictement négatif, obtenu {g_tt}"

    # 9. Rejet des entrées non physiques
    invalid_cases = (
        # Rayon sous l'horizon externe (r = 1.0 M pour a = 0.5 M, r+ ≈ 1.866 M)
        lambda: evaluate_baseline_kerr(
            KerrBaselineParameters(
                mass=1.0,
                dimensionless_spin=0.5,
                radius=1.0,
            )
        ),
        # Masse nulle ou négative
        lambda: KerrBaselineParameters(
            mass=0.0,
            dimensionless_spin=0.0,
            radius=10.0,
        ),
        # Spin super-extrémal (|chi| > 1)
        lambda: KerrBaselineParameters(
            mass=1.0,
            dimensionless_spin=1.05,
            radius=10.0,
        ),
        # Orbite circulaire sous la sphère de photons Schwarzschild (r = 2.5 M < 3 M)
        lambda: circular_orbit_time_dilation(
            1.0,
            2.5,
            0.0,
        ),
    )

    for case in invalid_cases:
        try:
            case()
        except BaselineKerrError:
            pass
        else:
            raise AssertionError(
                "Une entrée physique invalide a été acceptée sans lever BaselineKerrError."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("baseline_kerr.py : auto-tests analytiques et numériques validés avec succès.")
