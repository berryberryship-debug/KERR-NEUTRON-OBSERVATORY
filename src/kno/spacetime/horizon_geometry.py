
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
horizon_geometry.py
===================

KERR_NEUTRON_OBSERVATORY
Module : géométrie des horizons de Kerr

Responsabilité
--------------
Calculer et caractériser les surfaces caractéristiques
de la géométrie de Kerr en coordonnées de Boyer-Lindquist.

Convention
----------
Unités géométriques : G = c = 1.

Paramètres physiques :
    M > 0
    |a| <= M

Coordonnées :
    (t, r, theta, phi)

Domaine angulaire :
    0 <= theta <= pi

Quantités calculées
------------------
- Horizon extérieur et intérieur.
- Séparation radiale des horizons.
- Fonction Delta de Kerr.
- Surface limite stationnaire.
- Paramètre de spin réduit.
- Paramètre d'extrémalité.
- Aire de l'horizon.
- Vitesse angulaire de l'horizon.
- Gravité de surface.
- Classification de l'ergorégion.

Limites physiques
-----------------
Ce module concerne exclusivement la géométrie exacte de Kerr.

Il ne calcule pas :
    - les géodésiques ;
    - les coordonnées régulières à travers l'horizon ;
    - la dynamique d'accrétion ;
    - les horizons d'une métrique perturbée ;
    - les propriétés d'un horizon non-Kerr.

Les formules de Kerr ne doivent pas être réutilisées
automatiquement pour une métrique perturbée.

Précautions numériques
----------------------
Les paramètres sont validés avant calcul.
Les calculs intermédiaires sont formulés pour réduire
les pertes de précision près de l'extrémalité.
Les résultats non représentables en flottant fini
sont rejetés explicitement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from .kerr_metric import KerrParameters


# =====================================================================
# Validation numérique
# =====================================================================

def _real_finite(value: object, name: str) -> float:
    """
    Convertit une valeur réelle en float après validation stricte.

    Les booléens, chaînes, complexes et valeurs non finies
    sont rejetés.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} doit être un nombre réel, non booléen."
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} ne peut pas être représenté comme float."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _finite_result(value: float, name: str) -> float:
    """Vérifie qu'un résultat numérique est fini."""
    if not math.isfinite(value):
        raise ValueError(
            f"Le résultat de {name} dépasse le domaine numérique fini."
        )

    return value


def _validated_parameters(
    params: KerrParameters,
) -> tuple[float, float]:
    """
    Valide les paramètres physiques de Kerr et retourne
    leurs représentations flottantes.

    Conditions :
        M > 0
        |a| <= M
    """
    if not isinstance(params, KerrParameters):
        raise TypeError(
            "params doit être une instance de KerrParameters."
        )

    mass = _real_finite(params.M, "M")
    spin = _real_finite(params.a, "a")

    if mass <= 0.0:
        raise ValueError(
            "La masse M doit être strictement positive."
        )

    if abs(spin) > mass:
        raise ValueError(
            "Un trou noir de Kerr exige |a| <= M."
        )

    return mass, spin


def _validate_tolerance(
    tolerance: object,
    name: str,
) -> float:
    """Valide une tolérance absolue non négative."""
    result = _real_finite(tolerance, name)

    if result < 0.0:
        raise ValueError(
            f"{name} doit être positive ou nulle."
        )

    return result


def _validated_angle(theta: object) -> float:
    """Valide un angle polaire dans [0, pi]."""
    angle = _real_finite(theta, "theta")

    if not 0.0 <= angle <= math.pi:
        raise ValueError(
            "theta doit appartenir à l'intervalle [0, pi]."
        )

    return angle


def _validated_radius(radius: object) -> float:
    """Valide une coordonnée radiale réelle et finie."""
    return _real_finite(radius, "r")


# =====================================================================
# Validation publique
# =====================================================================

def validate_parameters(
    params: KerrParameters,
) -> None:
    """
    Vérifie les conditions d'existence d'un trou noir de Kerr :

        M > 0
        |a| <= M

    Lève TypeError ou ValueError si les paramètres sont invalides.
    """
    _validated_parameters(params)


# =====================================================================
# Paramètres sans dimension
# =====================================================================

def dimensionless_spin(
    params: KerrParameters,
) -> float:
    """
    Retourne le spin réduit :

        chi = a / M
    """
    mass, spin = _validated_parameters(params)

    return _finite_result(
        spin / mass,
        "dimensionless_spin",
    )


def extremality_parameter(
    params: KerrParameters,
) -> float:
    """
    Retourne :

        epsilon = sqrt(1 - chi^2)

    epsilon = 0 correspond à Kerr extrême.
    epsilon = 1 correspond à Schwarzschild.
    """
    chi = dimensionless_spin(params)

    # Factorisation évitant une soustraction de deux carrés.
    radicand = (1.0 - abs(chi)) * (1.0 + abs(chi))

    return math.sqrt(max(0.0, radicand))


def is_extremal(
    params: KerrParameters,
    *,
    atol: float = 1e-12,
) -> bool:
    """
    Vérifie si le trou noir est extrême à la tolérance absolue donnée.

    Une tolérance nulle est autorisée : elle correspond
    à une comparaison exacte en arithmétique flottante.
    """
    mass, spin = _validated_parameters(params)
    tolerance = _validate_tolerance(atol, "atol")

    return math.isclose(
        abs(spin),
        mass,
        rel_tol=0.0,
        abs_tol=tolerance,
    )


# =====================================================================
# Horizons
# =====================================================================

def _horizon_parameters(
    params: KerrParameters,
) -> tuple[float, float, float]:
    """
    Retourne M, a et epsilon.

    epsilon = sqrt(1 - (a/M)^2)
    """
    mass, spin = _validated_parameters(params)
    chi = spin / mass

    epsilon = math.sqrt(
        max(
            0.0,
            (1.0 - abs(chi)) * (1.0 + abs(chi)),
        )
    )

    return mass, spin, epsilon


def outer_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon de l'horizon extérieur :

        r_plus = M (1 + epsilon)
    """
    mass, _, epsilon = _horizon_parameters(params)

    return _finite_result(
        mass * (1.0 + epsilon),
        "outer_horizon_radius",
    )


def inner_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon de l'horizon intérieur :

        r_minus = M (1 - epsilon)

    Forme numériquement stabilisée :

        r_minus = M chi^2 / (1 + epsilon)
    """
    mass, spin, epsilon = _horizon_parameters(params)

    chi = spin / mass

    result = mass * (
        (chi * chi) / (1.0 + epsilon)
    )

    return _finite_result(
        result,
        "inner_horizon_radius",
    )


def horizon_separation(
    params: KerrParameters,
) -> float:
    """
    Séparation radiale :

        delta_r = r_plus - r_minus
                = 2 M epsilon
    """
    mass, _, epsilon = _horizon_parameters(params)

    return _finite_result(
        2.0 * mass * epsilon,
        "horizon_separation",
    )


def delta_function(
    r: float,
    params: KerrParameters,
) -> float:
    """
    Fonction Delta de Kerr :

        Delta = r^2 - 2 M r + a^2

    Les horizons sont les racines de Delta.
    """
    radius = _validated_radius(r)
    mass, spin = _validated_parameters(params)

    result = (
        radius * radius
        - 2.0 * mass * radius
        + spin * spin
    )

    return _finite_result(
        result,
        "delta_function",
    )


# =====================================================================
# Surface limite stationnaire et ergorégion
# =====================================================================

def stationary_limit_radius(
    theta: float,
    params: KerrParameters,
) -> float:
    """
    Rayon de la surface limite stationnaire :

        r_erg(theta)
            = M + sqrt(M^2 - a^2 cos^2(theta))

    Forme normalisée :

        r_erg = M [1 + sqrt(1 - chi^2 cos^2(theta))]

    Elle correspond à g_tt = 0 en coordonnées de Boyer-Lindquist.
    """
    angle = _validated_angle(theta)
    mass, spin = _validated_parameters(params)

    chi = spin / mass
    cosine = math.cos(angle)

    radicand = (
        1.0
        - (chi * cosine) ** 2
    )

    result = mass * (
        1.0 + math.sqrt(max(0.0, radicand))
    )

    return _finite_result(
        result,
        "stationary_limit_radius",
    )


def is_inside_ergoregion(
    r: float,
    theta: float,
    params: KerrParameters,
    *,
    atol: float = 0.0,
) -> bool:
    """
    Vérifie si un point se situe entre l'horizon extérieur
    et la surface limite stationnaire.

    Convention exacte lorsque atol = 0 :

        r_plus <= r < r_erg(theta)

    La frontière de l'horizon extérieur est incluse.
    La frontière de la surface limite stationnaire est exclue.

    atol est une tolérance radiale absolue :
        - elle élargit légèrement la frontière intérieure ;
        - elle resserre la frontière extérieure.

    L'intérieur de l'horizon n'est pas classé comme ergorégion
    au sens de cette fonction.
    """
    radius = _validated_radius(r)
    angle = _validated_angle(theta)
    tolerance = _validate_tolerance(atol, "atol")

    r_plus = outer_horizon_radius(params)
    r_erg = stationary_limit_radius(angle, params)

    return bool(
        radius >= r_plus - tolerance
        and radius < r_erg - tolerance
    )


# =====================================================================
# Aire, vitesse angulaire et gravité de surface
# =====================================================================

def horizon_area(
    params: KerrParameters,
) -> float:
    """
    Aire de l'horizon extérieur :

        A = 4 pi (r_plus^2 + a^2)

    Identité équivalente :

        A = 8 pi M r_plus
    """
    mass, spin = _validated_parameters(params)
    r_plus = outer_horizon_radius(params)

    result = 8.0 * math.pi * mass * r_plus

    return _finite_result(
        result,
        "horizon_area",
    )


def horizon_angular_velocity(
    params: KerrParameters,
) -> float:
    """
    Vitesse angulaire de l'horizon :

        Omega_H = a / (r_plus^2 + a^2)

    Identité équivalente :

        Omega_H = a / (2 M r_plus)
    """
    mass, spin = _validated_parameters(params)
    r_plus = outer_horizon_radius(params)

    denominator = 2.0 * mass * r_plus

    result = spin / denominator

    return _finite_result(
        result,
        "horizon_angular_velocity",
    )


def horizon_surface_gravity(
    params: KerrParameters,
) -> float:
    """
    Gravité de surface de Kerr :

        kappa = (r_plus - r_minus)
                / [2 (r_plus^2 + a^2)]

    Forme équivalente :

        kappa = epsilon / (2 r_plus)

    Pour Kerr extrême :

        kappa = 0.
    """
    mass, _, epsilon = _horizon_parameters(params)
    r_plus = outer_horizon_radius(params)

    result = epsilon / (2.0 * r_plus)

    return _finite_result(
        result,
        "horizon_surface_gravity",
    )


# =====================================================================
# Diagnostic regroupé
# =====================================================================

@dataclass(frozen=True, slots=True)
class HorizonGeometry:
    """
    Ensemble des propriétés géométriques principales
    de l'horizon extérieur de Kerr.
    """

    r_plus: float
    r_minus: float
    separation: float
    dimensionless_spin: float
    extremality: float
    area: float
    angular_velocity: float
    surface_gravity: float
    extremal: bool

    def __post_init__(self) -> None:
        scalar_fields = (
            "r_plus",
            "r_minus",
            "separation",
            "dimensionless_spin",
            "extremality",
            "area",
            "angular_velocity",
            "surface_gravity",
        )

        for name in scalar_fields:
            value = _real_finite(
                getattr(self, name),
                name,
            )
            object.__setattr__(self, name, value)

        if not isinstance(self.extremal, bool):
            raise TypeError(
                "extremal doit être un booléen natif."
            )

        if self.r_plus < 0.0 or self.r_minus < 0.0:
            raise ValueError(
                "Les rayons des horizons doivent être positifs ou nuls."
            )

        if self.r_plus < self.r_minus:
            raise ValueError(
                "r_plus doit être supérieur ou égal à r_minus."
            )

        if self.separation < 0.0:
            raise ValueError(
                "La séparation des horizons ne peut pas être négative."
            )

        if not -1.0 <= self.dimensionless_spin <= 1.0:
            raise ValueError(
                "Le spin réduit doit appartenir à [-1, 1]."
            )

        if not 0.0 <= self.extremality <= 1.0:
            raise ValueError(
                "Le paramètre d'extrémalité doit appartenir à [0, 1]."
            )

        if self.area <= 0.0:
            raise ValueError(
                "L'aire de l'horizon doit être strictement positive."
            )

        if self.surface_gravity < 0.0:
            raise ValueError(
                "La gravité de surface ne peut pas être négative."
            )


def horizon_geometry(
    params: KerrParameters,
) -> HorizonGeometry:
    """
    Calcule les principales propriétés géométriques de Kerr.
    """
    validate_parameters(params)

    return HorizonGeometry(
        r_plus=outer_horizon_radius(params),
        r_minus=inner_horizon_radius(params),
        separation=horizon_separation(params),
        dimensionless_spin=dimensionless_spin(params),
        extremality=extremality_parameter(params),
        area=horizon_area(params),
        angular_velocity=horizon_angular_velocity(params),
        surface_gravity=horizon_surface_gravity(params),
        extremal=is_extremal(params),
    )


# =====================================================================
# Vérifications algébriques
# =====================================================================

def verify_horizon_roots(
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie :

        Delta(r_plus) = 0
        Delta(r_minus) = 0

    atol et rtol doivent être finies et non négatives.
    """
    absolute_tolerance = _validate_tolerance(atol, "atol")
    relative_tolerance = _validate_tolerance(rtol, "rtol")

    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    return (
        math.isclose(
            delta_function(r_plus, params),
            0.0,
            abs_tol=absolute_tolerance,
            rel_tol=relative_tolerance,
        )
        and math.isclose(
            delta_function(r_minus, params),
            0.0,
            abs_tol=absolute_tolerance,
            rel_tol=relative_tolerance,
        )
    )


def verify_area_identity(
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie l'identité :

        A = 8 pi M r_plus

    atol et rtol doivent être finies et non négatives.
    """
    absolute_tolerance = _validate_tolerance(atol, "atol")
    relative_tolerance = _validate_tolerance(rtol, "rtol")

    mass, _ = _validated_parameters(params)

    expected = 8.0 * math.pi * mass * outer_horizon_radius(params)
    actual = horizon_area(params)

    return math.isclose(
        actual,
        expected,
        abs_tol=absolute_tolerance,
        rel_tol=relative_tolerance,
    )


# =====================================================================
# Auto-test
# =====================================================================

def _self_test() -> None:
    """
    Vérifications internes des limites analytiques de Kerr.
    """

    # ---------------------------------------------------------------
    # 1. Schwarzschild
    # ---------------------------------------------------------------

    schwarzschild = KerrParameters(M=1.0, a=0.0)

    assert math.isclose(
        outer_horizon_radius(schwarzschild),
        2.0,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    assert inner_horizon_radius(schwarzschild) == 0.0
    assert horizon_separation(schwarzschild) == 2.0

    assert math.isclose(
        horizon_area(schwarzschild),
        16.0 * math.pi,
        rel_tol=1e-14,
    )

    assert horizon_angular_velocity(schwarzschild) == 0.0

    assert math.isclose(
        horizon_surface_gravity(schwarzschild),
        0.25,
        rel_tol=1e-14,
    )

    # ---------------------------------------------------------------
    # 2. Kerr subextrémal
    # ---------------------------------------------------------------

    kerr = KerrParameters(M=1.0, a=0.8)

    assert verify_horizon_roots(kerr)
    assert verify_area_identity(kerr)

    r_plus = outer_horizon_radius(kerr)
    r_erg = stationary_limit_radius(math.pi / 2.0, kerr)

    assert r_erg > r_plus

    assert is_inside_ergoregion(
        1.5,
        math.pi / 2.0,
        kerr,
    )

    assert not is_inside_ergoregion(
        r_erg,
        math.pi / 2.0,
        kerr,
    )

    # ---------------------------------------------------------------
    # 3. Kerr extrême
    # ---------------------------------------------------------------

    extremal = KerrParameters(M=1.0, a=1.0)

    assert is_extremal(extremal)

    assert outer_horizon_radius(extremal) == 1.0
    assert inner_horizon_radius(extremal) == 1.0
    assert horizon_separation(extremal) == 0.0
    assert horizon_surface_gravity(extremal) == 0.0

    # ---------------------------------------------------------------
    # 4. Spin négatif extrême
    # ---------------------------------------------------------------

    extremal_negative = KerrParameters(M=1.0, a=-1.0)

    assert is_extremal(extremal_negative)
    assert horizon_angular_velocity(extremal_negative) == -0.5

    # ---------------------------------------------------------------
    # 5. Diagnostic regroupé
    # ---------------------------------------------------------------

    diagnostic = horizon_geometry(kerr)

    assert diagnostic.r_plus > diagnostic.r_minus
    assert diagnostic.area > 0.0
    assert diagnostic.extremality > 0.0
    assert not diagnostic.extremal

    print("horizon_geometry.py : self-test OK")


if __name__ == "__main__":
    _self_test()
