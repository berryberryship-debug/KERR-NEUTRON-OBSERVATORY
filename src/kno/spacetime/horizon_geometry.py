
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
horizon_geometry.py
===================

KERR_NEUTRON_OBSERVATORY
Module : géométrie des horizons de Kerr

Convention
----------
Unités géométriques : G = c = 1.

Paramètres :
    M > 0
    |a| <= M

Coordonnées :
    (t, r, theta, phi)

Domaine angulaire :
    0 <= theta <= pi

Responsabilités
---------------
- Rayon des horizons intérieur et extérieur.
- Séparation des horizons.
- Fonction Delta de Kerr.
- Surface limite stationnaire.
- Classification de l'ergorégion.
- Spin réduit et paramètre d'extrémalité.
- Aire de l'horizon.
- Vitesse angulaire de l'horizon.
- Gravité de surface.
- Diagnostic géométrique cohérent.
- Vérifications indépendantes des identités de Kerr.

Limites
-------
Ce module concerne la géométrie exacte de Kerr.

Il ne calcule pas :
    - les géodésiques ;
    - les coordonnées régulières à travers l'horizon ;
    - la dynamique d'accrétion ;
    - les horizons de métriques perturbées ;
    - les propriétés d'un horizon non-Kerr.

Les formules de Kerr ne doivent pas être transposées
automatiquement à une métrique perturbée.

Précautions numériques
----------------------
- Les tolérances d'extrémalité sont sans dimension.
- Le rayon intérieur utilise une forme limitant
  les sous-dépassements intermédiaires.
- La séparation évite un produit intermédiaire inutile.
- Delta utilise sa forme factorisée.
- Les racines sont vérifiées indépendamment par
  une expression développée et normalisée.
- L'identité d'aire compare deux expressions distinctes.
- HorizonGeometry contrôle les relations entre ses champs.

Les résultats non représentables en flottant fini
sont rejetés explicitement.

Validation
----------
Les fonctions de ce module ne constituent pas, à elles seules,
une validation numérique de l'ensemble du projet KNO.

Le bloc _self_test() fournit des contrôles internes.
Il doit être complété par l'exécution de la suite pytest.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from .kerr_metric import KerrParameters


# =====================================================================
# Constantes internes
# =====================================================================

_EXTREMALITY_ATOL_DEFAULT = 1e-12

# Tolérance relative utilisée pour les invariants internes
# du diagnostic HorizonGeometry.
_GEOMETRY_RTOL = 1e-9

# Tolérance absolue sans dimension pour les quantités
# normalisées de HorizonGeometry.
_GEOMETRY_ATOL = 1e-15


# =====================================================================
# Validation numérique
# =====================================================================

def _real_finite(value: object, name: str) -> float:
    """Valide une valeur réelle finie et la convertit en float."""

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
    """Rejette un résultat non fini."""

    if not math.isfinite(value):
        raise ValueError(
            f"Le résultat de {name} dépasse le domaine numérique fini."
        )

    return value


def _validated_parameters(
    params: KerrParameters,
) -> tuple[float, float]:
    """Valide les paramètres de Kerr et retourne (M, a)."""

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


def _close(
    first: float,
    second: float,
    *,
    rel_tol: float = _GEOMETRY_RTOL,
    abs_tol: float = 0.0,
) -> bool:
    """Comparaison contrôlée de deux valeurs finies."""

    return math.isclose(
        first,
        second,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


# =====================================================================
# Validation publique
# =====================================================================

def validate_parameters(params: KerrParameters) -> None:
    """Vérifie M > 0 et |a| <= M."""

    _validated_parameters(params)


# =====================================================================
# Paramètres sans dimension
# =====================================================================

def dimensionless_spin(params: KerrParameters) -> float:
    """Retourne chi = a / M."""

    mass, spin = _validated_parameters(params)

    return _finite_result(
        spin / mass,
        "dimensionless_spin",
    )


def extremality_parameter(params: KerrParameters) -> float:
    """
    Retourne epsilon = sqrt(1 - chi^2).

    epsilon = 0 : Kerr extrême.
    epsilon = 1 : Schwarzschild.
    """

    chi = dimensionless_spin(params)
    absolute_chi = abs(chi)

    # Forme factorisée pour limiter la perte de précision
    # lorsque |chi| est proche de 1.
    radicand = (
        (1.0 - absolute_chi)
        * (1.0 + absolute_chi)
    )

    return math.sqrt(max(0.0, radicand))


def is_extremal(
    params: KerrParameters,
    *,
    atol: float = _EXTREMALITY_ATOL_DEFAULT,
) -> bool:
    """
    Détermine si le spin réduit est numériquement extrême.

    Critère :

        abs(|chi| - 1) <= atol

    atol est sans dimension.

    La classification est donc indépendante de l'échelle
    de masse du trou noir.

    Une tolérance nulle demande une égalité exacte
    en arithmétique flottante.
    """

    tolerance = _validate_tolerance(atol, "atol")
    chi = dimensionless_spin(params)

    return math.isclose(
        abs(chi),
        1.0,
        rel_tol=0.0,
        abs_tol=tolerance,
    )


# =====================================================================
# Paramètres des horizons
# =====================================================================

def _horizon_parameters(
    params: KerrParameters,
) -> tuple[float, float, float]:
    """Retourne M, a et epsilon."""

    mass, spin = _validated_parameters(params)

    chi = spin / mass
    absolute_chi = abs(chi)

    radicand = (
        (1.0 - absolute_chi)
        * (1.0 + absolute_chi)
    )

    epsilon = math.sqrt(max(0.0, radicand))

    return mass, spin, epsilon


# =====================================================================
# Horizons
# =====================================================================

def outer_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon extérieur :

        r_plus = M (1 + epsilon)
    """

    mass, _, epsilon = _horizon_parameters(params)

    result = mass * (1.0 + epsilon)

    return _finite_result(
        result,
        "outer_horizon_radius",
    )


def inner_horizon_radius(
    params: KerrParameters,
) -> float:
    """
    Rayon intérieur :

        r_minus = M chi^2 / (1 + epsilon)

    Forme de calcul :

        r_minus = |a| * |chi| / (1 + epsilon)

    Cette organisation évite de calculer chi^2 avant
    sa multiplication par M. Elle préserve ainsi certains
    rayons représentables qui seraient perdus par
    sous-dépassement intermédiaire.
    """

    mass, spin, epsilon = _horizon_parameters(params)

    chi = abs(spin / mass)

    result = (
        abs(spin)
        * (chi / (1.0 + epsilon))
    )

    return _finite_result(
        result,
        "inner_horizon_radius",
    )


def horizon_separation(
    params: KerrParameters,
) -> float:
    """
    Séparation :

        delta_r = 2 M epsilon

    L'ordre des opérations évite de calculer 2*M
    avant multiplication par epsilon.
    """

    mass, _, epsilon = _horizon_parameters(params)

    result = mass * (2.0 * epsilon)

    return _finite_result(
        result,
        "horizon_separation",
    )


def delta_function(
    r: float,
    params: KerrParameters,
) -> float:
    """
    Fonction Delta de Kerr :

        Delta = r^2 - 2 M r + a^2

    Forme factorisée :

        Delta = (r - r_plus)(r - r_minus)

    Cette forme réduit les annulations numériques
    lors de l'évaluation près des horizons.

    Elle ne supprime toutefois pas toutes les limites
    de précision en virgule flottante.
    """

    radius = _validated_radius(r)

    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    result = (
        (radius - r_plus)
        * (radius - r_minus)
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
    Surface limite stationnaire :

        r_erg(theta) =
            M [1 + sqrt(1 - chi^2 cos^2(theta))]

    Correspond à g_tt = 0 en coordonnées
    de Boyer-Lindquist.
    """

    angle = _validated_angle(theta)
    mass, spin = _validated_parameters(params)

    chi = spin / mass
    x = abs(chi * math.cos(angle))

    # Forme factorisée du radicande.
    radicand = (
        (1.0 - x)
        * (1.0 + x)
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
    Vérifie si le point appartient à l'ergorégion :

        r_plus <= r < r_erg(theta)

    Avec atol = 0 :
        - l'horizon extérieur est inclus ;
        - la surface limite stationnaire est exclue ;
        - l'intérieur de l'horizon est exclu.

    atol est une tolérance radiale absolue.
    Elle élargit la frontière intérieure et resserre
    la frontière extérieure.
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

        A = 8 pi M r_plus

    Identité équivalente :

        A = 4 pi (r_plus^2 + a^2)

    L'identité est vérifiée séparément par
    verify_area_identity().
    """

    mass, _ = _validated_parameters(params)
    r_plus = outer_horizon_radius(params)

    result = (
        8.0
        * math.pi
        * mass
        * r_plus
    )

    return _finite_result(
        result,
        "horizon_area",
    )


def horizon_angular_velocity(
    params: KerrParameters,
) -> float:
    """
    Vitesse angulaire de l'horizon :

        Omega_H = a / (2 M r_plus)

    Forme équivalente :

        Omega_H = chi / (2 r_plus)

    Évite le produit intermédiaire 2*M*r_plus.
    """

    mass, spin = _validated_parameters(params)

    chi = spin / mass
    r_plus = outer_horizon_radius(params)

    result = 0.5 * chi / r_plus

    return _finite_result(
        result,
        "horizon_angular_velocity",
    )


def horizon_surface_gravity(
    params: KerrParameters,
) -> float:
    """
    Gravité de surface :

        kappa = epsilon / (2 r_plus)

    Forme équivalente :

        kappa = 0.5 * [epsilon / (1 + epsilon)] / M

    Cette organisation évite le calcul intermédiaire
    2*r_plus.
    """

    mass, _, epsilon = _horizon_parameters(params)

    result = (
        0.5
        * (epsilon / (1.0 + epsilon))
        / mass
    )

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
    Diagnostic regroupé des propriétés de l'horizon.

    Les champs sont contrôlés individuellement et
    collectivement.

    Les invariants vérifiés sont notamment :

        r_plus > 0
        r_minus >= 0
        separation >= 0
        separation ~= r_plus - r_minus

        extremality ~= sqrt(1 - chi^2)

        r_plus ~= M (1 + epsilon)
        r_minus ~= M chi^2 / (1 + epsilon)

        area ~= 8 pi M r_plus
        angular_velocity ~= chi / (2 r_plus)
        surface_gravity ~= epsilon / (2 r_plus)

    La masse M est reconstruite à partir des deux rayons :

        M = (r_plus + r_minus) / 2

    Le booléen extremal utilise le même seuil sans dimension
    que is_extremal().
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

        # ---------------------------------------------------------
        # 1. Contraintes individuelles
        # ---------------------------------------------------------

        if self.r_plus <= 0.0:
            raise ValueError(
                "r_plus doit être strictement positif."
            )

        if self.r_minus < 0.0:
            raise ValueError(
                "r_minus ne peut pas être négatif."
            )

        if self.r_minus > self.r_plus:
            raise ValueError(
                "r_minus doit être inférieur ou égal à r_plus."
            )

        if self.separation < 0.0:
            raise ValueError(
                "La séparation ne peut pas être négative."
            )

        if not -1.0 <= self.dimensionless_spin <= 1.0:
            raise ValueError(
                "Le spin réduit doit appartenir à [-1, 1]."
            )

        if not 0.0 <= self.extremality <= 1.0:
            raise ValueError(
                "L'extrémalité doit appartenir à [0, 1]."
            )

        if self.area <= 0.0:
            raise ValueError(
                "L'aire doit être strictement positive."
            )

        if self.surface_gravity < 0.0:
            raise ValueError(
                "La gravité de surface ne peut pas être négative."
            )

        # ---------------------------------------------------------
        # 2. Reconstruction de la masse
        # ---------------------------------------------------------

        # Cette forme évite le débordement de r_plus + r_minus.
        mass = (
            0.5 * self.r_plus
            + 0.5 * self.r_minus
        )

        if not math.isfinite(mass) or mass <= 0.0:
            raise ValueError(
                "La masse reconstruite à partir des rayons est invalide."
            )

        chi = self.dimensionless_spin
        absolute_chi = abs(chi)

        epsilon_expected = math.sqrt(
            max(
                0.0,
                (1.0 - absolute_chi)
                * (1.0 + absolute_chi),
            )
        )

        # ---------------------------------------------------------
        # 3. Cohérence du paramètre d'extrémalité
        # ---------------------------------------------------------

        if not _close(
            self.extremality,
            epsilon_expected,
            rel_tol=_GEOMETRY_RTOL,
            abs_tol=_GEOMETRY_ATOL,
        ):
            raise ValueError(
                "extremality est incohérent avec dimensionless_spin."
            )

        # ---------------------------------------------------------
        # 4. Cohérence des rayons
        # ---------------------------------------------------------

        expected_r_plus = mass * (1.0 + epsilon_expected)

        expected_r_minus = (
            mass
            * absolute_chi
            * (absolute_chi / (1.0 + epsilon_expected))
        )

        if not _close(
            self.r_plus,
            expected_r_plus,
        ):
            raise ValueError(
                "r_plus est incohérent avec la masse et le spin."
            )

        if not _close(
            self.r_minus,
            expected_r_minus,
        ):
            raise ValueError(
                "r_minus est incohérent avec la masse et le spin."
            )

        # ---------------------------------------------------------
        # 5. Cohérence de la séparation
        # ---------------------------------------------------------

        expected_separation = mass * (
            2.0 * epsilon_expected
        )

        if not _close(
            self.separation,
            expected_separation,
        ):
            raise ValueError(
                "separation est incohérente avec l'extrémalité."
            )

        # Contrôle complémentaire de la différence des rayons.
        # Une tolérance relative plus large est utilisée ici
        # à cause de la soustraction de deux valeurs proches
        # près de l'extrémalité.
        direct_separation = self.r_plus - self.r_minus

        if not _close(
            self.separation,
            direct_separation,
            rel_tol=1e-7,
        ):
            raise ValueError(
                "separation ne correspond pas à r_plus - r_minus."
            )

        # ---------------------------------------------------------
        # 6. Cohérence du booléen d'extrémalité
        # ---------------------------------------------------------

        expected_extremal = math.isclose(
            absolute_chi,
            1.0,
            rel_tol=0.0,
            abs_tol=_EXTREMALITY_ATOL_DEFAULT,
        )

        if self.extremal is not expected_extremal:
            raise ValueError(
                "Le booléen extremal est incohérent avec le spin réduit."
            )

        # ---------------------------------------------------------
        # 7. Cohérence des observables géométriques
        # ---------------------------------------------------------

        expected_area = (
            8.0
            * math.pi
            * mass
            * self.r_plus
        )

        expected_angular_velocity = (
            0.5 * chi / self.r_plus
        )

        expected_surface_gravity = (
            0.5
            * (epsilon_expected / (1.0 + epsilon_expected))
            / mass
        )

        if not _close(
            self.area,
            expected_area,
        ):
            raise ValueError(
                "area est incohérente avec les rayons et la masse."
            )

        if not _close(
            self.angular_velocity,
            expected_angular_velocity,
        ):
            raise ValueError(
                "angular_velocity est incohérente avec le spin."
            )

        if not _close(
            self.surface_gravity,
            expected_surface_gravity,
        ):
            raise ValueError(
                "surface_gravity est incohérente avec l'extrémalité."
            )


def horizon_geometry(
    params: KerrParameters,
) -> HorizonGeometry:
    """Calcule les propriétés géométriques principales de Kerr."""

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
# Vérifications algébriques indépendantes
# =====================================================================

def verify_horizon_roots(
    params: KerrParameters,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> bool:
    """
    Vérifie les deux racines de Delta.

    La vérification est indépendante de delta_function(),
    qui utilise la forme factorisée.

    Ici, la forme développée normalisée est utilisée :

        Delta / M^2 =
            (r/M)^2 - 2(r/M) + chi^2

    Le résidu est sans dimension.

    Critère :

        abs(residu) <= atol + rtol * echelle

    où :

        echelle = (r/M)^2 + 2 abs(r/M) + chi^2

    Les deux tolérances sont donc sans dimension.
    """

    absolute_tolerance = _validate_tolerance(
        atol,
        "atol",
    )

    relative_tolerance = _validate_tolerance(
        rtol,
        "rtol",
    )

    mass, spin = _validated_parameters(params)

    chi = spin / mass

    r_plus = outer_horizon_radius(params)
    r_minus = inner_horizon_radius(params)

    def normalized_residual(radius: float) -> bool:

        x = radius / mass

        residual = (
            x * x
            - 2.0 * x
            + chi * chi
        )

        scale = (
            x * x
            + 2.0 * abs(x)
            + chi * chi
        )

        threshold = (
            absolute_tolerance
            + relative_tolerance * scale
        )

        return abs(residual) <= threshold

    return bool(
        normalized_residual(r_plus)
        and normalized_residual(r_minus)
    )


def verify_area_identity(
    params: KerrParameters,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie indépendamment l'identité d'aire :

        A = 4 pi (r_plus^2 + a^2)
          = 8 pi M r_plus

    horizon_area() utilise la seconde expression.

    Cette fonction calcule indépendamment la première.
    """

    absolute_tolerance = _validate_tolerance(
        atol,
        "atol",
    )

    relative_tolerance = _validate_tolerance(
        rtol,
        "rtol",
    )

    _, spin = _validated_parameters(params)

    r_plus = outer_horizon_radius(params)

    try:
        quadratic_sum = math.fsum(
            (
                r_plus * r_plus,
                spin * spin,
            )
        )
    except OverflowError as exc:
        raise ValueError(
            "Débordement lors du calcul indépendant de l'aire."
        ) from exc

    area_from_radius = _finite_result(
        4.0 * math.pi * quadratic_sum,
        "verify_area_identity",
    )

    area_from_mass = horizon_area(params)

    return math.isclose(
        area_from_radius,
        area_from_mass,
        rel_tol=relative_tolerance,
        abs_tol=absolute_tolerance,
    )


# =====================================================================
# Auto-tests internes
# =====================================================================

def _self_test() -> None:
    """
    Vérifications internes des limites analytiques,
    des invariants et de certains cas d'échelle.
    """

    # ---------------------------------------------------------------
    # 1. Schwarzschild
    # ---------------------------------------------------------------

    schwarzschild = KerrParameters(
        M=1.0,
        a=0.0,
    )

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

    assert not is_extremal(schwarzschild)

    # Schwarzschild reste non extrême quelle que soit
    # l'échelle de masse, tant que les paramètres sont représentables.
    assert not is_extremal(
        KerrParameters(M=1e6, a=0.0)
    )

    assert not is_extremal(
        KerrParameters(M=1e-6, a=0.0)
    )

    # ---------------------------------------------------------------
    # 2. Kerr subextrémal
    # ---------------------------------------------------------------

    kerr = KerrParameters(
        M=1.0,
        a=0.8,
    )

    assert verify_horizon_roots(kerr)
    assert verify_area_identity(kerr)

    r_plus = outer_horizon_radius(kerr)
    r_minus = inner_horizon_radius(kerr)

    assert r_plus > r_minus

    assert math.isclose(
        horizon_separation(kerr),
        r_plus - r_minus,
        rel_tol=1e-7,
        abs_tol=0.0,
    )

    # Comparaison de Delta factorisé avec la formule développée.
    for test_r in (0.0, 0.5, 2.0, 3.0):

        direct = (
            test_r * test_r
            - 2.0 * test_r
            + 0.8 ** 2
        )

        factorized = delta_function(
            test_r,
            kerr,
        )

        assert math.isclose(
            factorized,
            direct,
            rel_tol=1e-14,
            abs_tol=1e-14,
        )

    # ---------------------------------------------------------------
    # 3. Ergorégion
    # ---------------------------------------------------------------

    equator = math.pi / 2.0

    r_erg = stationary_limit_radius(
        equator,
        kerr,
    )

    assert r_erg > r_plus

    assert is_inside_ergoregion(
        1.5,
        equator,
        kerr,
    )

    assert not is_inside_ergoregion(
        r_erg,
        equator,
        kerr,
    )

    assert is_inside_ergoregion(
        r_plus,
        equator,
        kerr,
    )

    assert not is_inside_ergoregion(
        r_plus - 1e-6,
        equator,
        kerr,
    )

    # ---------------------------------------------------------------
    # 4. Invariance d'échelle
    # ---------------------------------------------------------------

    kerr_large = KerrParameters(
        M=1e6,
        a=0.8e6,
    )

    assert not is_extremal(kerr_large)
    assert verify_horizon_roots(kerr_large)
    assert verify_area_identity(kerr_large)

    # Même spin réduit, même extrémalité.
    assert math.isclose(
        dimensionless_spin(kerr),
        dimensionless_spin(kerr_large),
        rel_tol=1e-14,
    )

    assert math.isclose(
        extremality_parameter(kerr),
        extremality_parameter(kerr_large),
        rel_tol=1e-14,
    )

    # ---------------------------------------------------------------
    # 5. Kerr extrême
    # ---------------------------------------------------------------

    extremal = KerrParameters(
        M=1.0,
        a=1.0,
    )

    assert is_extremal(extremal)

    assert outer_horizon_radius(extremal) == 1.0
    assert inner_horizon_radius(extremal) == 1.0
    assert horizon_separation(extremal) == 0.0
    assert horizon_surface_gravity(extremal) == 0.0

    assert verify_horizon_roots(extremal)
    assert verify_area_identity(extremal)

    # ---------------------------------------------------------------
    # 6. Spin négatif
    # ---------------------------------------------------------------

    extremal_negative = KerrParameters(
        M=1.0,
        a=-1.0,
    )

    assert is_extremal(extremal_negative)

    assert horizon_angular_velocity(
        extremal_negative
    ) == -0.5

    # ---------------------------------------------------------------
    # 7. Extrémalité indépendante de l'échelle
    # ---------------------------------------------------------------

    extremal_large = KerrParameters(
        M=1e6,
        a=1e6,
    )

    assert is_extremal(extremal_large)
    assert horizon_separation(extremal_large) == 0.0

    # ---------------------------------------------------------------
    # 8. Diagnostic regroupé
    # ---------------------------------------------------------------

    diagnostic = horizon_geometry(kerr)

    assert diagnostic.r_plus > diagnostic.r_minus
    assert diagnostic.area > 0.0
    assert diagnostic.extremality > 0.0
    assert not diagnostic.extremal

    diagnostic_extremal = horizon_geometry(extremal)

    assert diagnostic_extremal.extremal
    assert diagnostic_extremal.separation == 0.0

    # ---------------------------------------------------------------
    # 9. Robustesse des produits intermédiaires
    # ---------------------------------------------------------------

    big = KerrParameters(
        M=1e200,
        a=0.8e200,
    )

    omega = horizon_angular_velocity(big)
    kappa = horizon_surface_gravity(big)
    separation = horizon_separation(big)

    assert math.isfinite(omega)
    assert math.isfinite(kappa)
    assert math.isfinite(separation)

    assert omega > 0.0
    assert kappa > 0.0
    assert separation > 0.0

    # ---------------------------------------------------------------
    # 10. Sous-dépassement du carré du spin réduit
    # ---------------------------------------------------------------

    tiny_chi = 1e-200
    large_mass = 1e308
    tiny_spin = large_mass * tiny_chi

    tiny_inner = inner_horizon_radius(
        KerrParameters(
            M=large_mass,
            a=tiny_spin,
        )
    )

    # Le rayon intérieur théorique est de l'ordre de 1e-92.
    assert tiny_inner > 0.0
    assert math.isfinite(tiny_inner)

    # ---------------------------------------------------------------
    # 11. Contrôle de cohérence du diagnostic
    # ---------------------------------------------------------------

    try:
        HorizonGeometry(
            r_plus=2.0,
            r_minus=0.0,
            separation=2.0,
            dimensionless_spin=0.0,
            extremality=0.5,  # incohérent avec chi = 0
            area=16.0 * math.pi,
            angular_velocity=0.0,
            surface_gravity=0.25,
            extremal=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "HorizonGeometry aurait dû rejeter "
            "un paramètre d'extrémalité incohérent."
        )

    print("horizon_geometry.py : self-test OK")


if __name__ == "__main__":
    _self_test()
