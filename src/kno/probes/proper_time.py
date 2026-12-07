
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/proper_time.py

Calcul du temps propre le long d'une trajectoire temporelle.

Convention métrique :
    signature (-, +, +, +)

Pour une trajectoire x^mu(lambda), de vecteur tangent
    v^mu = dx^mu / d(lambda),

le taux de temps propre est :

    d(tau)/d(lambda) = sqrt(-g_mu_nu v^mu v^nu)

La trajectoire doit être temporelle :
    g_mu_nu v^mu v^nu < 0

Cas particulier :
si lambda est déjà le temps propre et si v est une quadrivitesse
normalisée, alors g(v, v) = -1 et d(tau)/d(lambda) = 1.

Ce module :
- calcule le taux local de temps propre ;
- intègre le temps propre sur des échantillons de trajectoire ;
- estime éventuellement les tangentes par différences finies ;
- calcule d(tau)/dt pour une trajectoire paramétrée par
  le temps coordonné ;
- ne résout pas les équations géodésiques.

La fonction metric_function doit recevoir un vecteur de quatre
coordonnées et retourner une matrice métrique 4x4.

Unités : unités géométriques, sauf indication contraire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
MetricFunction = Callable[[FloatArray], FloatArray]


class ProperTimeError(ValueError):
    """Erreur liée au calcul du temps propre."""


@dataclass(frozen=True)
class ProperTimeResult:
    """
    Résultat d'une intégration du temps propre.

    Attributes
    ----------
    proper_time:
        Temps propre total intégré.

    parameter_span:
        Étendue du paramètre lambda.

    rates:
        Valeurs de d(tau)/d(lambda).

    interval_contributions:
        Contributions de chaque intervalle à l'intégrale.

    norm_values:
        Valeurs de g(v, v), qui doivent être négatives
        pour une trajectoire temporelle.

    """

    proper_time: float
    parameter_span: float
    rates: FloatArray
    interval_contributions: FloatArray
    norm_values: FloatArray


def _as_vector4(
    values: NDArray[np.float64],
    name: str,
) -> FloatArray:
    """Valide et convertit un vecteur de quatre composantes."""

    array = np.asarray(values, dtype=float)

    if array.shape != (4,):
        raise ProperTimeError(
            f"{name} doit avoir la forme (4,), "
            f"forme reçue : {array.shape}."
        )

    if not np.all(np.isfinite(array)):
        raise ProperTimeError(
            f"{name} contient des valeurs non finies."
        )

    return array


def _validate_metric(
    metric_function: MetricFunction,
    coordinates: FloatArray,
) -> FloatArray:
    """Évalue et valide la métrique en un point."""

    metric = np.asarray(
        metric_function(coordinates),
        dtype=float,
    )

    if metric.shape != (4, 4):
        raise ProperTimeError(
            "La métrique doit être une matrice 4x4."
        )

    if not np.all(np.isfinite(metric)):
        raise ProperTimeError(
            "La métrique contient des valeurs non finies."
        )

    if not np.allclose(
        metric,
        metric.T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ProperTimeError(
            "La métrique doit être symétrique."
        )

    return metric


def metric_norm(
    metric_function: MetricFunction,
    coordinates: FloatArray,
    tangent: FloatArray,
) -> float:
    """
    Calcule g_mu_nu v^mu v^nu.

    Le vecteur tangent est dx^mu/d(lambda).
    """

    x = _as_vector4(coordinates, "coordinates")
    v = _as_vector4(tangent, "tangent")

    metric = _validate_metric(metric_function, x)

    value = float(v @ metric @ v)

    if not np.isfinite(value):
        raise ProperTimeError(
            "La norme métrique calculée n'est pas finie."
        )

    return value


def proper_time_rate(
    metric_function: MetricFunction,
    coordinates: FloatArray,
    tangent: FloatArray,
    *,
    tolerance: float = 1e-12,
) -> float:
    """
    Calcule d(tau)/d(lambda).

    Retourne sqrt(-g(v,v)) pour une trajectoire temporelle.

    Une trajectoire nulle ou spatiale est rejetée.
    """

    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ProperTimeError(
            "tolerance doit être finie et positive ou nulle."
        )

    norm = metric_norm(
        metric_function,
        coordinates,
        tangent,
    )

    if norm >= -tolerance:
        raise ProperTimeError(
            "Le vecteur tangent n'est pas strictement temporel : "
            f"g(v,v) = {norm:.16g}."
        )

    return float(np.sqrt(-norm))


def integrate_proper_time(
    metric_function: MetricFunction,
    parameters: NDArray[np.float64],
    positions: NDArray[np.float64],
    tangents: NDArray[np.float64],
    *,
    tolerance: float = 1e-12,
) -> ProperTimeResult:
    """
    Intègre le temps propre le long d'une trajectoire échantillonnée.

    Parameters
    ----------
    metric_function:
        Fonction recevant x[0:4] et retournant g_mu_nu.

    parameters:
        Valeurs strictement croissantes du paramètre lambda,
        de forme (n,).

    positions:
        Coordonnées x^mu(lambda), de forme (n, 4).

    tangents:
        Dérivées dx^mu/dlambda, de forme (n, 4).

    Integration:
        La règle du trapèze est appliquée à d(tau)/d(lambda).

    Important
    ---------
    Si lambda = tau et si les tangentes sont des quadrivitesses
    normalisées, le résultat doit être égal à l'étendue de lambda.
    """

    lam = np.asarray(parameters, dtype=float)
    x = np.asarray(positions, dtype=float)
    v = np.asarray(tangents, dtype=float)

    if lam.ndim != 1 or lam.size < 2:
        raise ProperTimeError(
            "parameters doit être un vecteur contenant "
            "au moins deux échantillons."
        )

    if x.shape != (lam.size, 4):
        raise ProperTimeError(
            "positions doit avoir la forme (n, 4)."
        )

    if v.shape != (lam.size, 4):
        raise ProperTimeError(
            "tangents doit avoir la forme (n, 4)."
        )

    if not (
        np.all(np.isfinite(lam))
        and np.all(np.isfinite(x))
        and np.all(np.isfinite(v))
    ):
        raise ProperTimeError(
            "Les données d'entrée contiennent des valeurs non finies."
        )

    intervals = np.diff(lam)

    if np.any(intervals <= 0.0):
        raise ProperTimeError(
            "Les paramètres doivent être strictement croissants."
        )

    rates = np.empty(lam.size, dtype=float)
    norms = np.empty(lam.size, dtype=float)

    for index in range(lam.size):
        norms[index] = metric_norm(
            metric_function,
            x[index],
            v[index],
        )

        if norms[index] >= -tolerance:
            raise ProperTimeError(
                "Trajectoire non temporelle à l'indice "
                f"{index} : g(v,v) = {norms[index]:.16g}."
            )

        rates[index] = np.sqrt(-norms[index])

    contributions = (
        0.5
        * (rates[:-1] + rates[1:])
        * intervals
    )

    total = float(np.sum(contributions))

    return ProperTimeResult(
        proper_time=total,
        parameter_span=float(lam[-1] - lam[0]),
        rates=rates,
        interval_contributions=contributions,
        norm_values=norms,
    )


def estimate_tangents(
    parameters: NDArray[np.float64],
    positions: NDArray[np.float64],
) -> FloatArray:
    """
    Estime dx^mu/dlambda par différences finies.

    Utilise des différences centrées à l'intérieur du domaine
    et des différences unilatérales aux extrémités.

    Cette estimation n'impose aucune normalisation temporelle.
    """

    lam = np.asarray(parameters, dtype=float)
    x = np.asarray(positions, dtype=float)

    if lam.ndim != 1 or lam.size < 2:
        raise ProperTimeError(
            "parameters doit contenir au moins deux valeurs."
        )

    if x.shape != (lam.size, 4):
        raise ProperTimeError(
            "positions doit avoir la forme (n, 4)."
        )

    if not (
        np.all(np.isfinite(lam))
        and np.all(np.isfinite(x))
    ):
        raise ProperTimeError(
            "Les données contiennent des valeurs non finies."
        )

    if np.any(np.diff(lam) <= 0.0):
        raise ProperTimeError(
            "Les paramètres doivent être strictement croissants."
        )

    return np.asarray(
        np.gradient(
            x,
            lam,
            axis=0,
            edge_order=1,
        ),
        dtype=float,
    )


def proper_time_from_path(
    metric_function: MetricFunction,
    parameters: NDArray[np.float64],
    positions: NDArray[np.float64],
    *,
    tolerance: float = 1e-12,
) -> ProperTimeResult:
    """
    Estime le temps propre à partir des seules positions échantillonnées.

    Les tangentes sont estimées numériquement.

    Cette méthode est moins précise qu'une intégration utilisant
    les tangentes calculées directement par le solveur dynamique.
    """

    tangents = estimate_tangents(
        parameters,
        positions,
    )

    return integrate_proper_time(
        metric_function,
        parameters,
        positions,
        tangents,
        tolerance=tolerance,
    )


def proper_time_rate_coordinate_time(
    metric_function: MetricFunction,
    coordinates: FloatArray,
    tangent_per_coordinate_time: FloatArray,
    *,
    tolerance: float = 1e-12,
) -> float:
    """
    Calcule d(tau)/dt pour une trajectoire paramétrée par t.

    tangent_per_coordinate_time représente :

        dx^mu / dt

    Dans des coordonnées où x[0] = t, sa première composante
    vaut normalement 1.

    Le résultat est local et dépend de la métrique au point considéré.
    """

    tangent = _as_vector4(
        tangent_per_coordinate_time,
        "tangent_per_coordinate_time",
    )

    if not np.isclose(
        tangent[0],
        1.0,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ProperTimeError(
            "Pour une paramétrisation par le temps coordonné, "
            "dx[0]/dt doit être égal à 1."
        )

    return proper_time_rate(
        metric_function,
        coordinates,
        tangent,
        tolerance=tolerance,
    )


# ---------------------------------------------------------------------
# Tests analytiques autonomes
# ---------------------------------------------------------------------

def minkowski_metric(
    coordinates: FloatArray,
) -> FloatArray:
    """Métrique de Minkowski en coordonnées cartésiennes."""

    del coordinates

    return np.diag(
        [-1.0, 1.0, 1.0, 1.0]
    )


def run_self_tests() -> None:
    """
    Tests élémentaires dans l'espace-temps de Minkowski.

    Ces tests sont exécutés uniquement si le fichier est lancé
    directement.
    """

    # Test 1 : observateur inertiel au repos.
    duration = 10.0

    parameters = np.linspace(
        0.0,
        duration,
        101,
    )

    positions = np.zeros((101, 4))
    positions[:, 0] = parameters

    tangents = np.zeros((101, 4))
    tangents[:, 0] = 1.0

    result = integrate_proper_time(
        minkowski_metric,
        parameters,
        positions,
        tangents,
    )

    assert np.isclose(
        result.proper_time,
        duration,
        rtol=1e-12,
        atol=1e-12,
    )

    # Test 2 : observateur inertiel à vitesse constante.
    speed = 0.6

    positions_moving = np.zeros((101, 4))
    positions_moving[:, 0] = parameters
    positions_moving[:, 1] = speed * parameters

    tangents_moving = np.zeros((101, 4))
    tangents_moving[:, 0] = 1.0
    tangents_moving[:, 1] = speed

    result_moving = integrate_proper_time(
        minkowski_metric,
        parameters,
        positions_moving,
        tangents_moving,
    )

    expected = duration * np.sqrt(1.0 - speed**2)

    assert np.isclose(
        result_moving.proper_time,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    # Test 3 : paramètre lambda déjà égal au temps propre.
    proper_parameters = np.linspace(
        0.0,
        duration,
        101,
    )

    proper_positions = np.zeros((101, 4))
    proper_positions[:, 0] = np.sqrt(1.0 + speed**2) * proper_parameters
    proper_positions[:, 1] = speed * proper_parameters

    proper_tangents = np.zeros((101, 4))
    proper_tangents[:, 0] = np.sqrt(1.0 + speed**2)
    proper_tangents[:, 1] = speed

    normalized_result = integrate_proper_time(
        minkowski_metric,
        proper_parameters,
        proper_positions,
        proper_tangents,
    )

    assert np.isclose(
        normalized_result.proper_time,
        duration,
        rtol=1e-12,
        atol=1e-12,
    )

    assert np.allclose(
        normalized_result.norm_values,
        -1.0,
        rtol=1e-12,
        atol=1e-12,
    )

    # Test 4 : rejet d'une trajectoire nulle.
    null_tangent = np.array(
        [1.0, 1.0, 0.0, 0.0]
    )

    try:
        proper_time_rate(
            minkowski_metric,
            np.zeros(4),
            null_tangent,
        )
    except ProperTimeError:
        pass
    else:
        raise AssertionError(
            "Une trajectoire nulle aurait dû être rejetée."
        )

    # Test 5 : calcul direct de d(tau)/dt.
    rate = proper_time_rate_coordinate_time(
        minkowski_metric,
        np.zeros(4),
        np.array([1.0, speed, 0.0, 0.0]),
    )

    assert np.isclose(
        rate,
        np.sqrt(1.0 - speed**2),
        rtol=1e-12,
        atol=1e-12,
    )


if __name__ == "__main__":
    run_self_tests()
    print("Proper-time self-tests: OK")
