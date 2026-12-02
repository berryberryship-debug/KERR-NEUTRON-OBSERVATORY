
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/probe_dynamics.py

Dynamique de l'état d'une sonde dans un espace-temps courbe.

Convention :
    signature métrique (-, +, +, +)
    coordonnées x^mu = (t, r, theta, phi)
    unités géométriques G = c = 1

Responsabilités :
- représenter l'état cinématique d'une sonde ;
- calculer la norme métrique de sa quadrivitesse ;
- vérifier sa normalisation temporelle ;
- calculer son accélération propre ;
- distinguer mouvement géodésique et mouvement forcé ;
- fournir le membre droit d'une équation du mouvement.

Équation générale :

    d²x^mu/dtau² =
        -Gamma^mu_alpha_beta u^alpha u^beta
        + f^mu

où f^mu est l'accélération non gravitationnelle exprimée
dans la base de coordonnées.

Pour une sonde libre :
    f^mu = 0

Ce module ne fournit pas de modèle de propulsion, de traînée,
de pression radiative ou d'interaction avec un plasma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
MetricFunction = Callable[[FloatArray], FloatArray]
ChristoffelFunction = Callable[[FloatArray], FloatArray]
ForceFunction = Callable[[FloatArray, FloatArray], FloatArray]


class ProbeDynamicsError(ValueError):
    """Erreur de cohérence ou de calcul dynamique."""


@dataclass(frozen=True)
class ProbeState:
    """
    État cinématique d'une sonde.

    position :
        Coordonnées x^mu.

    four_velocity :
        Quadrivitesse u^mu = dx^mu/dtau.

    proper_time :
        Temps propre associé à l'état.

    mass :
        Masse propre de la sonde, en unités géométriques.
        Une valeur nulle n'est pas admise ici : ce modèle décrit
        exclusivement une sonde massive.
    """

    position: FloatArray
    four_velocity: FloatArray
    proper_time: float
    mass: float

    def __post_init__(self) -> None:
        position = np.asarray(self.position, dtype=float)
        velocity = np.asarray(self.four_velocity, dtype=float)

        if position.shape != (4,):
            raise ProbeDynamicsError(
                "position doit avoir la forme (4,)."
            )

        if velocity.shape != (4,):
            raise ProbeDynamicsError(
                "four_velocity doit avoir la forme (4,)."
            )

        if not (
            np.all(np.isfinite(position))
            and np.all(np.isfinite(velocity))
        ):
            raise ProbeDynamicsError(
                "L'état contient des valeurs non finies."
            )

        if not np.isfinite(self.proper_time):
            raise ProbeDynamicsError(
                "proper_time doit être fini."
            )

        if self.proper_time < 0.0:
            raise ProbeDynamicsError(
                "proper_time ne peut pas être négatif."
            )

        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ProbeDynamicsError(
                "La masse de la sonde doit être strictement positive."
            )

        object.__setattr__(
            self,
            "position",
            position.copy(),
        )

        object.__setattr__(
            self,
            "four_velocity",
            velocity.copy(),
        )


@dataclass(frozen=True)
class DynamicsEvaluation:
    """
    Résultat local de l'évaluation dynamique.

    christoffel_acceleration :
        Contribution gravitationnelle de la connexion.

    applied_acceleration :
        Accélération non gravitationnelle fournie.

    total_coordinate_acceleration :
        Somme des deux contributions.

    four_acceleration :
        Accélération propre exprimée dans la base de coordonnées.
    """

    christoffel_acceleration: FloatArray
    applied_acceleration: FloatArray
    total_coordinate_acceleration: FloatArray
    four_acceleration: FloatArray
    velocity_norm: float


def _validate_metric(
    metric_function: MetricFunction,
    position: FloatArray,
) -> FloatArray:
    metric = np.asarray(
        metric_function(position),
        dtype=float,
    )

    if metric.shape != (4, 4):
        raise ProbeDynamicsError(
            "La métrique doit être une matrice 4x4."
        )

    if not np.all(np.isfinite(metric)):
        raise ProbeDynamicsError(
            "La métrique contient des valeurs non finies."
        )

    if not np.allclose(
        metric,
        metric.T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ProbeDynamicsError(
            "La métrique doit être symétrique."
        )

    return metric


def _validate_christoffel(
    christoffel_function: ChristoffelFunction,
    position: FloatArray,
) -> FloatArray:
    """
    Valide Gamma^mu_alpha_beta.

    Convention de forme :
        (4, 4, 4)
    """

    gamma = np.asarray(
        christoffel_function(position),
        dtype=float,
    )

    if gamma.shape != (4, 4, 4):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel doivent avoir "
            "la forme (4, 4, 4)."
        )

    if not np.all(np.isfinite(gamma)):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel contiennent "
            "des valeurs non finies."
        )

    if not np.allclose(
        gamma,
        np.swapaxes(gamma, 1, 2),
        rtol=1e-9,
        atol=1e-11,
    ):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel doivent être "
            "symétriques sur leurs deux derniers indices."
        )

    return gamma


def four_velocity_norm(
    metric_function: MetricFunction,
    state: ProbeState,
) -> float:
    """Calcule g_mu_nu u^mu u^nu."""

    metric = _validate_metric(
        metric_function,
        state.position,
    )

    velocity = state.four_velocity

    return float(
        velocity @ metric @ velocity
    )


def validate_timelike_state(
    metric_function: MetricFunction,
    state: ProbeState,
    *,
    normalization_tolerance: float = 1e-8,
) -> float:
    """
    Vérifie que la quadrivitesse est normalisée :

        g_mu_nu u^mu u^nu = -1

    Retourne la norme calculée.
    """

    if (
        not np.isfinite(normalization_tolerance)
        or normalization_tolerance < 0.0
    ):
        raise ProbeDynamicsError(
            "normalization_tolerance doit être positive ou nulle."
        )

    norm = four_velocity_norm(
        metric_function,
        state,
    )

    if not np.isclose(
        norm,
        -1.0,
        rtol=normalization_tolerance,
        atol=normalization_tolerance,
    ):
        raise ProbeDynamicsError(
            "Quadrivitesse non normalisée : "
            f"g(u,u) = {norm:.16g}, attendu -1."
        )

    if state.four_velocity[0] <= 0.0:
        raise ProbeDynamicsError(
            "La composante temporelle de la quadrivitesse "
            "doit être positive dans ce système de coordonnées."
        )

    return norm


def christoffel_acceleration(
    christoffel_function: ChristoffelFunction,
    position: FloatArray,
    four_velocity: FloatArray,
) -> FloatArray:
    """
    Calcule l'accélération de connexion :

        a^mu_conn = -Gamma^mu_alpha_beta u^alpha u^beta
    """

    x = np.asarray(position, dtype=float)
    u = np.asarray(four_velocity, dtype=float)

    if x.shape != (4,) or u.shape != (4,):
        raise ProbeDynamicsError(
            "position et four_velocity doivent avoir la forme (4,)."
        )

    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(u))
    ):
        raise ProbeDynamicsError(
            "Les vecteurs contiennent des valeurs non finies."
        )

    gamma = _validate_christoffel(
        christoffel_function,
        x,
    )

    acceleration = -np.einsum(
        "mab,a,b->m",
        gamma,
        u,
        u,
    )

    return np.asarray(
        acceleration,
        dtype=float,
    )


def evaluate_dynamics(
    metric_function: MetricFunction,
    christoffel_function: ChristoffelFunction,
    state: ProbeState,
    applied_acceleration: Optional[FloatArray] = None,
    *,
    normalization_tolerance: float = 1e-8,
    acceleration_tolerance: float = 1e-8,
) -> DynamicsEvaluation:
    """
    Évalue l'équation du mouvement au point considéré.

    applied_acceleration est f^mu dans :

        Du^mu/dtau = f^mu

    Pour une force physique compatible avec une masse constante,
    la quadrivitesse doit rester orthogonale à l'accélération :

        g_mu_nu u^mu f^nu = 0

    La fonction vérifie cette condition.
    """

    validate_timelike_state(
        metric_function,
        state,
        normalization_tolerance=normalization_tolerance,
    )

    if (
        not np.isfinite(acceleration_tolerance)
        or acceleration_tolerance < 0.0
    ):
        raise ProbeDynamicsError(
            "acceleration_tolerance doit être positive ou nulle."
        )

    if applied_acceleration is None:
        applied = np.zeros(4, dtype=float)
    else:
        applied = np.asarray(
            applied_acceleration,
            dtype=float,
        )

    if applied.shape != (4,):
        raise ProbeDynamicsError(
            "applied_acceleration doit avoir la forme (4,)."
        )

    if not np.all(np.isfinite(applied)):
        raise ProbeDynamicsError(
            "L'accélération appliquée contient des valeurs non finies."
        )

    metric = _validate_metric(
        metric_function,
        state.position,
    )

    orthogonality = float(
        state.four_velocity @ metric @ applied
    )

    if abs(orthogonality) > acceleration_tolerance:
        raise ProbeDynamicsError(
            "L'accélération appliquée n'est pas orthogonale "
            "à la quadrivitesse : g(u,f) = "
            f"{orthogonality:.16g}."
        )

    gravity = christoffel_acceleration(
        christoffel_function,
        state.position,
        state.four_velocity,
    )

    total = gravity + applied

    return DynamicsEvaluation(
        christoffel_acceleration=gravity,
        applied_acceleration=applied.copy(),
        total_coordinate_acceleration=total,
        four_acceleration=applied.copy(),
        velocity_norm=four_velocity_norm(
            metric_function,
            state,
        ),
    )


def geodesic_rhs(
    state: ProbeState,
    christoffel_function: ChristoffelFunction,
) -> FloatArray:
    """
    Retourne la dérivée de l'état pour une sonde libre.

    L'état dynamique est représenté par :

        Y = (x^mu, u^mu)

    avec :

        dx^mu/dtau = u^mu
        du^mu/dtau = -Gamma^mu_alpha_beta u^alpha u^beta

    Le vecteur retourné est de forme (8,).
    """

    gravity = christoffel_acceleration(
        christoffel_function,
        state.position,
        state.four_velocity,
    )

    return np.concatenate(
        [
            state.four_velocity,
            gravity,
        ]
    )


def forced_rhs(
    state: ProbeState,
    christoffel_function: ChristoffelFunction,
    force_function: ForceFunction,
) -> FloatArray:
    """
    Retourne la dérivée de l'état pour une sonde forcée.

    force_function reçoit :
        position, quadrivitesse

    et retourne l'accélération propre f^mu.

    La condition g(u,f)=0 est contrôlée par evaluate_dynamics.
    """

    applied = np.asarray(
        force_function(
            state.position.copy(),
            state.four_velocity.copy(),
        ),
        dtype=float,
    )

    evaluation = evaluate_dynamics(
        metric_function=_metric_from_state_unavailable,
        christoffel_function=christoffel_function,
        state=state,
        applied_acceleration=applied,
    )

    return np.concatenate(
        [
            state.four_velocity,
            evaluation.total_coordinate_acceleration,
        ]
    )


def _metric_from_state_unavailable(
    coordinates: FloatArray,
) -> FloatArray:
    """
    Fonction sentinelle interne.

    forced_rhs ne peut pas vérifier g(u,f)=0 sans métrique.
    Cette sentinelle empêche silencieusement un calcul incomplet.
    """

    del coordinates

    raise ProbeDynamicsError(
        "forced_rhs exige une métrique. "
        "Utiliser forced_rhs_with_metric."
    )


def forced_rhs_with_metric(
    metric_function: MetricFunction,
    state: ProbeState,
    christoffel_function: ChristoffelFunction,
    force_function: ForceFunction,
) -> FloatArray:
    """
    Variante complète de forced_rhs avec contrôle métrique.
    """

    applied = np.asarray(
        force_function(
            state.position.copy(),
            state.four_velocity.copy(),
        ),
        dtype=float,
    )

    evaluation = evaluate_dynamics(
        metric_function=metric_function,
        christoffel_function=christoffel_function,
        state=state,
        applied_acceleration=applied,
    )

    return np.concatenate(
        [
            state.four_velocity,
            evaluation.total_coordinate_acceleration,
        ]
    )


# ---------------------------------------------------------------------
# Tests analytiques autonomes
# ---------------------------------------------------------------------

def minkowski_metric(
    coordinates: FloatArray,
) -> FloatArray:
    del coordinates

    return np.diag(
        [-1.0, 1.0, 1.0, 1.0]
    )


def zero_christoffel(
    coordinates: FloatArray,
) -> FloatArray:
    del coordinates

    return np.zeros(
        (4, 4, 4),
        dtype=float,
    )


def run_self_tests() -> None:
    """Tests élémentaires dans l'espace-temps de Minkowski."""

    speed = 0.6
    gamma_lorentz = 1.0 / np.sqrt(1.0 - speed**2)

    state = ProbeState(
        position=np.zeros(4),
        four_velocity=np.array(
            [
                gamma_lorentz,
                gamma_lorentz * speed,
                0.0,
                0.0,
            ]
        ),
        proper_time=0.0,
        mass=1.0,
    )

    # 1. Normalisation de la quadrivitesse.
    norm = validate_timelike_state(
        minkowski_metric,
        state,
    )

    assert np.isclose(
        norm,
        -1.0,
        atol=1e-12,
    )

    # 2. Accélération géodésique nulle en Minkowski.
    acceleration = christoffel_acceleration(
        zero_christoffel,
        state.position,
        state.four_velocity,
    )

    assert np.allclose(
        acceleration,
        np.zeros(4),
        atol=1e-12,
    )

    # 3. Équation géodésique.
    rhs = geodesic_rhs(
        state,
        zero_christoffel,
    )

    assert rhs.shape == (8,)
    assert np.allclose(
        rhs[:4],
        state.four_velocity,
    )
    assert np.allclose(
        rhs[4:],
        np.zeros(4),
    )

    # 4. Accélération appliquée nulle.
    evaluation = evaluate_dynamics(
        metric_function=minkowski_metric,
        christoffel_function=zero_christoffel,
        state=state,
    )

    assert np.allclose(
        evaluation.total_coordinate_acceleration,
        np.zeros(4),
    )

    # 5. Accélération propre orthogonale à u.
    # Pour une accélération spatiale ax, la composante temporelle
    # requise est f^0 = v * f^1.
    spatial_acceleration = 0.01

    applied = np.array(
        [
            speed * gamma_lorentz * spatial_acceleration
            / gamma_lorentz,
            spatial_acceleration,
            0.0,
            0.0,
        ]
    )

    # La condition exacte g(u,f)=0 impose f^0 = speed*f^1.
    applied[0] = speed * applied[1]

    forced = evaluate_dynamics(
        metric_function=minkowski_metric,
        christoffel_function=zero_christoffel,
        state=state,
        applied_acceleration=applied,
    )

    assert np.isclose(
        state.four_velocity
        @ minkowski_metric(state.position)
        @ forced.four_acceleration,
        0.0,
        atol=1e-12,
    )

    # 6. Rejet d'une quadrivitesse non normalisée.
    invalid_state = ProbeState(
        position=np.zeros(4),
        four_velocity=np.array(
            [1.0, 0.0, 0.0, 0.0]
        ),
        proper_time=0.0,
        mass=1.0,
    )

    try:
        validate_timelike_state(
            minkowski_metric,
            invalid_state,
        )
    except ProbeDynamicsError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )


if __name__ == "__main__":
    run_self_tests()
    print("Probe dynamics self-tests: OK")
