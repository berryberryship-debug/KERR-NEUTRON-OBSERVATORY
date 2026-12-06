
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/probe_dynamics.py

Dynamique de l'état d'une sonde dans un espace-temps courbe.

Convention :
    signature métrique (-, +, +, +)
    coordonnées x^μ = (t, r, θ, φ)
    unités géométriques G = c = 1

Équation du mouvement :

    d²x^μ/dτ² = -Γ^μ_αβ u^α u^β + f^μ

où f^μ est l'accélération propre non gravitationnelle.

Le module distingue :
- l'accélération de coordonnées induite par la connexion ;
- l'accélération propre appliquée à la sonde ;
- l'accélération totale dans l'équation du mouvement.

Les fonctions métrique et Christoffel sont injectées par callbacks.
Aucune dépendance directe à une implémentation particulière de KerrMetric.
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


def _finite_scalar(value: float, name: str) -> float:
    """Valide un scalaire réel fini, en rejetant les booléens."""
    if isinstance(value, (bool, np.bool_)):
        raise ProbeDynamicsError(f"{name} doit être un scalaire réel.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeDynamicsError(
            f"{name} doit être un scalaire réel."
        ) from exc

    if not np.isfinite(result):
        raise ProbeDynamicsError(f"{name} doit être fini.")

    return result


def _finite_vector(value: NDArray, name: str) -> FloatArray:
    """Convertit et valide un vecteur réel fini de dimension quatre."""
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeDynamicsError(
            f"{name} doit contenir des valeurs réelles."
        ) from exc

    if vector.shape != (4,):
        raise ProbeDynamicsError(
            f"{name} doit avoir la forme (4,)."
        )

    if not np.all(np.isfinite(vector)):
        raise ProbeDynamicsError(
            f"{name} contient des valeurs non finies."
        )

    return np.array(vector, dtype=float, copy=True)


@dataclass(frozen=True)
class ProbeState:
    """
    État cinématique d'une sonde massive.

    position      : x^μ
    four_velocity : u^μ = dx^μ/dτ
    proper_time   : τ
    mass          : masse propre strictement positive

    Les tableaux internes sont copiés et rendus non modifiables.
    """

    position: FloatArray
    four_velocity: FloatArray
    proper_time: float
    mass: float

    def __post_init__(self) -> None:
        position = _finite_vector(self.position, "position")
        velocity = _finite_vector(
            self.four_velocity,
            "four_velocity",
        )

        proper_time = _finite_scalar(
            self.proper_time,
            "proper_time",
        )
        mass = _finite_scalar(self.mass, "mass")

        if proper_time < 0.0:
            raise ProbeDynamicsError(
                "proper_time doit être non négatif."
            )

        if mass <= 0.0:
            raise ProbeDynamicsError(
                "La masse de la sonde doit être strictement positive."
            )

        position.setflags(write=False)
        velocity.setflags(write=False)

        object.__setattr__(self, "position", position)
        object.__setattr__(self, "four_velocity", velocity)
        object.__setattr__(self, "proper_time", proper_time)
        object.__setattr__(self, "mass", mass)


@dataclass(frozen=True)
class DynamicsEvaluation:
    """Décomposition des accélérations calculées."""

    christoffel_acceleration: FloatArray
    applied_acceleration: FloatArray
    total_coordinate_acceleration: FloatArray
    four_acceleration: FloatArray
    velocity_norm: float


def _validate_metric(
    metric_function: MetricFunction,
    position: FloatArray,
) -> FloatArray:
    """Évalue et valide une métrique covariante g_μν."""

    metric = np.asarray(
        metric_function(position),
        dtype=float,
    )

    if metric.shape != (4, 4):
        raise ProbeDynamicsError(
            "La métrique doit être une matrice 4×4."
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
    Évalue et valide Γ^μ_αβ.

    Convention de stockage :
        gamma[mu, alpha, beta] = Γ^μ_αβ
    """

    gamma = np.asarray(
        christoffel_function(position),
        dtype=float,
    )

    if gamma.shape != (4, 4, 4):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel doivent avoir la forme (4, 4, 4)."
        )

    if not np.all(np.isfinite(gamma)):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel contiennent des valeurs non finies."
        )

    if not np.allclose(
        gamma,
        np.swapaxes(gamma, 1, 2),
        rtol=1e-9,
        atol=1e-11,
    ):
        raise ProbeDynamicsError(
            "Les symboles de Christoffel doivent être symétriques "
            "sur leurs deux derniers indices."
        )

    return gamma


def four_velocity_norm(
    metric_function: MetricFunction,
    state: ProbeState,
) -> float:
    """Calcule g_μν u^μ u^ν."""

    metric = _validate_metric(
        metric_function,
        state.position,
    )

    return float(
        state.four_velocity @ metric @ state.four_velocity
    )


def validate_timelike_state(
    metric_function: MetricFunction,
    state: ProbeState,
    *,
    normalization_tolerance: float = 1e-8,
) -> float:
    """
    Vérifie la normalisation d'une quadrivitesse massive.

    Pour une quadrivitesse paramétrée par le temps propre :

        g_μν u^μ u^ν = -1

    Dans les coordonnées temporelles utilisées ici, u^t doit être positif.
    """

    tolerance = _finite_scalar(
        normalization_tolerance,
        "normalization_tolerance",
    )

    if tolerance < 0.0:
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
        rtol=tolerance,
        atol=tolerance,
    ):
        raise ProbeDynamicsError(
            f"Quadrivitesse non normalisée : "
            f"g(u,u) = {norm:.16g}, attendu -1."
        )

    if state.four_velocity[0] <= 0.0:
        raise ProbeDynamicsError(
            "La composante temporelle u^t doit être positive "
            "dans les coordonnées utilisées."
        )

    return norm


def christoffel_acceleration(
    christoffel_function: ChristoffelFunction,
    position: FloatArray,
    four_velocity: FloatArray,
) -> FloatArray:
    """
    Calcule l'accélération de coordonnées géodésique :

        a^μ = -Γ^μ_αβ u^α u^β
    """

    x = _finite_vector(position, "position")
    u = _finite_vector(four_velocity, "four_velocity")

    gamma = _validate_christoffel(
        christoffel_function,
        x,
    )

    acceleration = -np.einsum(
        "mab,a,b->m",
        gamma,
        u,
        u,
        optimize=True,
    )

    if not np.all(np.isfinite(acceleration)):
        raise ProbeDynamicsError(
            "L'accélération de Christoffel contient des valeurs non finies."
        )

    return np.asarray(acceleration, dtype=float)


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
    Évalue le mouvement géodésique ou forcé.

    applied_acceleration représente l'accélération propre f^μ.

    Pour conserver la normalisation de la quadrivitesse :

        g_μν u^μ f^ν = 0

    L'accélération totale de coordonnées est :

        d²x^μ/dτ² = -Γ^μ_αβ u^α u^β + f^μ
    """

    velocity_norm = validate_timelike_state(
        metric_function,
        state,
        normalization_tolerance=normalization_tolerance,
    )

    tolerance = _finite_scalar(
        acceleration_tolerance,
        "acceleration_tolerance",
    )

    if tolerance < 0.0:
        raise ProbeDynamicsError(
            "acceleration_tolerance doit être positive ou nulle."
        )

    if applied_acceleration is None:
        applied = np.zeros(4, dtype=float)
    else:
        applied = _finite_vector(
            applied_acceleration,
            "applied_acceleration",
        )

    metric = _validate_metric(
        metric_function,
        state.position,
    )

    orthogonality = float(
        state.four_velocity @ metric @ applied
    )

    if abs(orthogonality) > tolerance:
        raise ProbeDynamicsError(
            "L'accélération appliquée n'est pas orthogonale "
            "à la quadrivitesse : "
            f"g(u,f) = {orthogonality:.16g}."
        )

    gravity = christoffel_acceleration(
        christoffel_function,
        state.position,
        state.four_velocity,
    )

    total = gravity + applied

    if not np.all(np.isfinite(total)):
        raise ProbeDynamicsError(
            "L'accélération totale contient des valeurs non finies."
        )

    return DynamicsEvaluation(
        christoffel_acceleration=gravity.copy(),
        applied_acceleration=applied.copy(),
        total_coordinate_acceleration=total.copy(),
        four_acceleration=applied.copy(),
        velocity_norm=velocity_norm,
    )


def geodesic_rhs(
    state: ProbeState,
    christoffel_function: ChristoffelFunction,
) -> FloatArray:
    """
    Membre droit de l'équation géodésique, paramétrée par τ.

    Retourne :

        [dx^μ/dτ, du^μ/dτ]

    La normalisation n'est pas réévaluée ici à chaque appel :
    un intégrateur numérique peut produire de petits écarts
    intermédiaires qu'il faut contrôler séparément.
    """

    gravity = christoffel_acceleration(
        christoffel_function,
        state.position,
        state.four_velocity,
    )

    return np.concatenate(
        (
            state.four_velocity,
            gravity,
        )
    )


def forced_rhs_with_metric(
    metric_function: MetricFunction,
    state: ProbeState,
    christoffel_function: ChristoffelFunction,
    force_function: ForceFunction,
) -> FloatArray:
    """
    Membre droit de l'équation du mouvement avec force propre.

    force_function reçoit des copies de position et de quadrivitesse.
    Elle doit retourner une accélération propre f^μ orthogonale à u^μ.
    """

    applied = force_function(
        state.position.copy(),
        state.four_velocity.copy(),
    )

    applied = _finite_vector(
        applied,
        "force_function result",
    )

    evaluation = evaluate_dynamics(
        metric_function=metric_function,
        christoffel_function=christoffel_function,
        state=state,
        applied_acceleration=applied,
    )

    return np.concatenate(
        (
            state.four_velocity,
            evaluation.total_coordinate_acceleration,
        )
    )


# ---------------------------------------------------------------------
# Tests internes
# ---------------------------------------------------------------------

def minkowski_metric(
    coordinates: FloatArray,
) -> FloatArray:
    """Métrique de Minkowski en coordonnées cartésiennes."""
    del coordinates

    return np.diag(
        [-1.0, 1.0, 1.0, 1.0]
    )


def zero_christoffel(
    coordinates: FloatArray,
) -> FloatArray:
    """Connexion nulle en coordonnées cartésiennes minkowskiennes."""
    del coordinates

    return np.zeros(
        (4, 4, 4),
        dtype=float,
    )


def run_self_tests() -> None:
    """Tests algébriques déterministes du module."""

    speed = 0.6
    lorentz_factor = 1.0 / np.sqrt(1.0 - speed**2)

    state = ProbeState(
        position=np.zeros(4),
        four_velocity=np.array(
            [
                lorentz_factor,
                lorentz_factor * speed,
                0.0,
                0.0,
            ]
        ),
        proper_time=0.0,
        mass=1.0,
    )

    # 1. Normalisation temporelle.
    norm = validate_timelike_state(
        minkowski_metric,
        state,
    )

    assert np.isclose(
        norm,
        -1.0,
        atol=1e-12,
    )

    # 2. Accélération géodésique nulle en coordonnées cartésiennes.
    acceleration = christoffel_acceleration(
        zero_christoffel,
        state.position,
        state.four_velocity,
    )

    assert np.allclose(
        acceleration,
        0.0,
        atol=1e-12,
    )

    # 3. Membre droit géodésique.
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
        0.0,
    )

    # 4. Accélération propre orthogonale à la quadrivitesse.
    applied = np.array(
        [
            speed * 0.01,
            0.01,
            0.0,
            0.0,
        ]
    )

    evaluation = evaluate_dynamics(
        metric_function=minkowski_metric,
        christoffel_function=zero_christoffel,
        state=state,
        applied_acceleration=applied,
    )

    orthogonality = (
        state.four_velocity
        @ minkowski_metric(state.position)
        @ evaluation.four_acceleration
    )

    assert np.isclose(
        orthogonality,
        0.0,
        atol=1e-12,
    )

    assert np.allclose(
        evaluation.total_coordinate_acceleration,
        applied,
    )

    # 5. Mouvement forcé.
    forced_rhs = forced_rhs_with_metric(
        minkowski_metric,
        state,
        zero_christoffel,
        lambda x, u: applied.copy(),
    )

    assert forced_rhs.shape == (8,)
    assert np.allclose(
        forced_rhs[4:],
        applied,
    )

    # 6. Rejet d'une quadrivitesse non normalisée.
    invalid_state = ProbeState(
        position=np.zeros(4),
        four_velocity=np.array(
            [2.0, 0.0, 0.0, 0.0]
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

    # 7. Rejet d'une accélération non orthogonale.
    try:
        evaluate_dynamics(
            metric_function=minkowski_metric,
            christoffel_function=zero_christoffel,
            state=state,
            applied_acceleration=np.array(
                [0.01, 0.0, 0.0, 0.0]
            ),
        )
    except ProbeDynamicsError:
        pass
    else:
        raise AssertionError(
            "Une accélération non orthogonale aurait dû être rejetée."
        )

    # 8. Protection contre la modification des tableaux de l'état.
    try:
        state.position[0] = 1.0
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Le tableau position aurait dû être non modifiable."
        )

    print("probe_dynamics.py : self-tests OK")


if __name__ == "__main__":
    run_self_tests()
