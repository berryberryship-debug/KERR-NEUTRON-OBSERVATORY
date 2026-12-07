
"""
trajectories.py

Moteur d'intégration des trajectoires KNO.

Modes de sonde :
    - stationary : trajectoire stationnaire maintenue par une
      accélération propre (sonde A) ;
    - infall : géodésique temporelle de chute libre (sonde B) ;
    - circular : géodésique temporelle circulaire équatoriale
      (sonde C).

Géométrie :
    - signature (-,+,+,+) ;
    - coordonnées de Boyer-Lindquist : (t,r,theta,phi) ;
    - quadrivecteurs contravariants ;
    - métrique covariante fournie par callback.

Intégration :
    - RK4 à pas fixe ;
    - dérivées métriques par différences finies ;
    - paramètre propre tau pour les trajectoires temporelles
      normalisées ;
    - arrêt avant l'horizon extérieur en coordonnées BL ;
    - historique indépendant et tableaux read-only.

Diagnostics Kerr :
    - énergie spécifique E = -u_t ;
    - moment cinétique axial Lz = u_phi ;
    - constante de Carter Q ;
    - erreur de normalisation g(u,u)+1.

IMPORTANT :
    Pour une trajectoire forcée, E, Lz et Q ne sont généralement
    pas conservés. Ils sont alors des diagnostics instantanés.

    Les tests analytiques intégrés utilisent Minkowski. Ils ne
    constituent pas une validation numérique complète de Kerr.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np


Array = np.ndarray
MetricFunction = Callable[[Array], Array]
CausalType = Literal["timelike", "null"]
ProbeMode = Literal["stationary", "infall", "circular"]


# ---------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------

def _readonly_array(value: Array) -> Array:
    """Retourne une copie indépendante, non modifiable."""
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _validate_vector4(value: Array, name: str) -> Array:
    result = np.asarray(value, dtype=float)

    if result.shape != (4,):
        raise ValueError(f"{name} doit contenir quatre composantes.")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contient une valeur non finie.")

    return result.copy()


def _validate_kerr_parameters(
    mass: float,
    spin: float,
) -> tuple[float, float]:
    mass = float(mass)
    spin = float(spin)

    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("mass doit être positif et fini.")

    if not np.isfinite(spin) or abs(spin) > mass:
        raise ValueError("spin doit satisfaire |spin| <= mass.")

    return mass, spin


def outer_horizon_radius(mass: float, spin: float) -> float:
    """Rayon r+ de l'horizon extérieur de Kerr."""
    mass, spin = _validate_kerr_parameters(mass, spin)

    return float(
        mass + np.sqrt(mass**2 - spin**2)
    )


def isco_radius(
    mass: float,
    spin: float,
    orientation: int = 1,
) -> float:
    """
    Rayon ISCO équatorial de Kerr.

    orientation :
        +1 : mouvement dans le sens positif de phi ;
        -1 : mouvement dans le sens négatif de phi.

    Le calcul est exprimé dans les unités géométrisées G=c=1.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    if orientation not in (-1, 1):
        raise ValueError("orientation doit valoir -1 ou +1.")

    a_effective = orientation * spin / mass

    z1 = (
        1.0
        + (1.0 - a_effective**2) ** (1.0 / 3.0)
        * (
            (1.0 + a_effective) ** (1.0 / 3.0)
            + (1.0 - a_effective) ** (1.0 / 3.0)
        )
    )

    z2 = np.sqrt(
        3.0 * a_effective**2 + z1**2
    )

    radius = mass * (
        3.0
        + z2
        - np.sqrt(
            (3.0 - z1)
            * (3.0 + z1 + 2.0 * z2)
        )
    )

    return float(radius)


# ---------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryParameters:
    """
    Paramètres de l'intégration.

    step_size :
        Pas du paramètre affine ou du temps propre.

    steps :
        Nombre maximal de pas.

    derivative_step :
        Pas des différences finies métriques.

    causal_type :
        "timelike" ou "null".

    stop_radius :
        Rayon minimal d'arrêt facultatif.

    norm_tolerance :
        Tolérance de validation de la norme initiale.
    """

    step_size: float
    steps: int
    derivative_step: float = 1e-5
    causal_type: CausalType = "timelike"
    stop_radius: float | None = None
    norm_tolerance: float = 1e-7

    def __post_init__(self) -> None:
        if not np.isfinite(self.step_size) or self.step_size <= 0.0:
            raise ValueError("step_size doit être strictement positif.")

        if (
            not isinstance(self.steps, int)
            or isinstance(self.steps, bool)
            or self.steps < 1
        ):
            raise ValueError("steps doit être un entier positif.")

        if (
            not np.isfinite(self.derivative_step)
            or self.derivative_step <= 0.0
        ):
            raise ValueError(
                "derivative_step doit être strictement positif."
            )

        if self.causal_type not in ("timelike", "null"):
            raise ValueError(
                "causal_type doit être 'timelike' ou 'null'."
            )

        if self.stop_radius is not None:
            if (
                not np.isfinite(self.stop_radius)
                or self.stop_radius <= 0.0
            ):
                raise ValueError(
                    "stop_radius doit être strictement positif."
                )

        if (
            not np.isfinite(self.norm_tolerance)
            or self.norm_tolerance <= 0.0
        ):
            raise ValueError(
                "norm_tolerance doit être strictement positif."
            )


# ---------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryResult:
    """Résultat générique d'une intégration."""

    affine_parameter: Array
    positions: Array
    velocities: Array
    norm_history: Array
    status: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "affine_parameter",
            _readonly_array(self.affine_parameter),
        )
        object.__setattr__(
            self,
            "positions",
            _readonly_array(self.positions),
        )
        object.__setattr__(
            self,
            "velocities",
            _readonly_array(self.velocities),
        )
        object.__setattr__(
            self,
            "norm_history",
            _readonly_array(self.norm_history),
        )

    @property
    def sample_count(self) -> int:
        return int(len(self.affine_parameter))

    @property
    def final_position(self) -> Array:
        return self.positions[-1].copy()

    @property
    def final_velocity(self) -> Array:
        return self.velocities[-1].copy()

    @property
    def maximum_norm_drift(self) -> float:
        if len(self.norm_history) == 0:
            return float("nan")

        return float(
            np.max(
                np.abs(
                    self.norm_history - self.norm_history[0]
                )
            )
        )


@dataclass(frozen=True)
class ProbeTrajectory:
    """
    Historique enrichi d'une sonde KNO.

    Toutes les séries sont indexées par échantillon.

    proper_time :
        Temps propre accumulé. Pour une trajectoire temporelle
        normalisée, il correspond au paramètre d'intégration.

    energy :
        E = -u_t.

    angular_momentum :
        Lz = u_phi.

    carter_constant :
        Constante séparée Q de Kerr.

    normalization_error :
        g(u,u)+1.

    proper_acceleration :
        Norme de l'accélération propre. Elle est nulle pour les
        géodésiques idéales et non nulle pour A.

    Pour A, E, Lz et Q sont des diagnostics instantanés.
    """

    mode: ProbeMode
    label: str
    proper_time: Array
    positions: Array
    velocities: Array
    energy: Array
    angular_momentum: Array
    carter_constant: Array
    normalization_error: Array
    proper_acceleration: Array
    status: str

    def __post_init__(self) -> None:
        array_fields = (
            "proper_time",
            "positions",
            "velocities",
            "energy",
            "angular_momentum",
            "carter_constant",
            "normalization_error",
            "proper_acceleration",
        )

        for field_name in array_fields:
            object.__setattr__(
                self,
                field_name,
                _readonly_array(
                    getattr(self, field_name)
                ),
            )

        count = len(self.proper_time)

        if self.positions.shape != (count, 4):
            raise ValueError("positions doit avoir la forme (N,4).")

        if self.velocities.shape != (count, 4):
            raise ValueError("velocities doit avoir la forme (N,4).")

        for field_name in (
            "energy",
            "angular_momentum",
            "carter_constant",
            "normalization_error",
            "proper_acceleration",
        ):
            if getattr(self, field_name).shape != (count,):
                raise ValueError(
                    f"{field_name} doit avoir la forme (N,)."
                )

    @property
    def sample_count(self) -> int:
        return int(len(self.proper_time))

    @property
    def final_position(self) -> Array:
        return self.positions[-1].copy()

    @property
    def final_velocity(self) -> Array:
        return self.velocities[-1].copy()

    @property
    def maximum_normalization_error(self) -> float:
        return float(
            np.max(np.abs(self.normalization_error))
        )

    @property
    def maximum_energy_drift(self) -> float:
        return float(
            np.max(np.abs(self.energy - self.energy[0]))
        )

    @property
    def maximum_angular_momentum_drift(self) -> float:
        return float(
            np.max(
                np.abs(
                    self.angular_momentum
                    - self.angular_momentum[0]
                )
            )
        )

    @property
    def maximum_carter_drift(self) -> float:
        return float(
            np.max(
                np.abs(
                    self.carter_constant
                    - self.carter_constant[0]
                )
            )
        )


# ---------------------------------------------------------------------
# Métrique et connexion
# ---------------------------------------------------------------------

def evaluate_metric(
    metric_function: MetricFunction,
    coordinates: Array,
) -> Array:
    """Évalue et valide une métrique covariante 4x4."""

    coordinates = _validate_vector4(
        coordinates,
        "coordinates",
    )

    metric = np.asarray(
        metric_function(coordinates),
        dtype=float,
    )

    if metric.shape != (4, 4):
        raise ValueError(
            "La métrique doit avoir la forme (4,4)."
        )

    if not np.all(np.isfinite(metric)):
        raise ValueError(
            "La métrique contient une valeur non finie."
        )

    if not np.allclose(
        metric,
        metric.T,
        atol=1e-10,
        rtol=1e-10,
    ):
        raise ValueError("La métrique doit être symétrique.")

    return metric


def metric_derivatives(
    metric_function: MetricFunction,
    coordinates: Array,
    step: float = 1e-5,
) -> Array:
    """
    derivatives[mu, alpha, beta]
        = d g_alpha_beta / d x^mu
    """

    coordinates = _validate_vector4(
        coordinates,
        "coordinates",
    )

    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step doit être strictement positif.")

    derivatives = np.zeros((4, 4, 4), dtype=float)

    for mu in range(4):
        offset = np.zeros(4, dtype=float)
        offset[mu] = step

        plus = evaluate_metric(
            metric_function,
            coordinates + offset,
        )

        minus = evaluate_metric(
            metric_function,
            coordinates - offset,
        )

        derivatives[mu] = (plus - minus) / (2.0 * step)

    return derivatives


def christoffel_symbols(
    metric_function: MetricFunction,
    coordinates: Array,
    derivative_step: float = 1e-5,
) -> Array:
    """Calcule les symboles de Christoffel de seconde espèce."""

    metric = evaluate_metric(
        metric_function,
        coordinates,
    )

    try:
        inverse_metric = np.linalg.inv(metric)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "La métrique est singulière au point demandé."
        ) from exc

    derivatives = metric_derivatives(
        metric_function,
        coordinates,
        step=derivative_step,
    )

    gamma = np.zeros((4, 4, 4), dtype=float)

    for rho in range(4):
        for mu in range(4):
            for nu in range(4):
                gamma[rho, mu, nu] = 0.5 * np.sum(
                    inverse_metric[rho, :]
                    * (
                        derivatives[mu, :, nu]
                        + derivatives[nu, :, mu]
                        - derivatives[:, mu, nu]
                    )
                )

    if not np.all(np.isfinite(gamma)):
        raise FloatingPointError(
            "Les symboles de Christoffel sont non finis."
        )

    return gamma


def metric_norm(
    metric_function: MetricFunction,
    coordinates: Array,
    velocity: Array,
) -> float:
    """Calcule g_mu_nu u^mu u^nu."""

    metric = evaluate_metric(
        metric_function,
        coordinates,
    )

    velocity = _validate_vector4(
        velocity,
        "velocity",
    )

    return float(velocity @ metric @ velocity)


# ---------------------------------------------------------------------
# Conditions initiales et équations
# ---------------------------------------------------------------------

def validate_initial_state(
    metric_function: MetricFunction,
    position: Array,
    velocity: Array,
    causal_type: CausalType,
    tolerance: float = 1e-7,
) -> None:
    """Valide la norme causale et le caractère futur de l'état."""

    position = _validate_vector4(position, "position")
    velocity = _validate_vector4(velocity, "velocity")

    if causal_type not in ("timelike", "null"):
        raise ValueError("Type causal non reconnu.")

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance doit être positive et finie.")

    if velocity[0] <= 0.0:
        raise ValueError(
            "La composante temporelle doit être positive."
        )

    norm = metric_norm(
        metric_function,
        position,
        velocity,
    )

    target = -1.0 if causal_type == "timelike" else 0.0

    if not np.isclose(
        norm,
        target,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            f"Norme initiale incorrecte : {norm:.12g}; "
            f"attendu : {target:.1f}."
        )


def geodesic_rhs(
    state: Array,
    metric_function: MetricFunction,
    derivative_step: float = 1e-5,
) -> Array:
    """Membre droit du système géodésique du premier ordre."""

    state = np.asarray(state, dtype=float)

    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError("state doit contenir huit valeurs finies.")

    position = state[:4]
    velocity = state[4:]

    gamma = christoffel_symbols(
        metric_function,
        position,
        derivative_step,
    )

    acceleration = -np.einsum(
        "rmn,m,n->r",
        gamma,
        velocity,
        velocity,
    )

    return np.concatenate((velocity, acceleration))


def accelerated_rhs(
    state: Array,
    metric_function: MetricFunction,
    acceleration_function: Callable[[Array, Array], Array],
    derivative_step: float = 1e-5,
) -> Array:
    """
    Équation du mouvement avec accélération extérieure.

    acceleration_function(position, velocity) retourne
    a_ext^mu en composantes contravariantes.
    """

    state = np.asarray(state, dtype=float)

    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError("state doit contenir huit valeurs finies.")

    position = state[:4]
    velocity = state[4:]

    gamma = christoffel_symbols(
        metric_function,
        position,
        derivative_step,
    )

    gravitational_acceleration = -np.einsum(
        "rmn,m,n->r",
        gamma,
        velocity,
        velocity,
    )

    external_acceleration = _validate_vector4(
        acceleration_function(position, velocity),
        "external_acceleration",
    )

    return np.concatenate(
        (
            velocity,
            gravitational_acceleration + external_acceleration,
        )
    )


def rk4_step(
    state: Array,
    step_size: float,
    metric_function: MetricFunction,
    derivative_step: float = 1e-5,
) -> Array:
    """Un pas RK4 géodésique."""

    return _rk4_step_with_rhs(
        state,
        step_size,
        lambda value: geodesic_rhs(
            value,
            metric_function,
            derivative_step,
        ),
    )


def _rk4_step_with_rhs(
    state: Array,
    step_size: float,
    rhs: Callable[[Array], Array],
) -> Array:
    state = np.asarray(state, dtype=float)

    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError("state doit contenir huit valeurs finies.")

    if not np.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("step_size doit être strictement positif.")

    k1 = rhs(state)
    k2 = rhs(state + 0.5 * step_size * k1)
    k3 = rhs(state + 0.5 * step_size * k2)
    k4 = rhs(state + step_size * k3)

    result = state + (step_size / 6.0) * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Le pas RK4 est non fini.")

    return result


# ---------------------------------------------------------------------
# Intégration géodésique générique
# ---------------------------------------------------------------------

def integrate_geodesic(
    initial_position: Array,
    initial_velocity: Array,
    metric_function: MetricFunction,
    parameters: TrajectoryParameters,
) -> TrajectoryResult:
    """
    Intègre une géodésique à pas fixe.

    Si stop_radius est défini, un échantillon terminal est ajouté
    à l'intersection linéaire estimée avec ce rayon.

    Cette localisation d'événement est une interpolation de premier
    ordre, et non un solveur d'événement adaptatif.
    """

    position = _validate_vector4(
        initial_position,
        "initial_position",
    )

    velocity = _validate_vector4(
        initial_velocity,
        "initial_velocity",
    )

    validate_initial_state(
        metric_function,
        position,
        velocity,
        parameters.causal_type,
        parameters.norm_tolerance,
    )

    if parameters.stop_radius is not None:
        if position[1] <= parameters.stop_radius:
            raise ValueError(
                "La position initiale est au rayon d'arrêt ou en deçà."
            )

    state = np.concatenate((position, velocity))

    affine_values = [0.0]
    positions = [position.copy()]
    velocities = [velocity.copy()]
    norms = [
        metric_norm(metric_function, position, velocity)
    ]

    status = "completed"

    for _ in range(parameters.steps):
        next_state = rk4_step(
            state,
            parameters.step_size,
            metric_function,
            parameters.derivative_step,
        )

        next_position = next_state[:4]
        next_velocity = next_state[4:]

        if (
            parameters.stop_radius is not None
            and next_position[1] <= parameters.stop_radius
        ):
            denominator = state[1] - next_position[1]

            if denominator <= 0.0:
                status = "stop_radius_reached"
                break

            fraction = (
                state[1] - parameters.stop_radius
            ) / denominator

            fraction = float(np.clip(fraction, 0.0, 1.0))

            event_state = state + fraction * (
                next_state - state
            )

            event_state[1] = parameters.stop_radius

            event_position = event_state[:4]
            event_velocity = event_state[4:]

            event_norm = metric_norm(
                metric_function,
                event_position,
                event_velocity,
            )

            affine_values.append(
                affine_values[-1]
                + fraction * parameters.step_size
            )
            positions.append(event_position.copy())
            velocities.append(event_velocity.copy())
            norms.append(event_norm)

            status = "stop_radius_reached"
            break

        next_norm = metric_norm(
            metric_function,
            next_position,
            next_velocity,
        )

        affine_values.append(
            affine_values[-1] + parameters.step_size
        )
        positions.append(next_position.copy())
        velocities.append(next_velocity.copy())
        norms.append(next_norm)

        state = next_state

    return TrajectoryResult(
        affine_parameter=np.asarray(affine_values),
        positions=np.asarray(positions),
        velocities=np.asarray(velocities),
        norm_history=np.asarray(norms),
        status=status,
    )


# ---------------------------------------------------------------------
# Diagnostics de Kerr
# ---------------------------------------------------------------------

def kerr_constants(
    metric_function: MetricFunction,
    position: Array,
    velocity: Array,
    mass: float,
    spin: float,
) -> tuple[float, float, float]:
    """
    Calcule E, Lz et Q pour une trajectoire dans Kerr BL.

    E  = -u_t
    Lz =  u_phi

    Q = p_theta^2
        + cos(theta)^2 [
            a^2 (1-E^2) + Lz^2 / sin(theta)^2
          ]

    Cette définition est celle de la constante de Carter Q
    pour une particule massive de masse unité.

    Les coordonnées doivent être (t,r,theta,phi).

    Pour une trajectoire forcée, ces valeurs sont instantanées
    et ne sont pas nécessairement conservées.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    position = _validate_vector4(position, "position")
    velocity = _validate_vector4(velocity, "velocity")

    theta = float(position[2])
    sin_theta = np.sin(theta)

    if abs(sin_theta) < 1e-10:
        raise ValueError(
            "Le calcul de Q dans cette forme est singulier sur l'axe."
        )

    metric = evaluate_metric(metric_function, position)
    covariant_velocity = metric @ velocity

    energy = float(-covariant_velocity[0])
    angular_momentum = float(covariant_velocity[3])
    p_theta = float(covariant_velocity[2])

    norm = float(velocity @ metric @ velocity)

    # Pour une géodésique massive normalisée, norm = -1.
    # La formule générale utilise mu^2 = -g(u,u).
    mu_squared = -norm

    carter = (
        p_theta**2
        + np.cos(theta)**2
        * (
            spin**2 * (mu_squared - energy**2)
            + angular_momentum**2 / sin_theta**2
        )
    )

    return energy, angular_momentum, float(carter)


def _build_probe_history(
    mode: ProbeMode,
    label: str,
    positions: Array,
    velocities: Array,
    proper_time: Array,
    metric_function: MetricFunction,
    mass: float,
    spin: float,
    status: str,
    proper_acceleration: Array | None = None,
) -> ProbeTrajectory:
    count = len(proper_time)

    energy = np.empty(count, dtype=float)
    angular_momentum = np.empty(count, dtype=float)
    carter = np.empty(count, dtype=float)
    normalization_error = np.empty(count, dtype=float)

    if proper_acceleration is None:
        proper_acceleration = np.zeros(count, dtype=float)

    for index in range(count):
        energy[index], angular_momentum[index], carter[index] = (
            kerr_constants(
                metric_function,
                positions[index],
                velocities[index],
                mass,
                spin,
            )
        )

        norm = metric_norm(
            metric_function,
            positions[index],
            velocities[index],
        )

        normalization_error[index] = norm + 1.0

    return ProbeTrajectory(
        mode=mode,
        label=label,
        proper_time=proper_time,
        positions=positions,
        velocities=velocities,
        energy=energy,
        angular_momentum=angular_momentum,
        carter_constant=carter,
        normalization_error=normalization_error,
        proper_acceleration=proper_acceleration,
        status=status,
    )


# ---------------------------------------------------------------------
# Sonde A : trajectoire stationnaire accélérée
# ---------------------------------------------------------------------

def integrate_stationary_probe(
    initial_position: Array,
    metric_function: MetricFunction,
    mass: float,
    spin: float,
    parameters: TrajectoryParameters,
    label: str = "A",
) -> ProbeTrajectory:
    """
    Construit une trajectoire stationnaire en coordonnées BL.

    La sonde reste à r, theta et phi constants.

    Sa quadrivitesse est :
        u = (1/sqrt(-g_tt), 0, 0, 0)

    Son accélération extérieure compense :
        Gamma^mu_tt (u^t)^2.

    Condition nécessaire :
        g_tt < 0.

    Une trajectoire stationnaire BL n'est pas admissible dans
    l'ergorégion.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    if parameters.causal_type != "timelike":
        raise ValueError(
            "La sonde stationnaire doit être temporelle."
        )

    position0 = _validate_vector4(
        initial_position,
        "initial_position",
    )

    metric = evaluate_metric(metric_function, position0)
    g_tt = float(metric[0, 0])

    if g_tt >= 0.0:
        raise ValueError(
            "A ne peut pas être stationnaire ici : "
            "g_tt doit être négatif, hors ergorégion."
        )

    ut = 1.0 / np.sqrt(-g_tt)
    velocity = np.array([ut, 0.0, 0.0, 0.0])

    validate_initial_state(
        metric_function,
        position0,
        velocity,
        "timelike",
        parameters.norm_tolerance,
    )

    gamma = christoffel_symbols(
        metric_function,
        position0,
        parameters.derivative_step,
    )

    external_acceleration = (
        gamma[:, 0, 0] * ut**2
    )

    orthogonality = float(
        velocity @ metric @ external_acceleration
    )

    if abs(orthogonality) > 1e-7:
        raise FloatingPointError(
            "L'accélération stationnaire n'est pas orthogonale "
            "à la quadrivitesse."
        )

    acceleration_squared = float(
        external_acceleration
        @ metric
        @ external_acceleration
    )

    if acceleration_squared < -1e-10:
        raise FloatingPointError(
            "La norme de l'accélération propre est négative."
        )

    acceleration_magnitude = np.sqrt(
        max(0.0, acceleration_squared)
    )

    proper_time = (
        np.arange(parameters.steps + 1, dtype=float)
        * parameters.step_size
    )

    positions = np.repeat(
        position0[None, :],
        len(proper_time),
        axis=0,
    )

    positions[:, 0] = (
        position0[0] + ut * proper_time
    )

    velocities = np.repeat(
        velocity[None, :],
        len(proper_time),
        axis=0,
    )

    accelerations = np.full(
        len(proper_time),
        acceleration_magnitude,
        dtype=float,
    )

    return _build_probe_history(
        mode="stationary",
        label=label,
        positions=positions,
        velocities=velocities,
        proper_time=proper_time,
        metric_function=metric_function,
        mass=mass,
        spin=spin,
        status="completed",
        proper_acceleration=accelerations,
    )


# ---------------------------------------------------------------------
# Sonde B : chute libre
# ---------------------------------------------------------------------

def integrate_infall_probe(
    initial_position: Array,
    initial_velocity: Array,
    metric_function: MetricFunction,
    mass: float,
    spin: float,
    parameters: TrajectoryParameters,
    label: str = "B",
    horizon_margin: float | None = None,
) -> ProbeTrajectory:
    """
    Intègre la chute libre géodésique de B.

    Si stop_radius n'est pas fourni, le rayon d'arrêt est défini
    automatiquement à r+ + horizon_margin.

    Cette intégration s'arrête avant l'horizon BL. Elle ne décrit
    pas le franchissement de l'horizon.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    if parameters.causal_type != "timelike":
        raise ValueError("B doit suivre une géodésique temporelle.")

    r_plus = outer_horizon_radius(mass, spin)

    if horizon_margin is None:
        horizon_margin = max(1e-5 * mass, 1e-8)

    if (
        not np.isfinite(horizon_margin)
        or horizon_margin <= 0.0
    ):
        raise ValueError("horizon_margin doit être positif.")

    stop_radius = (
        parameters.stop_radius
        if parameters.stop_radius is not None
        else r_plus + horizon_margin
    )

    if stop_radius <= r_plus:
        raise ValueError(
            "Le rayon d'arrêt doit rester au-dessus de r+."
        )

    effective_parameters = TrajectoryParameters(
        step_size=parameters.step_size,
        steps=parameters.steps,
        derivative_step=parameters.derivative_step,
        causal_type="timelike",
        stop_radius=stop_radius,
        norm_tolerance=parameters.norm_tolerance,
    )

    result = integrate_geodesic(
        initial_position,
        initial_velocity,
        metric_function,
        effective_parameters,
    )

    return _build_probe_history(
        mode="infall",
        label=label,
        positions=result.positions,
        velocities=result.velocities,
        proper_time=result.affine_parameter,
        metric_function=metric_function,
        mass=mass,
        spin=spin,
        status=result.status,
    )


# ---------------------------------------------------------------------
# Sonde C : orbite circulaire équatoriale
# ---------------------------------------------------------------------

def circular_orbit_initial_state(
    radius: float,
    mass: float,
    spin: float,
    metric_function: MetricFunction,
    orientation: int = 1,
    initial_time: float = 0.0,
    initial_phi: float = 0.0,
) -> tuple[Array, Array, float]:
    """
    Construit la position et la quadrivitesse d'une orbite
    circulaire équatoriale de Kerr.

    Retour :
        position, quadrivitesse, Omega.

    orientation :
        +1 ou -1 selon le sens orbital.

    Le rayon doit être supérieur à l'ISCO correspondant.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    if orientation not in (-1, 1):
        raise ValueError("orientation doit valoir -1 ou +1.")

    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius doit être positif et fini.")

    if not np.isfinite(initial_time) or not np.isfinite(initial_phi):
        raise ValueError("Les coordonnées initiales doivent être finies.")

    r_plus = outer_horizon_radius(mass, spin)
    r_isco = isco_radius(mass, spin, orientation)

    if radius <= r_isco:
        raise ValueError(
            f"Orbite non stable : radius={radius:.12g}, "
            f"ISCO={r_isco:.12g}."
        )

    if radius <= r_plus:
        raise ValueError("Le rayon doit être extérieur à l'horizon.")

    omega = (
        orientation * np.sqrt(mass)
        / (
            radius**1.5
            + orientation * spin * np.sqrt(mass)
        )
    )

    position = np.array(
        [
            initial_time,
            radius,
            np.pi / 2.0,
            initial_phi,
        ],
        dtype=float,
    )

    metric = evaluate_metric(metric_function, position)

    normalization_denominator = (
        -metric[0, 0]
        - 2.0 * omega * metric[0, 3]
        - omega**2 * metric[3, 3]
    )

    if (
        not np.isfinite(normalization_denominator)
        or normalization_denominator <= 0.0
    ):
        raise ValueError(
            "La quadrivitesse circulaire ne peut pas être normalisée "
            "au rayon demandé."
        )

    ut = 1.0 / np.sqrt(normalization_denominator)
    uphi = omega * ut

    velocity = np.array(
        [ut, 0.0, 0.0, uphi],
        dtype=float,
    )

    return position, velocity, float(omega)


def integrate_circular_probe(
    radius: float,
    metric_function: MetricFunction,
    mass: float,
    spin: float,
    parameters: TrajectoryParameters,
    orientation: int = 1,
    label: str = "C",
    initial_time: float = 0.0,
    initial_phi: float = 0.0,
) -> ProbeTrajectory:
    """
    Intègre une orbite circulaire équatoriale géodésique.

    L'orbite est initialisée analytiquement. Elle est ensuite
    intégrée numériquement par RK4.

    La stabilité théorique est imposée par radius > ISCO.
    La dérive numérique radiale doit néanmoins être mesurée.
    """

    mass, spin = _validate_kerr_parameters(mass, spin)

    if parameters.causal_type != "timelike":
        raise ValueError("C doit suivre une géodésique temporelle.")

    position, velocity, _ = circular_orbit_initial_state(
        radius=radius,
        mass=mass,
        spin=spin,
        metric_function=metric_function,
        orientation=orientation,
        initial_time=initial_time,
        initial_phi=initial_phi,
    )

    result = integrate_geodesic(
        initial_position=position,
        initial_velocity=velocity,
        metric_function=metric_function,
        parameters=parameters,
    )

    return _build_probe_history(
        mode="circular",
        label=label,
        positions=result.positions,
        velocities=result.velocities,
        proper_time=result.affine_parameter,
        metric_function=metric_function,
        mass=mass,
        spin=spin,
        status=result.status,
    )


# ---------------------------------------------------------------------
# Métrique de Minkowski et tests
# ---------------------------------------------------------------------

def minkowski_metric(coordinates: Array) -> Array:
    """Métrique de Minkowski cartésienne (-,+,+,+)."""

    _validate_vector4(coordinates, "coordinates")

    return np.diag([-1.0, 1.0, 1.0, 1.0])


def self_test() -> None:
    """
    Tests analytiques élémentaires dans Minkowski.

    Ces tests vérifient l'intégrateur générique, pas les formules
    orbitales de Kerr ni les diagnostics de Carter.
    """

    parameters = TrajectoryParameters(
        step_size=0.01,
        steps=100,
        derivative_step=1e-5,
        causal_type="timelike",
    )

    speed = 0.2
    gamma_factor = 1.0 / np.sqrt(1.0 - speed**2)

    initial_position = np.zeros(4)

    initial_velocity = np.array(
        [
            gamma_factor,
            gamma_factor * speed,
            0.0,
            0.0,
        ]
    )

    trajectory = integrate_geodesic(
        initial_position,
        initial_velocity,
        minkowski_metric,
        parameters,
    )

    assert trajectory.sample_count == 101
    assert trajectory.status == "completed"

    expected = initial_position + initial_velocity

    assert np.allclose(
        trajectory.final_position,
        expected,
        atol=1e-9,
    )

    assert np.allclose(
        trajectory.velocities,
        initial_velocity[None, :],
        atol=1e-9,
    )

    assert trajectory.maximum_norm_drift < 1e-10

    null_parameters = TrajectoryParameters(
        step_size=0.01,
        steps=20,
        causal_type="null",
    )

    null_velocity = np.array([1.0, 1.0, 0.0, 0.0])

    null_trajectory = integrate_geodesic(
        np.zeros(4),
        null_velocity,
        minkowski_metric,
        null_parameters,
    )

    assert null_trajectory.sample_count == 21

    assert np.allclose(
        null_trajectory.final_position,
        np.array([0.2, 0.2, 0.0, 0.0]),
        atol=1e-9,
    )

    assert null_trajectory.maximum_norm_drift < 1e-10

    gamma_symbols = christoffel_symbols(
        minkowski_metric,
        np.zeros(4),
    )

    assert np.allclose(
        gamma_symbols,
        np.zeros((4, 4, 4)),
        atol=1e-10,
    )

    # Les historiques sont réellement read-only.
    assert not trajectory.positions.flags.writeable
    assert not trajectory.velocities.flags.writeable

    # Le résultat ne doit pas exposer une référence modifiable.
    copied_position = trajectory.final_position
    copied_position[0] = 999.0

    assert trajectory.final_position[0] != 999.0


if __name__ == "__main__":
    self_test()
    print("trajectories.py : self-test terminé.")
