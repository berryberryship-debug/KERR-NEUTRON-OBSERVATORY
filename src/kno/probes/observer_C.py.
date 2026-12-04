
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/observer_C.py

Définition de l'observateur C.

Responsabilités :
    - représenter la position de C en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse contravariante ;
    - évaluer la métrique ;
    - vérifier la normalisation temporelle ;
    - caractériser sa position relativement à l'horizon et
      à la limite stationnaire ;
    - construire et valider une base orthonormale locale ;
    - vérifier que e_(0) coïncide avec la quadrivitesse ;
    - fournir un état et un adaptateur compatibles avec trajectories.py.

Convention :
    - coordonnées : (t, r, theta, phi) ;
    - signature métrique : (-, +, +, +) ;
    - quadrivitesse contravariante ;
    - base locale stockée par lignes ;
    - unités géométriques : G = c = 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

# Interface historique : metric_function(r, theta, phi).
MetricFunction = Callable[[float, float, float], FloatArray]

# Interface de trajectories.py : metric_function(position_4d).
TrajectoryMetricFunction = Callable[[FloatArray], FloatArray]


class ObserverCError(ValueError):
    """Erreur de cohérence de l'observateur C."""


def _finite_scalar(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ObserverCError(
            f"{name} doit être un scalaire numérique."
        ) from exc

    if not np.isfinite(result):
        raise ObserverCError(f"{name} doit être fini.")

    return result


def _validate_tolerance(tolerance: float) -> float:
    tolerance = _finite_scalar(tolerance, "tolerance")

    if tolerance <= 0.0:
        raise ObserverCError(
            "tolerance doit être strictement positive."
        )

    return tolerance


@dataclass(frozen=True)
class ObserverCPosition:
    """Position de C en coordonnées de Boyer-Lindquist."""

    t: float
    r: float
    theta: float
    phi: float

    def __post_init__(self) -> None:
        t = _finite_scalar(self.t, "t")
        r = _finite_scalar(self.r, "r")
        theta = _finite_scalar(self.theta, "theta")
        phi = _finite_scalar(self.phi, "phi")

        if r <= 0.0:
            raise ObserverCError("r doit être strictement positif.")

        if not (0.0 <= theta <= np.pi):
            raise ObserverCError(
                "theta doit appartenir à [0, pi]."
            )

        object.__setattr__(self, "t", t)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "phi", phi)

    def as_array(self) -> FloatArray:
        """Retourne (t, r, theta, phi)."""
        return np.array(
            [self.t, self.r, self.theta, self.phi],
            dtype=float,
        )


@dataclass(frozen=True)
class ObserverCKinematics:
    """Quadrivitesse contravariante de C."""

    components: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        try:
            values = np.asarray(self.components, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ObserverCError(
                "La quadrivitesse de C doit être numérique."
            ) from exc

        if values.shape != (4,):
            raise ObserverCError(
                "La quadrivitesse de C doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ObserverCError(
                "La quadrivitesse de C contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "components",
            tuple(float(value) for value in values),
        )

    @property
    def vector(self) -> FloatArray:
        return np.asarray(self.components, dtype=float)

    @property
    def ut(self) -> float:
        return self.components[0]

    @property
    def ur(self) -> float:
        return self.components[1]

    @property
    def utheta(self) -> float:
        return self.components[2]

    @property
    def uphi(self) -> float:
        return self.components[3]


@dataclass(frozen=True)
class ObserverCLocalFrame:
    """
    Base locale orthonormale contravariante.

    Les vecteurs sont stockés par lignes :

        vectors[0] = e_(0)
        vectors[1] = e_(1)
        vectors[2] = e_(2)
        vectors[3] = e_(3)

    La matrice de Gram est donc :

        frame @ metric @ frame.T
    """

    vectors: Tuple[
        Tuple[float, float, float, float],
        Tuple[float, float, float, float],
        Tuple[float, float, float, float],
        Tuple[float, float, float, float],
    ]

    def __post_init__(self) -> None:
        try:
            frame = np.asarray(self.vectors, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ObserverCError(
                "La base locale doit être numérique."
            ) from exc

        if frame.shape != (4, 4):
            raise ObserverCError(
                "La base locale doit contenir quatre vecteurs "
                "de dimension 4."
            )

        if not np.all(np.isfinite(frame)):
            raise ObserverCError(
                "La base locale contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "vectors",
            tuple(
                tuple(float(value) for value in row)
                for row in frame
            ),
        )

    @property
    def matrix(self) -> FloatArray:
        return np.asarray(self.vectors, dtype=float)

    @property
    def time_axis(self) -> FloatArray:
        return self.matrix[0].copy()


@dataclass(frozen=True)
class ObserverC:
    """État géométrique et cinématique instantané de C."""

    position: ObserverCPosition
    kinematics: ObserverCKinematics
    mass_parameter: float
    spin_parameter: float
    local_frame: Optional[ObserverCLocalFrame] = None
    metric_function: Optional[MetricFunction] = None
    label: str = "C"

    def __post_init__(self) -> None:
        mass = _finite_scalar(
            self.mass_parameter,
            "mass_parameter",
        )
        spin = _finite_scalar(
            self.spin_parameter,
            "spin_parameter",
        )

        if mass <= 0.0:
            raise ObserverCError(
                "mass_parameter doit être strictement positif."
            )

        if abs(spin) > mass:
            raise ObserverCError(
                "Le paramètre de spin doit satisfaire |a| <= M."
            )

        if not isinstance(self.position, ObserverCPosition):
            raise ObserverCError(
                "position doit être une instance de ObserverCPosition."
            )

        if not isinstance(self.kinematics, ObserverCKinematics):
            raise ObserverCError(
                "kinematics doit être une instance de ObserverCKinematics."
            )

        if (
            self.local_frame is not None
            and not isinstance(self.local_frame, ObserverCLocalFrame)
        ):
            raise ObserverCError(
                "local_frame doit être une instance de "
                "ObserverCLocalFrame ou None."
            )

        if self.metric_function is not None and not callable(
            self.metric_function
        ):
            raise ObserverCError(
                "metric_function doit être appelable."
            )

        if not isinstance(self.label, str) or not self.label.strip():
            raise ObserverCError(
                "label doit être une chaîne non vide."
            )

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)
        object.__setattr__(self, "label", self.label.strip())

    @property
    def metric(self) -> FloatArray:
        """Évalue la métrique covariante au point de C."""

        if self.metric_function is not None:
            raw_metric = self.metric_function(
                self.position.r,
                self.position.theta,
                self.position.phi,
            )
        else:
            raw_metric = kerr_metric(
                mass=self.mass_parameter,
                spin=self.spin_parameter,
                r=self.position.r,
                theta=self.position.theta,
            )

        try:
            metric = np.asarray(raw_metric, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ObserverCError(
                "La métrique retournée doit être numérique."
            ) from exc

        if metric.shape != (4, 4):
            raise ObserverCError(
                "La métrique doit avoir la forme (4, 4)."
            )

        if not np.all(np.isfinite(metric)):
            raise ObserverCError(
                "La métrique contient une valeur non finie."
            )

        if not np.allclose(
            metric,
            metric.T,
            atol=1e-10,
            rtol=1e-10,
        ):
            raise ObserverCError(
                "La métrique doit être symétrique."
            )

        return metric.copy()

    @property
    def four_velocity_norm(self) -> float:
        """Calcule g_mu_nu u^mu u^nu."""
        velocity = self.kinematics.vector
        return float(velocity @ self.metric @ velocity)

    @property
    def normalization_error(self) -> float:
        """Écart absolu à la normalisation timelike unitaire."""
        return abs(self.four_velocity_norm + 1.0)

    @property
    def outer_horizon_radius(self) -> float:
        """Rayon de l'horizon extérieur de Kerr."""
        mass = self.mass_parameter
        spin = self.spin_parameter

        return float(
            mass + np.sqrt(mass**2 - spin**2)
        )

    @property
    def stationary_limit_radius(self) -> float:
        """Rayon de la limite stationnaire à la latitude de C."""
        mass = self.mass_parameter
        spin = self.spin_parameter
        theta = self.position.theta

        radicand = (
            mass**2
            - spin**2 * np.cos(theta)**2
        )

        return float(
            mass + np.sqrt(max(0.0, radicand))
        )

    @property
    def g_tt(self) -> float:
        return float(self.metric[0, 0])

    def validate_timelike(
        self,
        tolerance: float = 1e-8,
    ) -> float:
        """Vérifie g(u,u) = -1 et retourne la norme."""
        tolerance = _validate_tolerance(tolerance)
        norm = self.four_velocity_norm

        if not np.isclose(
            norm,
            -1.0,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ObserverCError(
                "Quadrivitesse de C non normalisée : "
                f"g(u,u) = {norm:.12g}, attendu -1."
            )

        return norm

    def is_outside_outer_horizon(self) -> bool:
        """Indique si C est strictement à l'extérieur de l'horizon."""
        return self.position.r > self.outer_horizon_radius

    def is_outside_stationary_limit(self) -> bool:
        """Indique si C est à l'extérieur de la limite stationnaire."""
        return self.position.r > self.stationary_limit_radius

    def is_inside_ergoregion(self) -> bool:
        """Indique si C se trouve entre l'horizon et la limite stationnaire."""
        return (
            self.is_outside_outer_horizon()
            and not self.is_outside_stationary_limit()
        )

    def validate_future_directed(self) -> float:
        """
        Vérifie u^t > 0 dans la région extérieure à l'horizon.

        Ce contrôle utilise le temps de Boyer-Lindquist.
        """
        if not self.is_outside_outer_horizon():
            raise ObserverCError(
                "Le contrôle u^t > 0 est ici limité à la région "
                "extérieure à l'horizon."
            )

        ut = self.kinematics.ut

        if ut <= 0.0:
            raise ObserverCError(
                "La quadrivitesse de C n'est pas orientée vers le futur."
            )

        return ut

    def validate_local_frame(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """
        Vérifie l'orthonormalité de la base locale.

        Les vecteurs sont contravariants et stockés par lignes.
        """
        tolerance = _validate_tolerance(tolerance)

        if self.local_frame is None:
            raise ObserverCError(
                "Aucune base locale n'a été fournie."
            )

        frame = self.local_frame.matrix
        gram = frame @ self.metric @ frame.T

        minkowski = np.diag(
            [-1.0, 1.0, 1.0, 1.0]
        )

        if not np.allclose(
            gram,
            minkowski,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ObserverCError(
                "La base locale n'est pas orthonormale "
                "pour la métrique au point de C."
            )

        return True

    def validate_frame_time_axis(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """
        Vérifie que e_(0) coïncide avec la quadrivitesse de C.
        """
        tolerance = _validate_tolerance(tolerance)

        if self.local_frame is None:
            raise ObserverCError(
                "Aucune base locale n'a été fournie."
            )

        e0 = self.local_frame.time_axis
        velocity = self.kinematics.vector

        if not np.allclose(
            e0,
            velocity,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ObserverCError(
                "Le vecteur temporel e_(0) doit correspondre "
                "à la quadrivitesse de C."
            )

        return True

    def validate_observer(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """
        Exécute les contrôles fondamentaux de l'observateur.

        La base locale est vérifiée si elle est présente.
        """
        tolerance = _validate_tolerance(tolerance)

        self.validate_timelike(tolerance)
        self.validate_future_directed()

        if self.local_frame is not None:
            self.validate_local_frame(tolerance)
            self.validate_frame_time_axis(tolerance)

        return True

    def trajectory_initial_state(
        self,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Retourne l'état initial attendu par trajectories.py.

        position : (t, r, theta, phi)
        velocity : (u^t, u^r, u^theta, u^phi)
        """
        return (
            self.position.as_array(),
            self.kinematics.vector,
        )

    def trajectory_metric_function(
        self,
    ) -> TrajectoryMetricFunction:
        """
        Adapte la métrique historique à l'interface de trajectories.py.

        Le moteur reçoit un vecteur de position à quatre composantes.
        Le callback historique reçoit (r, theta, phi).
        """

        def evaluate(position: FloatArray) -> FloatArray:
            try:
                coordinates = np.asarray(position, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ObserverCError(
                    "La position transmise au moteur doit être numérique."
                ) from exc

            if coordinates.shape != (4,):
                raise ObserverCError(
                    "La position du moteur doit comporter quatre composantes."
                )

            if not np.all(np.isfinite(coordinates)):
                raise ObserverCError(
                    "La position du moteur contient une valeur non finie."
                )

            if self.metric_function is not None:
                raw_metric = self.metric_function(
                    float(coordinates[1]),
                    float(coordinates[2]),
                    float(coordinates[3]),
                )
            else:
                raw_metric = kerr_metric(
                    mass=self.mass_parameter,
                    spin=self.spin_parameter,
                    r=float(coordinates[1]),
                    theta=float(coordinates[2]),
                )

            try:
                metric = np.asarray(raw_metric, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ObserverCError(
                    "La métrique adaptée doit être numérique."
                ) from exc

            if metric.shape != (4, 4):
                raise ObserverCError(
                    "La métrique adaptée doit avoir la forme (4, 4)."
                )

            if not np.all(np.isfinite(metric)):
                raise ObserverCError(
                    "La métrique adaptée contient une valeur non finie."
                )

            if not np.allclose(
                metric,
                metric.T,
                atol=1e-10,
                rtol=1e-10,
            ):
                raise ObserverCError(
                    "La métrique adaptée doit être symétrique."
                )

            return metric.copy()

        return evaluate


def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> FloatArray:
    """
    Métrique de Kerr covariante en coordonnées de Boyer-Lindquist.

    Signature : (-, +, +, +).
    Ordre des coordonnées : (t, r, theta, phi).
    """
    mass = _finite_scalar(mass, "mass")
    spin = _finite_scalar(spin, "spin")
    r = _finite_scalar(r, "r")
    theta = _finite_scalar(theta, "theta")

    if mass <= 0.0:
        raise ObserverCError(
            "mass doit être strictement positif."
        )

    if abs(spin) > mass:
        raise ObserverCError(
            "La métrique exige |a| <= M."
        )

    if r <= 0.0:
        raise ObserverCError(
            "r doit être strictement positif."
        )

    if not (0.0 <= theta <= np.pi):
        raise ObserverCError(
            "theta doit appartenir à [0, pi]."
        )

    sin_th = np.sin(theta)
    cos_th = np.cos(theta)

    sigma = r**2 + spin**2 * cos_th**2
    delta = r**2 - 2.0 * mass * r + spin**2

    scale = max(
        1.0,
        r**2,
        mass**2,
        spin**2,
    )

    if sigma <= 1e-14 * scale:
        raise ObserverCError(
            "Sigma est nul ou numériquement singulier."
        )

    if abs(delta) <= 1e-14 * scale:
        raise ObserverCError(
            "La métrique de Boyer-Lindquist est singulière "
            "à cette coordonnée radiale."
        )

    sin2 = sin_th**2

    metric = np.zeros((4, 4), dtype=float)

    metric[0, 0] = -(
        1.0 - 2.0 * mass * r / sigma
    )

    metric[1, 1] = sigma / delta
    metric[2, 2] = sigma

    metric[3, 3] = (
        r**2
        + spin**2
        + 2.0 * mass * r * spin**2 * sin2 / sigma
    ) * sin2

    metric[0, 3] = (
        -2.0 * mass * r * spin * sin2 / sigma
    )

    metric[3, 0] = metric[0, 3]

    if not np.all(np.isfinite(metric)):
        raise ObserverCError(
            "La métrique calculée contient une valeur non finie."
        )

    return metric


def create_observer_C(
    position: ObserverCPosition,
    kinematics: ObserverCKinematics,
    mass_parameter: float,
    spin_parameter: float,
    local_frame: Optional[ObserverCLocalFrame] = None,
    metric_function: Optional[MetricFunction] = None,
) -> ObserverC:
    """Construit un observateur C."""
    return ObserverC(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        local_frame=local_frame,
        metric_function=metric_function,
        label="C",
    )


def run_self_tests() -> None:
    """Exécute les tests internes de observer_C.py."""

    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    position = ObserverCPosition(
        t=0.0,
        r=radius,
        theta=theta,
        phi=0.0,
    )

    lapse = np.sqrt(
        1.0 - 2.0 * mass / radius
    )

    ut = 1.0 / lapse

    kinematics = ObserverCKinematics(
        components=(ut, 0.0, 0.0, 0.0)
    )

    frame = ObserverCLocalFrame(
        vectors=(
            (ut, 0.0, 0.0, 0.0),
            (0.0, lapse, 0.0, 0.0),
            (0.0, 0.0, 1.0 / radius, 0.0),
            (0.0, 0.0, 0.0, 1.0 / radius),
        )
    )

    observer = create_observer_C(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
        local_frame=frame,
    )

    assert np.isclose(
        observer.validate_timelike(),
        -1.0,
    )

    assert observer.is_outside_outer_horizon()
    assert observer.is_outside_stationary_limit()
    assert not observer.is_inside_ergoregion()

    assert observer.validate_future_directed() > 0.0
    assert observer.validate_local_frame()
    assert observer.validate_frame_time_axis()
    assert observer.validate_observer()

    # État initial destiné au moteur de trajectoires.
    initial_position, initial_velocity = (
        observer.trajectory_initial_state()
    )

    assert initial_position.shape == (4,)
    assert initial_velocity.shape == (4,)

    assert np.allclose(
        initial_position,
        [0.0, radius, theta, 0.0],
    )

    assert np.allclose(
        initial_velocity,
        [ut, 0.0, 0.0, 0.0],
    )

    # Adaptateur métrique destiné à trajectories.py.
    metric_adapter = observer.trajectory_metric_function()

    assert np.allclose(
        metric_adapter(initial_position),
        observer.metric,
    )

    # Rejet d'une base non orthonormale.
    invalid_frame = ObserverCLocalFrame(
        vectors=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )

    invalid_observer = create_observer_C(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
        local_frame=invalid_frame,
    )

    try:
        invalid_observer.validate_local_frame()
    except ObserverCError:
        pass
    else:
        raise AssertionError(
            "Une base non orthonormale aurait dû être rejetée."
        )

    # Rejet d'un axe temporel qui ne correspond pas à u.
    wrong_time_frame = ObserverCLocalFrame(
        vectors=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, lapse, 0.0, 0.0),
            (0.0, 0.0, 1.0 / radius, 0.0),
            (0.0, 0.0, 0.0, 1.0 / radius),
        )
    )

    wrong_time_observer = create_observer_C(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
        local_frame=wrong_time_frame,
    )

    try:
        wrong_time_observer.validate_frame_time_axis()
    except ObserverCError:
        pass
    else:
        raise AssertionError(
            "Un axe temporel différent de la quadrivitesse "
            "aurait dû être rejeté."
        )

    # Contrôle de la région d'ergosphère pour Kerr en rotation.
    rotating_position = ObserverCPosition(
        t=0.0,
        r=1.8,
        theta=np.pi / 2.0,
        phi=0.0,
    )

    rotating_observer = create_observer_C(
        position=rotating_position,
        kinematics=ObserverCKinematics(
            components=(1.0, -0.1, 0.0, 0.0)
        ),
        mass_parameter=1.0,
        spin_parameter=0.9,
    )

    assert rotating_observer.is_outside_outer_horizon()
    assert rotating_observer.is_inside_ergoregion()
    assert not rotating_observer.is_outside_stationary_limit()

    print("observer_C.py : self-tests OK")


if __name__ == "__main__":
    run_self_tests()
