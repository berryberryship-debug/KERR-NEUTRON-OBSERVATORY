
"""
observer_C.py

Définition de l'observateur C dans KERR_NEUTRON_OBSERVATORY.

Responsabilités :
    - représenter la position de C en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse contravariante ;
    - évaluer la métrique au point occupé par C ;
    - vérifier la normalisation temporelle ;
    - construire une base orthonormale locale à partir de données
      explicites ;
    - caractériser sa position relativement à l'horizon.

Convention :
    - signature métrique (-,+,+,+) ;
    - coordonnées (t, r, theta, phi) ;
    - unités géométriques G = c = 1 ;
    - quadrivitesse normalisée par g_mu_nu u^mu u^nu = -1.

Limites :
    - aucune trajectoire n'est intégrée ;
    - aucun détecteur d'ondes gravitationnelles n'est simulé ;
    - aucun canal quantique n'est construit ;
    - aucune mesure n'est déduite de la seule présence de C.

La base locale fournie doit être vérifiée par rapport à la métrique
du point considéré. Elle n'est pas automatiquement une base
physiquement réalisable pour une configuration arbitraire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


Array = np.ndarray
MetricFunction = Callable[[float, float, float], Array]


@dataclass(frozen=True)
class ObserverCPosition:
    """Position de C en coordonnées de Boyer-Lindquist."""

    t: float
    r: float
    theta: float
    phi: float

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.t, self.r, self.theta, self.phi],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            raise ValueError("La position de C contient une valeur non finie.")

        if self.r <= 0.0:
            raise ValueError("r doit être strictement positif.")

        if not 0.0 <= self.theta <= np.pi:
            raise ValueError("theta doit appartenir à [0, pi].")

        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "r", float(self.r))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "phi", float(self.phi))


@dataclass(frozen=True)
class ObserverCKinematics:
    """Quadrivitesse contravariante de C dans la base coordonnée BL."""

    components: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.components, dtype=float)

        if values.shape != (4,):
            raise ValueError(
                "La quadrivitesse de C doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "La quadrivitesse de C contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "components",
            tuple(float(value) for value in values),
        )

    @property
    def vector(self) -> Array:
        return np.asarray(self.components, dtype=float)


@dataclass(frozen=True)
class ObserverCLocalFrame:
    """
    Base locale orthonormale contravariante.

    Les quatre vecteurs sont stockés comme lignes :

        frame[0] = e_(0)
        frame[1] = e_(1)
        frame[2] = e_(2)
        frame[3] = e_(3)

    La convention de signature est (-,+,+,+).
    """

    vectors: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]

    def __post_init__(self) -> None:
        frame = np.asarray(self.vectors, dtype=float)

        if frame.shape != (4, 4):
            raise ValueError(
                "La base locale doit contenir quatre vecteurs de dimension 4."
            )

        if not np.all(np.isfinite(frame)):
            raise ValueError("La base locale contient une valeur non finie.")

        object.__setattr__(
            self,
            "vectors",
            tuple(
                tuple(float(value) for value in vector)
                for vector in frame
            ),
        )

    @property
    def matrix(self) -> Array:
        """Retourne la matrice des quatre vecteurs de base."""

        return np.asarray(self.vectors, dtype=float)


@dataclass(frozen=True)
class ObserverC:
    """Observateur C et son état géométrique."""

    position: ObserverCPosition
    kinematics: ObserverCKinematics
    mass_parameter: float
    spin_parameter: float
    local_frame: Optional[ObserverCLocalFrame] = None
    metric_function: Optional[MetricFunction] = None
    label: str = "C"

    def __post_init__(self) -> None:
        mass = float(self.mass_parameter)
        spin = float(self.spin_parameter)

        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError(
                "mass_parameter doit être strictement positif."
            )

        if not np.isfinite(spin):
            raise ValueError("spin_parameter doit être fini.")

        if abs(spin) > mass:
            raise ValueError(
                "Le paramètre de spin doit satisfaire |a| <= M."
            )

        if not self.label:
            raise ValueError("label ne peut pas être vide.")

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)

    @property
    def metric(self) -> Array:
        """Évalue la métrique covariante au point de C."""

        if self.metric_function is not None:
            metric = self.metric_function(
                self.position.r,
                self.position.theta,
                self.position.phi,
            )
        else:
            metric = kerr_metric(
                mass=self.mass_parameter,
                spin=self.spin_parameter,
                r=self.position.r,
                theta=self.position.theta,
            )

        metric = np.asarray(metric, dtype=float)

        if metric.shape != (4, 4):
            raise ValueError("La métrique doit avoir la forme (4, 4).")

        if not np.all(np.isfinite(metric)):
            raise ValueError("La métrique contient une valeur non finie.")

        if not np.allclose(metric, metric.T, atol=1e-10):
            raise ValueError("La métrique doit être symétrique.")

        return metric

    @property
    def four_velocity_norm(self) -> float:
        """Calcule g_mu_nu u^mu u^nu."""

        u = self.kinematics.vector

        return float(u @ self.metric @ u)

    def validate_timelike(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """Vérifie la normalisation temporelle de la quadrivitesse."""

        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance doit être positive et finie.")

        norm = self.four_velocity_norm

        if not np.isclose(norm, -1.0, atol=tolerance, rtol=0.0):
            raise ValueError(
                f"Quadrivitesse de C non normalisée : norme={norm:.12g}, "
                "valeur attendue=-1."
            )

        return True

    def is_outside_outer_horizon(self) -> bool:
        """Indique si C est strictement à l'extérieur de r+."""

        discriminant = (
            self.mass_parameter**2
            - self.spin_parameter**2
        )

        if discriminant < 0.0:
            return False

        r_plus = (
            self.mass_parameter
            + np.sqrt(discriminant)
        )

        return self.position.r > r_plus

    def validate_local_frame(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """
        Vérifie l'orthonormalité de la base locale.

        La condition attendue est :

            g_mu_nu e_(a)^mu e_(b)^nu = eta_ab

        où eta = diag(-1, 1, 1, 1).

        Si aucune base locale n'est fournie, la méthode échoue
        explicitement.
        """

        if self.local_frame is None:
            raise ValueError("Aucune base locale n'a été fournie.")

        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance doit être positive et finie.")

        frame = self.local_frame.matrix
        gram = frame @ self.metric @ frame.T

        minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])

        if not np.allclose(
            gram,
            minkowski,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ValueError(
                "La base locale n'est pas orthonormale "
                "pour la métrique au point de C."
            )

        return True

    def validate_frame_time_axis(
        self,
        tolerance: float = 1e-8,
    ) -> bool:
        """
        Vérifie que e_(0) correspond à la quadrivitesse de C.

        Cette condition est nécessaire si la base est censée être
        le référentiel propre de C.
        """

        if self.local_frame is None:
            raise ValueError("Aucune base locale n'a été fournie.")

        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance doit être positive et finie.")

        e0 = self.local_frame.matrix[0]
        u = self.kinematics.vector

        if not np.allclose(e0, u, atol=tolerance, rtol=0.0):
            raise ValueError(
                "Le vecteur temporel e_(0) doit correspondre "
                "à la quadrivitesse de C."
            )

        return True


def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> Array:
    """Métrique de Kerr covariante en coordonnées BL."""

    mass = float(mass)
    spin = float(spin)
    r = float(r)
    theta = float(theta)

    if (
        not np.all(np.isfinite([mass, spin, r, theta]))
        or mass <= 0.0
        or abs(spin) > mass
        or r <= 0.0
        or not 0.0 <= theta <= np.pi
    ):
        raise ValueError("Paramètres de métrique de Kerr invalides.")

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    sigma = r**2 + spin**2 * cos_theta**2
    delta = r**2 - 2.0 * mass * r + spin**2

    if abs(sigma) <= 1e-14:
        raise ValueError("Sigma est nul.")

    if abs(delta) <= 1e-14:
        raise ValueError(
            "La métrique BL est singulière à cette coordonnée radiale."
        )

    metric = np.zeros((4, 4), dtype=float)

    metric[0, 0] = -(1.0 - 2.0 * mass * r / sigma)
    metric[1, 1] = sigma / delta
    metric[2, 2] = sigma

    metric[3, 3] = (
        r**2
        + spin**2
        + 2.0 * mass * r * spin**2 * sin_theta**2 / sigma
    ) * sin_theta**2

    metric[0, 3] = (
        -2.0 * mass * r * spin * sin_theta**2 / sigma
    )
    metric[3, 0] = metric[0, 3]

    if not np.all(np.isfinite(metric)):
        raise ValueError("La métrique contient une valeur non finie.")

    return metric


def create_observer_C(
    position: ObserverCPosition,
    kinematics: ObserverCKinematics,
    mass_parameter: float,
    spin_parameter: float,
    local_frame: Optional[ObserverCLocalFrame] = None,
    metric_function: Optional[MetricFunction] = None,
) -> ObserverC:
    """Construit l'observateur C à partir de données explicites."""

    return ObserverC(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        local_frame=local_frame,
        metric_function=metric_function,
        label="C",
    )


def self_test() -> None:
    """Tests analytiques élémentaires."""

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

    ut = 1.0 / np.sqrt(1.0 - 2.0 * mass / radius)

    kinematics = ObserverCKinematics(
        components=(ut, 0.0, 0.0, 0.0)
    )

    # Dans cette configuration Schwarzschild, la base statique
    # orthonormale est diagonale dans la base BL.
    frame = ObserverCLocalFrame(
        vectors=(
            (ut, 0.0, 0.0, 0.0),
            (0.0, np.sqrt(1.0 - 2.0 * mass / radius), 0.0, 0.0),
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

    assert observer.validate_timelike()
    assert observer.is_outside_outer_horizon()
    assert observer.validate_local_frame()
    assert observer.validate_frame_time_axis()

    # Vérification du rejet d'une base non orthonormale.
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
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Une base non orthonormale aurait dû être rejetée."
        )


if __name__ == "__main__":
    self_test()
    print("observer_C.py : self-test terminé.")
