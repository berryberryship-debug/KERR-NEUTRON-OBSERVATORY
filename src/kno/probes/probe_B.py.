
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/probe_B.py

Définition de la sonde B.

Responsabilités :
    - représenter la position de B en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse contravariante ;
    - évaluer la métrique de Kerr ou une métrique fournie ;
    - vérifier la normalisation temporelle et l'orientation future ;
    - caractériser sa position relativement à l'horizon et à
      la limite stationnaire ;
    - fournir des indicateurs cinématiques simples ;
    - fournir un état et un adaptateur compatibles avec trajectories.py.

B est indépendante de A.

Convention :
    - coordonnées : (t, r, theta, phi) ;
    - signature métrique : (-, +, +, +) ;
    - quadrivitesse contravariante : (u^t, u^r, u^theta, u^phi) ;
    - unités géométriques : G = c = 1 ;
    - métrique de Kerr en coordonnées de Boyer-Lindquist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

# Interface historique de probe_B.py :
# metric_function(r, theta, phi) -> matrice 4x4.
MetricFunction = Callable[[float, float, float], FloatArray]

# Interface attendue par trajectories.py :
# metric_function(position_4d) -> matrice 4x4.
TrajectoryMetricFunction = Callable[[FloatArray], FloatArray]


class ProbeBError(ValueError):
    """Erreur de cohérence de la sonde B."""


def _finite_scalar(value: float, name: str) -> float:
    """Convertit une valeur en float et vérifie sa finitude."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeBError(f"{name} doit être un scalaire numérique.") from exc

    if not np.isfinite(result):
        raise ProbeBError(f"{name} doit être fini.")

    return result


@dataclass(frozen=True)
class ProbeBPosition:
    """Position de B en coordonnées de Boyer-Lindquist."""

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
            raise ProbeBError("r doit être strictement positif.")

        if not (0.0 <= theta <= np.pi):
            raise ProbeBError("theta doit appartenir à [0, pi].")

        object.__setattr__(self, "t", t)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "phi", phi)

    def as_array(self) -> FloatArray:
        """Retourne (t, r, theta, phi) sous forme de tableau."""
        return np.array(
            [self.t, self.r, self.theta, self.phi],
            dtype=float,
        )


@dataclass(frozen=True)
class ProbeBKinematics:
    """Quadrivitesse contravariante de B."""

    components: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        try:
            values = np.asarray(self.components, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProbeBError(
                "La quadrivitesse de B doit être numérique."
            ) from exc

        if values.shape != (4,):
            raise ProbeBError(
                "La quadrivitesse de B doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ProbeBError(
                "La quadrivitesse de B contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "components",
            tuple(float(value) for value in values),
        )

    @property
    def vector(self) -> FloatArray:
        """Retourne la quadrivitesse sous forme de tableau."""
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
class ProbeB:
    """État géométrique et cinématique instantané de la sonde B."""

    position: ProbeBPosition
    kinematics: ProbeBKinematics
    mass_parameter: float
    spin_parameter: float
    metric_function: Optional[MetricFunction] = None
    label: str = "B"

    def __post_init__(self) -> None:
        mass = _finite_scalar(self.mass_parameter, "mass_parameter")
        spin = _finite_scalar(self.spin_parameter, "spin_parameter")

        if mass <= 0.0:
            raise ProbeBError(
                "mass_parameter doit être strictement positif."
            )

        if abs(spin) > mass:
            raise ProbeBError(
                "Le paramètre de spin doit satisfaire |a| <= M."
            )

        if not isinstance(self.position, ProbeBPosition):
            raise ProbeBError(
                "position doit être une instance de ProbeBPosition."
            )

        if not isinstance(self.kinematics, ProbeBKinematics):
            raise ProbeBError(
                "kinematics doit être une instance de ProbeBKinematics."
            )

        if not isinstance(self.label, str) or not self.label.strip():
            raise ProbeBError("label doit être une chaîne non vide.")

        if self.metric_function is not None and not callable(
            self.metric_function
        ):
            raise ProbeBError("metric_function doit être appelable.")

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)
        object.__setattr__(self, "label", self.label.strip())

    @property
    def metric(self) -> FloatArray:
        """
        Évalue la métrique au point occupé par B.

        Le callback historique reçoit (r, theta, phi).
        """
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
            raise ProbeBError(
                "La métrique retournée n'est pas numérique."
            ) from exc

        if metric.shape != (4, 4):
            raise ProbeBError(
                "La métrique doit avoir la forme (4, 4)."
            )

        if not np.all(np.isfinite(metric)):
            raise ProbeBError(
                "La métrique contient une valeur non finie."
            )

        if not np.allclose(
            metric,
            metric.T,
            atol=1e-10,
            rtol=1e-10,
        ):
            raise ProbeBError(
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
        m = self.mass_parameter
        a = self.spin_parameter

        return float(m + np.sqrt(m * m - a * a))

    @property
    def stationary_limit_radius(self) -> float:
        """Rayon de la limite stationnaire à theta."""
        m = self.mass_parameter
        a = self.spin_parameter
        theta = self.position.theta

        radicand = m * m - a * a * np.cos(theta) ** 2

        # Le radicand est non négatif pour un Kerr subextrémal.
        return float(m + np.sqrt(max(0.0, radicand)))

    @property
    def g_tt(self) -> float:
        """Composante temporelle covariante de la métrique."""
        return float(self.metric[0, 0])

    def validate_timelike(self, tolerance: float = 1e-8) -> float:
        """
        Vérifie g(u,u) = -1.

        Retourne la norme calculée.
        """
        tolerance = _finite_scalar(tolerance, "tolerance")

        if tolerance <= 0.0:
            raise ProbeBError(
                "tolerance doit être strictement positive."
            )

        norm = self.four_velocity_norm

        if not np.isclose(
            norm,
            -1.0,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ProbeBError(
                "Quadrivitesse de B non normalisée : "
                f"g(u,u) = {norm:.12g}, attendu -1."
            )

        return norm

    def validate_future_directed(self) -> float:
        """
        Vérifie u^t > 0.

        Cette condition est utilisée dans la région extérieure de
        l'horizon en coordonnées de Boyer-Lindquist.
        """
        if not self.is_outside_outer_horizon():
            raise ProbeBError(
                "Le contrôle temporel en coordonnées de "
                "Boyer-Lindquist exige une position extérieure "
                "à l'horizon."
            )

        ut = self.kinematics.ut

        if ut <= 0.0:
            raise ProbeBError(
                "La quadrivitesse de B n'est pas orientée vers le futur "
                "(u^t doit être positif)."
            )

        return ut

    def is_outside_outer_horizon(self) -> bool:
        """Indique si B se trouve strictement à l'extérieur de l'horizon."""
        return self.position.r > self.outer_horizon_radius

    def is_outside_stationary_limit(self) -> bool:
        """
        Indique si B est à l'extérieur de la limite stationnaire.

        Une valeur False n'implique pas que B soit à l'intérieur
        de l'horizon : la région d'ergosphère est distincte.
        """
        return self.position.r > self.stationary_limit_radius

    def is_inside_ergoregion(self) -> bool:
        """Indique si B est entre l'horizon et la limite stationnaire."""
        return (
            self.is_outside_outer_horizon()
            and not self.is_outside_stationary_limit()
        )

    def four_velocity(self) -> FloatArray:
        """Retourne la quadrivitesse contravariante."""
        return self.kinematics.vector

    def radial_coordinate_velocity(self) -> float:
        """Retourne u^r, vitesse radiale en coordonnée."""
        return self.kinematics.ur

    def is_radially_infalling(self) -> bool:
        """
        Indicateur cinématique : u^r < 0.

        Il s'agit d'un indicateur de vitesse coordonnée, et non
        d'une mesure indépendante des coordonnées.
        """
        return self.radial_coordinate_velocity() < 0.0

    def trajectory_initial_state(self) -> tuple[FloatArray, FloatArray]:
        """
        Retourne l'état initial attendu par trajectories.py.

        Ordre des composantes :
            position : (t, r, theta, phi)
            vitesse  : (u^t, u^r, u^theta, u^phi)
        """
        return (
            self.position.as_array(),
            self.kinematics.vector,
        )

    def trajectory_metric_function(self) -> TrajectoryMetricFunction:
        """
        Construit un adaptateur pour l'interface de trajectories.py.

        L'interface du moteur reçoit un vecteur de position à quatre
        composantes. L'interface historique de B reçoit trois scalaires.

        Le callback personnalisé reste donc compatible sans modifier
        son contrat historique.
        """
        def evaluate(position: FloatArray) -> FloatArray:
            try:
                coordinates = np.asarray(position, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ProbeBError(
                    "La position transmise au moteur doit être numérique."
                ) from exc

            if coordinates.shape != (4,):
                raise ProbeBError(
                    "La position du moteur doit comporter quatre composantes."
                )

            if not np.all(np.isfinite(coordinates)):
                raise ProbeBError(
                    "La position du moteur contient une valeur non finie."
                )

            if self.metric_function is not None:
                result = self.metric_function(
                    float(coordinates[1]),
                    float(coordinates[2]),
                    float(coordinates[3]),
                )
            else:
                result = kerr_metric(
                    mass=self.mass_parameter,
                    spin=self.spin_parameter,
                    r=float(coordinates[1]),
                    theta=float(coordinates[2]),
                )

            metric = np.asarray(result, dtype=float)

            if metric.shape != (4, 4):
                raise ProbeBError(
                    "La métrique adaptée doit avoir la forme (4, 4)."
                )

            if not np.all(np.isfinite(metric)):
                raise ProbeBError(
                    "La métrique adaptée contient une valeur non finie."
                )

            if not np.allclose(
                metric,
                metric.T,
                atol=1e-10,
                rtol=1e-10,
            ):
                raise ProbeBError(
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

    L'ordre des coordonnées est (t, r, theta, phi).
    """
    mass = _finite_scalar(mass, "mass")
    spin = _finite_scalar(spin, "spin")
    r = _finite_scalar(r, "r")
    theta = _finite_scalar(theta, "theta")

    if mass <= 0.0:
        raise ProbeBError("mass doit être strictement positif.")

    if abs(spin) > mass:
        raise ProbeBError("La métrique exige |a| <= M.")

    if r <= 0.0:
        raise ProbeBError("r doit être strictement positif.")

    if not (0.0 <= theta <= np.pi):
        raise ProbeBError("theta doit appartenir à [0, pi].")

    sin_th = np.sin(theta)
    cos_th = np.cos(theta)

    sigma = r**2 + spin**2 * cos_th**2
    delta = r**2 - 2.0 * mass * r + spin**2

    scale = max(1.0, r**2, mass**2, spin**2)

    if sigma <= 1e-14 * scale:
        raise ProbeBError("Sigma est nul ou numériquement singulier.")

    if abs(delta) <= 1e-14 * scale:
        raise ProbeBError(
            "La métrique de Boyer-Lindquist est singulière "
            "à cette coordonnée radiale."
        )

    sin2 = sin_th**2

    metric = np.zeros((4, 4), dtype=float)

    metric[0, 0] = -(1.0 - 2.0 * mass * r / sigma)

    metric[1, 1] = sigma / delta

    metric[2, 2] = sigma

    metric[3, 3] = (
        r**2
        + spin**2
        + (2.0 * mass * r * spin**2 * sin2 / sigma)
    ) * sin2

    metric[0, 3] = (
        -2.0 * mass * r * spin * sin2 / sigma
    )

    metric[3, 0] = metric[0, 3]

    if not np.all(np.isfinite(metric)):
        raise ProbeBError(
            "La métrique calculée contient une valeur non finie."
        )

    return metric


def create_probe_B(
    position: ProbeBPosition,
    kinematics: ProbeBKinematics,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
) -> ProbeB:
    """Construit une sonde B avec le label historique B."""
    return ProbeB(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        metric_function=metric_function,
        label="B",
    )


def run_self_tests() -> None:
    """Exécute les tests internes de probe_B.py."""

    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    position = ProbeBPosition(
        t=0.0,
        r=radius,
        theta=theta,
        phi=0.0,
    )

    ut = 1.0 / np.sqrt(1.0 - 2.0 * mass / radius)

    kinematics = ProbeBKinematics(
        components=(ut, 0.0, 0.0, 0.0)
    )

    probe = create_probe_B(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert np.isclose(probe.validate_timelike(), -1.0)
    assert np.isclose(probe.validate_future_directed(), ut)
    assert probe.is_outside_outer_horizon()
    assert probe.is_outside_stationary_limit()
    assert not probe.is_inside_ergoregion()
    assert not probe.is_radially_infalling()

    # Contrôle de l'état initial destiné au moteur de trajectoires.
    initial_position, initial_velocity = probe.trajectory_initial_state()

    assert initial_position.shape == (4,)
    assert initial_velocity.shape == (4,)
    assert np.allclose(initial_position, [0.0, radius, theta, 0.0])
    assert np.allclose(initial_velocity, [ut, 0.0, 0.0, 0.0])

    # Contrôle de l'adaptateur métrique.
    adapted_metric = probe.trajectory_metric_function()
    assert np.allclose(
        adapted_metric(initial_position),
        probe.metric,
    )

    # Contrôle d'une sonde à vitesse radiale entrante.
    infalling = create_probe_B(
        position=position,
        kinematics=ProbeBKinematics(
            components=(ut, -0.1, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert infalling.is_radially_infalling()

    # Contrôle de l'ergosphère de Kerr en rotation.
    rotating_position = ProbeBPosition(
        t=0.0,
        r=1.8,
        theta=np.pi / 2.0,
        phi=0.0,
    )

    rotating_probe = create_probe_B(
        position=rotating_position,
        kinematics=ProbeBKinematics(
            components=(1.0, -0.1, 0.0, 0.0)
        ),
        mass_parameter=1.0,
        spin_parameter=0.9,
    )

    assert rotating_probe.is_outside_outer_horizon()
    assert rotating_probe.is_inside_ergoregion()
    assert not rotating_probe.is_outside_stationary_limit()

    # Contrôle du rejet d'une quadrivitesse non normalisée.
    invalid_probe = create_probe_B(
        position=position,
        kinematics=ProbeBKinematics(
            components=(1.0, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    try:
        invalid_probe.validate_timelike()
    except ProbeBError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )

    # Contrôle du rejet d'une orientation temporelle négative.
    past_directed_probe = create_probe_B(
        position=position,
        kinematics=ProbeBKinematics(
            components=(-ut, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    try:
        past_directed_probe.validate_future_directed()
    except ProbeBError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse orientée vers le passé aurait dû être rejetée."
        )

    print("probe_B.py : self-tests OK")


if __name__ == "__main__":
    run_self_tests()
