
"""
probe_B.py

Définition de l'observateur B dans KERR_NEUTRON_OBSERVATORY.

Responsabilités :
    - représenter la position de B en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse contravariante ;
    - évaluer la métrique au point occupé par B ;
    - vérifier la normalisation temporelle ;
    - caractériser sa position relativement à l'horizon et
      à la limite stationnaire.

B est indépendant de A :
    - aucune trajectoire n'est imposée ;
    - aucune relation de synchronisation n'est supposée ;
    - aucun signal n'est calculé ici.

Convention :
    - signature métrique (-,+,+,+) ;
    - coordonnées (t, r, theta, phi) ;
    - unités géométriques G = c = 1 ;
    - g_mu_nu u^mu u^nu = -1.

La cohérence dynamique de la trajectoire doit être vérifiée
séparément dans les modules de dynamique et de trajectoire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


Array = np.ndarray
MetricFunction = Callable[[float, float, float], Array]


@dataclass(frozen=True)
class ProbeBPosition:
    """Position de B en coordonnées de Boyer-Lindquist."""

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
            raise ValueError("La position de B contient une valeur non finie.")

        if self.r <= 0.0:
            raise ValueError("r doit être strictement positif.")

        if not 0.0 <= self.theta <= np.pi:
            raise ValueError("theta doit appartenir à [0, pi].")

        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "r", float(self.r))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "phi", float(self.phi))


@dataclass(frozen=True)
class ProbeBKinematics:
    """
    Quadrivitesse de B dans la base coordonnée BL.

    components = (u^t, u^r, u^theta, u^phi)
    """

    components: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.components, dtype=float)

        if values.shape != (4,):
            raise ValueError(
                "La quadrivitesse de B doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "La quadrivitesse de B contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "components",
            tuple(float(value) for value in values),
        )

    @property
    def vector(self) -> Array:
        """Retourne la quadrivitesse sous forme de tableau NumPy."""

        return np.asarray(self.components, dtype=float)


@dataclass(frozen=True)
class ProbeB:
    """
    Observateur B.

    La métrique peut être fournie explicitement. À défaut,
    la métrique de Kerr est évaluée à partir de M et a.
    """

    position: ProbeBPosition
    kinematics: ProbeBKinematics
    mass_parameter: float
    spin_parameter: float
    metric_function: Optional[MetricFunction] = None
    label: str = "B"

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
        """Évalue la métrique au point occupé par B."""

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
                f"Quadrivitesse de B non normalisée : norme={norm:.12g}, "
                "valeur attendue=-1."
            )

        return True

    def is_outside_outer_horizon(self) -> bool:
        """Indique si B se trouve strictement à l'extérieur de r+."""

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

    def is_outside_stationary_limit(self) -> bool:
        """Indique si B se trouve à l'extérieur de la limite stationnaire."""

        m = self.mass_parameter
        a = self.spin_parameter
        theta = self.position.theta

        r_ergosphere = m + np.sqrt(
            m**2 - a**2 * np.cos(theta)**2
        )

        return self.position.r > r_ergosphere

    def radial_coordinate(self) -> float:
        """Retourne la coordonnée radiale de B."""

        return self.position.r

    def radial_coordinate_velocity(self) -> float:
        """
        Retourne dr/dtau = u^r.

        Cette quantité est une composante de quadrivitesse,
        pas une vitesse radiale mesurée par un observateur local.
        """

        return float(self.kinematics.components[1])

    def is_radially_infalling(self) -> bool:
        """
        Indicateur cinématique élémentaire.

        u^r < 0 signifie que la coordonnée radiale BL diminue
        localement le long de la ligne d'univers.
        """

        return self.radial_coordinate_velocity() < 0.0


def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> Array:
    """
    Métrique de Kerr covariante en coordonnées BL.

    Signature (-,+,+,+).
    Ordre : (t, r, theta, phi).
    """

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
        raise ValueError("La métrique calculée contient une valeur non finie.")

    return metric


def create_probe_B(
    position: ProbeBPosition,
    kinematics: ProbeBKinematics,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
) -> ProbeB:
    """Construit l'observateur B à partir de ses données explicites."""

    return ProbeB(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        metric_function=metric_function,
        label="B",
    )


def self_test() -> None:
    """Tests élémentaires de cohérence."""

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

    # Observateur statique dans Schwarzschild.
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

    assert probe.validate_timelike()
    assert probe.is_outside_outer_horizon()
    assert probe.is_outside_stationary_limit()
    assert not probe.is_radially_infalling()

    # État avec une composante radiale entrante.
    infalling = create_probe_B(
        position=position,
        kinematics=ProbeBKinematics(
            components=(ut, -0.1, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert infalling.is_radially_infalling()

    # Vérification de la métrique.
    metric = probe.metric

    assert metric.shape == (4, 4)
    assert np.allclose(metric, metric.T, atol=1e-12)

    # Rejet d'une quadrivitesse incorrecte.
    invalid = create_probe_B(
        position=position,
        kinematics=ProbeBKinematics(
            components=(1.0, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    try:
        invalid.validate_timelike()
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )


if __name__ == "__main__":
    self_test()
    print("probe_B.py : self-test terminé.")
