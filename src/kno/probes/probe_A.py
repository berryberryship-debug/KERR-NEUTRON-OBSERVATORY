
"""
probe_A.py

Définition de l'observateur A dans KERR_NEUTRON_OBSERVATORY.

Responsabilités :
    - représenter la position de A en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse ;
    - vérifier la normalisation temporelle de cette quadrivitesse ;
    - distinguer les données prescrites des grandeurs calculées ;
    - fournir les contrôles géométriques élémentaires.

Convention :
    - signature métrique (-,+,+,+) ;
    - coordonnées (t, r, theta, phi) ;
    - unités géométriques G = c = 1 ;
    - quadrivitesse normalisée par g_mu_nu u^mu u^nu = -1.

Ce module ne calcule pas :
    - les équations du mouvement ;
    - les géodésiques ;
    - la stabilité orbitale ;
    - la propagation des photons ;
    - les fréquences reçues.

La normalisation de la quadrivitesse ne démontre pas, à elle seule,
que l'état cinématique fourni correspond à une trajectoire physique
réalisable ou à une géodésique.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


Array = np.ndarray
MetricFunction = Callable[[float, float, float], Array]


@dataclass(frozen=True)
class ProbePosition:
    """
    Position de l'observateur en coordonnées de Boyer-Lindquist.

    Le temps t et l'angle phi sont conservés comme coordonnées
    numériques. Leur interprétation dépend du système d'unités
    et du référentiel choisis.
    """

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
            raise ValueError("La position contient une valeur non finie.")

        if self.r <= 0.0:
            raise ValueError("r doit être strictement positif.")

        if not 0.0 <= self.theta <= np.pi:
            raise ValueError("theta doit appartenir à [0, pi].")

        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "r", float(self.r))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "phi", float(self.phi))


@dataclass(frozen=True)
class ProbeKinematics:
    """
    État cinématique de l'observateur.

    components :
        (u^t, u^r, u^theta, u^phi)

    Ces composantes sont contravariantes et exprimées dans
    la base coordonnée de Boyer-Lindquist.
    """

    components: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.components, dtype=float)

        if values.shape != (4,):
            raise ValueError(
                "La quadrivitesse doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "La quadrivitesse contient une valeur non finie."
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
class ProbeA:
    """
    Observateur A.

    mass_parameter et spin_parameter définissent le fond de Kerr
    auquel l'état est associé.

    metric_function peut être fournie explicitement pour permettre
    l'utilisation d'une métrique différente de la métrique de Kerr.
    """

    position: ProbePosition
    kinematics: ProbeKinematics
    mass_parameter: float
    spin_parameter: float
    metric_function: Optional[MetricFunction] = None
    label: str = "A"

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
        """
        Évalue la métrique au point occupé par A.

        La métrique fournie doit retourner une matrice 4x4
        dans l'ordre des coordonnées (t, r, theta, phi).
        """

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
        """
        Vérifie la normalisation d'une quadrivitesse temporelle.

        Une quadrivitesse physique normalisée doit satisfaire :

            g_mu_nu u^mu u^nu = -1

        Cette vérification est nécessaire, mais pas suffisante
        pour établir la cohérence dynamique de la trajectoire.
        """

        if tolerance <= 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance doit être positive et finie.")

        norm = self.four_velocity_norm

        if not np.isclose(norm, -1.0, atol=tolerance, rtol=0.0):
            raise ValueError(
                f"Quadrivitesse non normalisée : norme={norm:.12g}, "
                "valeur attendue=-1."
            )

        return True

    def is_outside_outer_horizon(self) -> bool:
        """Indique si r est strictement supérieur à r+."""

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
        """
        Indique si la position est extérieure à la limite
        stationnaire de Kerr à la latitude considérée.

        Cette propriété n'est pas une condition générale
        d'existence d'un observateur temporel.
        """

        m = self.mass_parameter
        a = self.spin_parameter
        theta = self.position.theta

        r_ergosphere = m + np.sqrt(
            m**2 - a**2 * np.cos(theta)**2
        )

        return self.position.r > r_ergosphere


def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> Array:
    """
    Métrique de Kerr covariante en coordonnées BL.

    Signature (-,+,+,+).

    Ordre des coordonnées :
        (t, r, theta, phi)

    Cette implémentation reprend la forme standard de Kerr.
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
        raise ValueError("Singularité de coordonnées ou de courbure.")

    metric = np.zeros((4, 4), dtype=float)

    metric[0, 0] = -(
        1.0 - 2.0 * mass * r / sigma
    )

    metric[1, 1] = sigma / delta if abs(delta) > 1e-14 else np.inf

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
        raise ValueError(
            "La métrique BL n'est pas finie à cette position. "
            "Vérifier notamment la proximité de l'horizon."
        )

    return metric


def create_probe_A(
    position: ProbePosition,
    kinematics: ProbeKinematics,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
) -> ProbeA:
    """Fabrique un observateur A à partir de ses données explicites."""

    return ProbeA(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        metric_function=metric_function,
        label="A",
    )


def self_test() -> None:
    """
    Tests élémentaires.

    Vérifie :
        - la métrique de Schwarzschild comme limite a=0 ;
        - la symétrie de la métrique ;
        - la normalisation d'un observateur statique
          dans le cas Schwarzschild ;
        - la détection d'une position extérieure à l'horizon ;
        - le rejet d'une quadrivitesse incorrecte.
    """

    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    metric = kerr_metric(
        mass=mass,
        spin=spin,
        r=radius,
        theta=theta,
    )

    assert metric.shape == (4, 4)
    assert np.allclose(metric, metric.T)

    # Schwarzschild : g_tt = -(1 - 2M/r).
    expected_gtt = -(1.0 - 2.0 * mass / radius)

    assert np.isclose(metric[0, 0], expected_gtt)

    # Observateur statique Schwarzschild.
    ut = 1.0 / np.sqrt(1.0 - 2.0 * mass / radius)

    position = ProbePosition(
        t=0.0,
        r=radius,
        theta=theta,
        phi=0.0,
    )

    kinematics = ProbeKinematics(
        components=(ut, 0.0, 0.0, 0.0)
    )

    probe = create_probe_A(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert probe.validate_timelike()
    assert probe.is_outside_outer_horizon()
    assert probe.is_outside_stationary_limit()

    # Quadrivitesse volontairement incorrecte.
    invalid_probe = create_probe_A(
        position=position,
        kinematics=ProbeKinematics(
            components=(1.0, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    try:
        invalid_probe.validate_timelike()
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )

    # Une position sur l'horizon BL ne doit pas être évaluée
    # par cette représentation singulière.
    try:
        kerr_metric(
            mass=1.0,
            spin=0.0,
            r=2.0,
            theta=np.pi / 2.0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "La singularité de coordonnées BL aurait dû être signalée."
        )


if __name__ == "__main__":
    self_test()
    print("probe_A.py : self-test terminé.")
