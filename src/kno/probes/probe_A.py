"""
probe_A.py

Définition de l'observateur A dans KERR_NEUTRON_OBSERVATORY.

Responsabilités :
    - représenter la position de A en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse ;
    - vérifier la normalisation temporelle de cette quadrivitesse ;
    - distinguer les données prescrites des grandeurs calculées ;
    - fournir les contrôles géométriques élémentaires ;
    - servir de base pour un rôle émetteur / récepteur / réfléchissant.

Convention :
    - signature métrique (-,+,+,+) ;
    - coordonnées (t, r, theta, phi) ;
    - unités géométriques G = c = 1 ;
    - quadrivitesse normalisée par g_μν u^μ u^ν = -1.

Ce module ne calcule pas :
    - les équations du mouvement ;
    - les géodésiques ;
    - la stabilité orbitale ;
    - la propagation des photons ;
    - les fréquences reçues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


Array = np.ndarray
MetricFunction = Callable[[float, float, float], Array]


@dataclass(frozen=True)
class ProbePosition:
    """Position de l'observateur en coordonnées de Boyer-Lindquist."""

    t: float
    r: float
    theta: float
    phi: float

    def __post_init__(self) -> None:
        values = np.asarray([self.t, self.r, self.theta, self.phi], dtype=float)

        if not np.all(np.isfinite(values)):
            raise ValueError("La position contient une valeur non finie.")
        if self.r <= 0.0:
            raise ValueError("r doit être strictement positif.")
        if not (0.0 <= self.theta <= np.pi):
            raise ValueError("theta doit appartenir à [0, π].")

        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "r", float(self.r))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "phi", float(self.phi))

    def as_array(self) -> Array:
        """Retourne (t, r, θ, φ) sous forme de tableau."""
        return np.array([self.t, self.r, self.theta, self.phi], dtype=float)


@dataclass(frozen=True)
class ProbeKinematics:
    """
    État cinématique de l'observateur.

    components : (u^t, u^r, u^θ, u^φ)  – composantes contravariantes
    """

    components: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.components, dtype=float)

        if values.shape != (4,):
            raise ValueError("La quadrivitesse doit comporter exactement quatre composantes.")
        if not np.all(np.isfinite(values)):
            raise ValueError("La quadrivitesse contient une valeur non finie.")

        object.__setattr__(
            self,
            "components",
            tuple(float(v) for v in values),
        )

    @property
    def vector(self) -> Array:
        """Retourne la quadrivitesse sous forme de tableau NumPy."""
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
class ProbeA:
    """
    Observateur A.

    mass_parameter et spin_parameter définissent le fond de Kerr.
    metric_function peut être fournie explicitement pour une métrique différente.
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
            raise ValueError("mass_parameter doit être strictement positif.")
        if not np.isfinite(spin):
            raise ValueError("spin_parameter doit être fini.")
        if abs(spin) > mass:
            raise ValueError("Le paramètre de spin doit satisfaire |a| ≤ M.")
        if not self.label:
            raise ValueError("label ne peut pas être vide.")

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)

    # ------------------------------------------------------------------
    # Métrique
    # ------------------------------------------------------------------

    @property
    def metric(self) -> Array:
        """Évalue la métrique covariante au point occupé par A."""
        if self.metric_function is not None:
            metric = self.metric_function(
                self.position.r, self.position.theta, self.position.phi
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

    # ------------------------------------------------------------------
    # Normalisation et validation
    # ------------------------------------------------------------------

    @property
    def four_velocity_norm(self) -> float:
        """Calcule g_μν u^μ u^ν."""
        u = self.kinematics.vector
        return float(u @ self.metric @ u)

    def validate_timelike(self, tolerance: float = 1e-8) -> bool:
        """
        Vérifie la normalisation d'une quadrivitesse temporelle :
            g_μν u^μ u^ν = -1
        """
        if tolerance <= 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance doit être positive et finie.")

        norm = self.four_velocity_norm
        if not np.isclose(norm, -1.0, atol=tolerance, rtol=0.0):
            raise ValueError(
                f"Quadrivitesse non normalisée : norme = {norm:.12g}, attendu = -1."
            )
        return True

    # ------------------------------------------------------------------
    # Géométrie de Kerr
    # ------------------------------------------------------------------

    def is_outside_outer_horizon(self) -> bool:
        """Indique si r > r₊."""
        disc = self.mass_parameter**2 - self.spin_parameter**2
        if disc < 0.0:
            return False
        r_plus = self.mass_parameter + np.sqrt(disc)
        return self.position.r > r_plus

    def is_outside_stationary_limit(self) -> bool:
        """Indique si la position est extérieure à la limite stationnaire."""
        m = self.mass_parameter
        a = self.spin_parameter
        theta = self.position.theta
        r_ergo = m + np.sqrt(m**2 - a**2 * np.cos(theta) ** 2)
        return self.position.r > r_ergo

    # ------------------------------------------------------------------
    # Accesseurs utiles pour émission / réception / réflexion
    # ------------------------------------------------------------------

    def four_velocity(self) -> Array:
        """Retourne u^μ."""
        return self.kinematics.vector

    def covariant_four_velocity(self) -> Array:
        """Retourne u_μ = g_μν u^ν."""
        return self.metric @ self.kinematics.vector

    def radial_coordinate(self) -> float:
        return self.position.r

    def is_radially_infalling(self) -> bool:
        """u^r < 0."""
        return self.kinematics.ur < 0.0


def kerr_metric(mass: float, spin: float, r: float, theta: float) -> Array:
    """
    Métrique de Kerr covariante en coordonnées de Boyer-Lindquist.
    Signature (-,+,+,+). Ordre : (t, r, θ, φ).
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
        or not (0.0 <= theta <= np.pi)
    ):
        raise ValueError("Paramètres de métrique de Kerr invalides.")

    sin_th = np.sin(theta)
    cos_th = np.cos(theta)

    sigma = r**2 + spin**2 * cos_th**2
    delta = r**2 - 2.0 * mass * r + spin**2

    if abs(sigma) <= 1e-14:
        raise ValueError("Singularité de coordonnées ou de courbure (Σ ≈ 0).")

    metric = np.zeros((4, 4), dtype=float)

    metric[0, 0] = -(1.0 - 2.0 * mass * r / sigma)
    metric[1, 1] = sigma / delta if abs(delta) > 1e-14 else np.inf
    metric[2, 2] = sigma
    metric[3, 3] = (
        (r**2 + spin**2 + 2.0 * mass * r * spin**2 * sin_th**2 / sigma) * sin_th**2
    )
    metric[0, 3] = metric[3, 0] = -2.0 * mass * r * spin * sin_th**2 / sigma

    if not np.all(np.isfinite(metric)):
        raise ValueError(
            "La métrique BL n'est pas finie à cette position "
            "(proximité de l'horizon ou singularité de coordonnées)."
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
    """Tests élémentaires de cohérence."""
    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    metric = kerr_metric(mass=mass, spin=spin, r=radius, theta=theta)
    assert metric.shape == (4, 4)
    assert np.allclose(metric, metric.T)

    # Schwarzschild : g_tt = -(1 - 2M/r)
    expected_gtt = -(1.0 - 2.0 * mass / radius)
    assert np.isclose(metric[0, 0], expected_gtt)

    # Observateur statique Schwarzschild
    ut = 1.0 / np.sqrt(1.0 - 2.0 * mass / radius)
    position = ProbePosition(t=0.0, r=radius, theta=theta, phi=0.0)
    kinematics = ProbeKinematics(components=(ut, 0.0, 0.0, 0.0))

    probe = create_probe_A(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert probe.validate_timelike()
    assert probe.is_outside_outer_horizon()
    assert probe.is_outside_stationary_limit()
    assert not probe.is_radially_infalling()

    # Quadrivitesse volontairement incorrecte
    invalid = create_probe_A(
        position=position,
        kinematics=ProbeKinematics(components=(1.0, 0.0, 0.0, 0.0)),
        mass_parameter=mass,
        spin_parameter=spin,
    )
    try:
        invalid.validate_timelike()
        raise AssertionError("Une quadrivitesse non normalisée aurait dû être rejetée.")
    except ValueError:
        pass

    # Singularité de coordonnées sur l'horizon
    try:
        kerr_metric(mass=1.0, spin=0.0, r=2.0, theta=np.pi / 2.0)
        raise AssertionError("La singularité de coordonnées BL aurait dû être signalée.")
    except ValueError:
        pass

    print("probe_A.py : self-test terminé avec succès.")


if __name__ == "__main__":
    self_test()
