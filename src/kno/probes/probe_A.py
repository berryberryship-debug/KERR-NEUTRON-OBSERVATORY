"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/probe_A.py

Définition de la sonde A.

Responsabilités :
    - représenter la position de A en coordonnées de Boyer-Lindquist ;
    - stocker sa quadrivitesse contravariante ;
    - évaluer la métrique au point occupé ;
    - vérifier la normalisation temporelle ;
    - fournir les contrôles géométriques élémentaires ;
    - servir de base pour un rôle émetteur / récepteur / réfléchissant.

Convention :
    signature métrique (-, +, +, +)
    coordonnées x^μ = (t, r, θ, φ)
    unités géométriques G = c = 1
    g_μν u^μ u^ν = -1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
MetricFunction = Callable[[float, float, float], FloatArray]


class ProbeAError(ValueError):
    """Erreur de cohérence de la sonde A."""


@dataclass(frozen=True)
class ProbeAPosition:
    """Position de A en coordonnées de Boyer-Lindquist."""

    t: float
    r: float
    theta: float
    phi: float

    def __post_init__(self) -> None:
        values = np.asarray([self.t, self.r, self.theta, self.phi], dtype=float)

        if not np.all(np.isfinite(values)):
            raise ProbeAError("La position contient une valeur non finie.")
        if self.r <= 0.0:
            raise ProbeAError("r doit être strictement positif.")
        if not (0.0 <= self.theta <= np.pi):
            raise ProbeAError("theta doit appartenir à [0, π].")

        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "r", float(self.r))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "phi", float(self.phi))

    def as_array(self) -> FloatArray:
        return np.array([self.t, self.r, self.theta, self.phi], dtype=float)


@dataclass(frozen=True)
class ProbeAKinematics:
    """
    Quadrivitesse de A.

    components = (u^t, u^r, u^θ, u^φ)
    """

    components: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.components, dtype=float)

        if values.shape != (4,):
            raise ProbeAError("La quadrivitesse doit comporter quatre composantes.")
        if not np.all(np.isfinite(values)):
            raise ProbeAError("La quadrivitesse contient une valeur non finie.")

        object.__setattr__(
            self,
            "components",
            tuple(float(v) for v in values),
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


@dataclass(frozen=True)
class ProbeA:
    """Sonde A."""

    position: ProbeAPosition
    kinematics: ProbeAKinematics
    mass_parameter: float
    spin_parameter: float
    metric_function: Optional[MetricFunction] = None
    label: str = "A"

    def __post_init__(self) -> None:
        mass = float(self.mass_parameter)
        spin = float(self.spin_parameter)

        if not np.isfinite(mass) or mass <= 0.0:
            raise ProbeAError("mass_parameter doit être strictement positif.")
        if not np.isfinite(spin):
            raise ProbeAError("spin_parameter doit être fini.")
        if abs(spin) > mass:
            raise ProbeAError("Le paramètre de spin doit satisfaire |a| ≤ M.")
        if not self.label:
            raise ProbeAError("label ne peut pas être vide.")

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)

    @property
    def metric(self) -> FloatArray:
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
            raise ProbeAError("La métrique doit avoir la forme (4, 4).")
        if not np.all(np.isfinite(metric)):
            raise ProbeAError("La métrique contient une valeur non finie.")
        if not np.allclose(metric, metric.T, atol=1e-10):
            raise ProbeAError("La métrique doit être symétrique.")

        return metric

    @property
    def four_velocity_norm(self) -> float:
        u = self.kinematics.vector
        return float(u @ self.metric @ u)

    def validate_timelike(self, tolerance: float = 1e-8) -> float:
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ProbeAError("tolerance doit être positive et finie.")

        norm = self.four_velocity_norm
        if not np.isclose(norm, -1.0, atol=tolerance, rtol=0.0):
            raise ProbeAError(
                f"Quadrivitesse non normalisée : g(u,u) = {norm:.12g}, attendu -1."
            )
        return norm

    def is_outside_outer_horizon(self) -> bool:
        disc = self.mass_parameter**2 - self.spin_parameter**2
        if disc < 0.0:
            return False
        r_plus = self.mass_parameter + np.sqrt(disc)
        return self.position.r > r_plus

    def is_outside_stationary_limit(self) -> bool:
        m = self.mass_parameter
        a = self.spin_parameter
        theta = self.position.theta
        r_ergo = m + np.sqrt(m**2 - a**2 * np.cos(theta) ** 2)
        return self.position.r > r_ergo

    def four_velocity(self) -> FloatArray:
        return self.kinematics.vector

    def covariant_four_velocity(self) -> FloatArray:
        return self.metric @ self.kinematics.vector

    def is_radially_infalling(self) -> bool:
        return self.kinematics.ur < 0.0


def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> FloatArray:
    """Métrique de Kerr covariante en coordonnées de Boyer-Lindquist."""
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
        raise ProbeAError("Paramètres de métrique de Kerr invalides.")

    sin_th = np.sin(theta)
    cos_th = np.cos(theta)

    sigma = r**2 + spin**2 * cos_th**2
    delta = r**2 - 2.0 * mass * r + spin**2

    if abs(sigma) <= 1e-14:
        raise ProbeAError("Singularité de coordonnées ou de courbure (Σ ≈ 0).")
    if abs(delta) <= 1e-14:
        raise ProbeAError("La métrique BL est singulière à cette coordonnée radiale.")

    metric = np.zeros((4, 4), dtype=float)
    metric[0, 0] = -(1.0 - 2.0 * mass * r / sigma)
    metric[1, 1] = sigma / delta
    metric[2, 2] = sigma
    metric[3, 3] = (
        (r**2 + spin**2 + 2.0 * mass * r * spin**2 * sin_th**2 / sigma) * sin_th**2
    )
    metric[0, 3] = metric[3, 0] = -2.0 * mass * r * spin * sin_th**2 / sigma

    if not np.all(np.isfinite(metric)):
        raise ProbeAError("La métrique calculée contient une valeur non finie.")
    return metric


def create_probe_A(
    position: ProbeAPosition,
    kinematics: ProbeAKinematics,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
) -> ProbeA:
    return ProbeA(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        metric_function=metric_function,
        label="A",
    )


def run_self_tests() -> None:
    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    ut = 1.0 / np.sqrt(1.0 - 2.0 * mass / radius)
    position = ProbeAPosition(t=0.0, r=radius, theta=theta, phi=0.0)
    kinematics = ProbeAKinematics(components=(ut, 0.0, 0.0, 0.0))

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

    # Rejet d'une quadrivitesse incorrecte
    invalid = create_probe_A(
        position=position,
        kinematics=ProbeAKinematics(components=(1.0, 0.0, 0.0, 0.0)),
        mass_parameter=mass,
        spin_parameter=spin,
    )
    try:
        invalid.validate_timelike()
        raise AssertionError("Une quadrivitesse non normalisée aurait dû être rejetée.")
    except ProbeAError:
        pass

    print("probe_A.py : self-tests OK")


if __name__ == "__main__":
    run_self_tests()
