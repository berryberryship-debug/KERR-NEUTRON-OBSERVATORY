
"""
KERR_NEUTRON_OBSERVATORY
src/kno/probes/probe_A.py

Sonde A : observateur stationnaire dans la géométrie de Kerr.

Responsabilités :
    - représenter la position en coordonnées de Boyer-Lindquist ;
    - représenter la quadrivitesse contravariante ;
    - évaluer et valider la métrique covariante ;
    - contrôler la normalisation temporelle ;
    - vérifier la position par rapport à l'horizon et à l'ergosurface ;
    - construire un observateur stationnaire à coordonnées spatiales fixes ;
    - fournir les composantes covariantes de la quadrivitesse.

Convention :
    signature métrique (-,+,+,+)
    coordonnées x^mu = (t,r,theta,phi)
    unités géométriques G = c = 1
    g_mu_nu u^mu u^nu = -1

Important :
    Un observateur stationnaire à r, theta et phi constants
    n'est possible que lorsque g_tt < 0.

    Cet observateur est généralement accéléré :
    il ne suit pas une géodésique.

    La métrique de Boyer-Lindquist est singulière à l'horizon
    dans ces coordonnées.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
MetricFunction = Callable[[float, float, float], FloatArray]


class ProbeAError(ValueError):
    """Erreur de cohérence géométrique de la sonde A."""


# ============================================================
# VALIDATION DES PARAMÈTRES
# ============================================================

def _validate_mass_spin(
    mass: float,
    spin: float,
) -> tuple[float, float]:

    try:
        mass = float(mass)
        spin = float(spin)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeAError(
            "Les paramètres mass et spin doivent être numériques."
        ) from exc

    if not np.isfinite(mass) or mass <= 0.0:
        raise ProbeAError(
            "mass_parameter doit être strictement positif et fini."
        )

    if not np.isfinite(spin):
        raise ProbeAError(
            "spin_parameter doit être fini."
        )

    if abs(spin) > mass:
        raise ProbeAError(
            "Le paramètre de spin doit satisfaire |a| <= M."
        )

    return mass, spin


def _validate_tolerance(tolerance: float) -> float:

    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeAError(
            "La tolérance doit être numérique."
        ) from exc

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ProbeAError(
            "La tolérance doit être strictement positive et finie."
        )

    return tolerance


def _validate_metric_tensor(metric: FloatArray) -> FloatArray:
    """Valide une métrique covariante 4x4."""

    try:
        metric = np.asarray(metric, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ProbeAError(
            "La métrique doit être convertible en tableau numérique."
        ) from exc

    if metric.shape != (4, 4):
        raise ProbeAError(
            "La métrique doit avoir exactement la forme (4,4)."
        )

    if not np.all(np.isfinite(metric)):
        raise ProbeAError(
            "La métrique contient une valeur non finie."
        )

    if not np.allclose(
        metric,
        metric.T,
        atol=1e-12,
        rtol=1e-12,
    ):
        raise ProbeAError(
            "La métrique covariante doit être symétrique."
        )

    return np.array(metric, dtype=np.float64, copy=True)


# ============================================================
# POSITION
# ============================================================

@dataclass(frozen=True)
class ProbeAPosition:
    """Position de A en coordonnées de Boyer-Lindquist."""

    t: float
    r: float
    theta: float
    phi: float

    def __post_init__(self) -> None:

        try:
            values = np.asarray(
                [self.t, self.r, self.theta, self.phi],
                dtype=np.float64,
            )
        except (TypeError, ValueError) as exc:
            raise ProbeAError(
                "Les coordonnées doivent être numériques."
            ) from exc

        if values.shape != (4,) or not np.all(np.isfinite(values)):
            raise ProbeAError(
                "La position contient une valeur non finie ou invalide."
            )

        t, r, theta, phi = map(float, values)

        if r <= 0.0:
            raise ProbeAError(
                "Le rayon r doit être strictement positif."
            )

        if not 0.0 <= theta <= np.pi:
            raise ProbeAError(
                "theta doit appartenir à [0, pi]."
            )

        object.__setattr__(self, "t", t)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "phi", phi)

    def as_array(self) -> FloatArray:
        return np.array(
            [self.t, self.r, self.theta, self.phi],
            dtype=np.float64,
        )


# ============================================================
# QUADRIVITESSE
# ============================================================

@dataclass(frozen=True)
class ProbeAKinematics:
    """
    Quadrivitesse contravariante de A.

    components = (u^t, u^r, u^theta, u^phi)
    """

    components: Tuple[float, float, float, float]

    def __post_init__(self) -> None:

        try:
            values = np.asarray(
                self.components,
                dtype=np.float64,
            )
        except (TypeError, ValueError) as exc:
            raise ProbeAError(
                "La quadrivitesse doit être numérique."
            ) from exc

        if values.shape != (4,):
            raise ProbeAError(
                "La quadrivitesse doit comporter quatre composantes."
            )

        if not np.all(np.isfinite(values)):
            raise ProbeAError(
                "La quadrivitesse contient une valeur non finie."
            )

        object.__setattr__(
            self,
            "components",
            tuple(float(value) for value in values),
        )

    @property
    def vector(self) -> FloatArray:
        return np.asarray(
            self.components,
            dtype=np.float64,
        )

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


# ============================================================
# SONDE A
# ============================================================

@dataclass(frozen=True)
class ProbeA:
    """État géométrique de la sonde A."""

    position: ProbeAPosition
    kinematics: ProbeAKinematics
    mass_parameter: float
    spin_parameter: float
    metric_function: Optional[MetricFunction] = None
    label: str = "A"

    def __post_init__(self) -> None:

        if not isinstance(self.position, ProbeAPosition):
            raise ProbeAError(
                "position doit être une instance de ProbeAPosition."
            )

        if not isinstance(self.kinematics, ProbeAKinematics):
            raise ProbeAError(
                "kinematics doit être une instance de ProbeAKinematics."
            )

        mass, spin = _validate_mass_spin(
            self.mass_parameter,
            self.spin_parameter,
        )

        if self.metric_function is not None and not callable(
            self.metric_function
        ):
            raise ProbeAError(
                "metric_function doit être appelable."
            )

        if not isinstance(self.label, str) or not self.label.strip():
            raise ProbeAError(
                "label doit être une chaîne non vide."
            )

        object.__setattr__(self, "mass_parameter", mass)
        object.__setattr__(self, "spin_parameter", spin)
        object.__setattr__(self, "label", self.label.strip())

    # --------------------------------------------------------
    # MÉTRIQUE
    # --------------------------------------------------------

    @property
    def metric(self) -> FloatArray:
        """
        Retourne la métrique covariante au point occupé.

        Le callback conserve l'interface historique :
            metric_function(r, theta, phi)
        """

        if self.metric_function is None:

            metric = kerr_metric(
                mass=self.mass_parameter,
                spin=self.spin_parameter,
                r=self.position.r,
                theta=self.position.theta,
            )

        else:

            try:
                metric = self.metric_function(
                    self.position.r,
                    self.position.theta,
                    self.position.phi,
                )
            except Exception as exc:
                raise ProbeAError(
                    "Échec de l'évaluation de metric_function."
                ) from exc

        return _validate_metric_tensor(metric)

    @property
    def g_tt(self) -> float:
        return float(self.metric[0, 0])

    # --------------------------------------------------------
    # NORMALISATION
    # --------------------------------------------------------

    @property
    def four_velocity_norm(self) -> float:

        u = self.kinematics.vector
        g = self.metric

        return float(u @ g @ u)

    @property
    def normalization_error(self) -> float:
        return float(self.four_velocity_norm + 1.0)

    def validate_timelike(
        self,
        tolerance: float = 1e-8,
    ) -> float:
        """
        Vérifie g(u,u) = -1.

        Retourne la norme calculée.
        """

        tolerance = _validate_tolerance(tolerance)

        norm = self.four_velocity_norm

        if not np.isclose(
            norm,
            -1.0,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ProbeAError(
                "Quadrivitesse non normalisée : "
                f"g(u,u) = {norm:.15g}, attendu -1."
            )

        return norm

    def validate_future_directed(self) -> bool:
        """
        Contrôle u^t > 0.

        Ce contrôle utilise le choix temporel des coordonnées
        Boyer-Lindquist dans la région extérieure considérée.
        """

        if self.kinematics.ut <= 0.0:
            raise ProbeAError(
                "La quadrivitesse n'est pas orientée vers le futur "
                "dans les coordonnées choisies."
            )

        return True

    # --------------------------------------------------------
    # HORIZON ET ERGOSURFACE
    # --------------------------------------------------------

    @property
    def outer_horizon_radius(self) -> float:

        mass = self.mass_parameter
        spin = self.spin_parameter

        return float(
            mass + np.sqrt(mass**2 - spin**2)
        )

    @property
    def stationary_limit_radius(self) -> float:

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

    def is_outside_outer_horizon(self) -> bool:
        return bool(
            self.position.r > self.outer_horizon_radius
        )

    def is_outside_stationary_limit(self) -> bool:
        return bool(
            self.position.r > self.stationary_limit_radius
        )

    def is_inside_ergoregion(self) -> bool:

        return bool(
            self.is_outside_outer_horizon()
            and not self.is_outside_stationary_limit()
        )

    def validate_stationary_location(self) -> bool:
        """
        Vérifie qu'un observateur à coordonnées spatiales fixes
        peut exister au point considéré.

        Condition nécessaire :
            g_tt < 0
        """

        if not self.is_outside_outer_horizon():
            raise ProbeAError(
                "La position doit être strictement extérieure "
                "à l'horizon."
            )

        if self.g_tt >= 0.0:
            raise ProbeAError(
                "Un observateur stationnaire à coordonnées "
                "spatiales fixes ne peut pas exister dans "
                "l'ergorégion ni sur sa limite."
            )

        return True

    # --------------------------------------------------------
    # QUADRIVECTEURS
    # --------------------------------------------------------

    def four_velocity(self) -> FloatArray:
        return self.kinematics.vector

    def covariant_four_velocity(self) -> FloatArray:
        return self.metric @ self.kinematics.vector

    def is_radially_infalling(self) -> bool:
        return bool(self.kinematics.ur < 0.0)


# ============================================================
# MÉTRIQUE DE KERR
# ============================================================

def kerr_metric(
    mass: float,
    spin: float,
    r: float,
    theta: float,
) -> FloatArray:
    """
    Métrique covariante de Kerr en coordonnées BL.

    Ordre :
        (t, r, theta, phi)

    Signature :
        (-,+,+,+)

    Unités :
        G = c = 1
    """

    mass, spin = _validate_mass_spin(mass, spin)

    try:
        r = float(r)
        theta = float(theta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbeAError(
            "r et theta doivent être numériques."
        ) from exc

    if not np.isfinite(r) or r <= 0.0:
        raise ProbeAError(
            "r doit être strictement positif et fini."
        )

    if not np.isfinite(theta) or not 0.0 <= theta <= np.pi:
        raise ProbeAError(
            "theta doit appartenir à [0, pi]."
        )

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    sin2 = sin_theta**2
    cos2 = cos_theta**2

    sigma = r**2 + spin**2 * cos2
    delta = r**2 - 2.0 * mass * r + spin**2

    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ProbeAError(
            "Sigma doit être strictement positive et finie."
        )

    scale = max(
        1.0,
        r**2,
        mass**2,
        spin**2,
    )

    if abs(delta) <= 1e-14 * scale:
        raise ProbeAError(
            "La métrique BL est singulière à cette coordonnée "
            "radiale : Delta est nul ou trop proche de zéro."
        )

    metric = np.zeros((4, 4), dtype=np.float64)

    metric[0, 0] = -(
        1.0 - 2.0 * mass * r / sigma
    )

    metric[1, 1] = sigma / delta

    metric[2, 2] = sigma

    metric[3, 3] = sin2 * (
        r**2
        + spin**2
        + 2.0 * mass * r * spin**2 * sin2 / sigma
    )

    metric[0, 3] = (
        -2.0 * mass * r * spin * sin2 / sigma
    )

    metric[3, 0] = metric[0, 3]

    return _validate_metric_tensor(metric)


# ============================================================
# CONSTRUCTEURS
# ============================================================

def create_probe_A(
    position: ProbeAPosition,
    kinematics: ProbeAKinematics,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
) -> ProbeA:
    """Construit une sonde A à partir d'un état fourni."""

    return ProbeA(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass_parameter,
        spin_parameter=spin_parameter,
        metric_function=metric_function,
        label="A",
    )


def create_stationary_probe_A(
    position: ProbeAPosition,
    mass_parameter: float,
    spin_parameter: float,
    metric_function: Optional[MetricFunction] = None,
    label: str = "A",
) -> ProbeA:
    """
    Construit un observateur stationnaire à r, theta et phi fixes.

    La quadrivitesse est :
        u^mu = (1/sqrt(-g_tt), 0, 0, 0)

    Cette construction est possible uniquement lorsque g_tt < 0.
    """

    mass, spin = _validate_mass_spin(
        mass_parameter,
        spin_parameter,
    )

    if metric_function is None:

        metric = kerr_metric(
            mass=mass,
            spin=spin,
            r=position.r,
            theta=position.theta,
        )

    else:

        if not callable(metric_function):
            raise ProbeAError(
                "metric_function doit être appelable."
            )

        try:
            metric = metric_function(
                position.r,
                position.theta,
                position.phi,
            )
        except Exception as exc:
            raise ProbeAError(
                "Impossible d'évaluer la métrique."
            ) from exc

        metric = _validate_metric_tensor(metric)

    g_tt = float(metric[0, 0])

    if g_tt >= 0.0:
        raise ProbeAError(
            "Impossible de construire un observateur stationnaire : "
            "g_tt doit être strictement négatif."
        )

    ut = 1.0 / np.sqrt(-g_tt)

    if not np.isfinite(ut):
        raise ProbeAError(
            "La composante u^t calculée n'est pas finie."
        )

    kinematics = ProbeAKinematics(
        components=(ut, 0.0, 0.0, 0.0)
    )

    probe = ProbeA(
        position=position,
        kinematics=kinematics,
        mass_parameter=mass,
        spin_parameter=spin,
        metric_function=metric_function,
        label=label,
    )

    probe.validate_stationary_location()
    probe.validate_timelike()
    probe.validate_future_directed()

    return probe


# ============================================================
# TESTS INTERNES
# ============================================================

def run_self_tests() -> None:
    """Tests analytiques et contrôles de cohérence de la sonde A."""

    mass = 1.0
    spin = 0.0
    radius = 10.0
    theta = np.pi / 2.0

    position = ProbeAPosition(
        t=0.0,
        r=radius,
        theta=theta,
        phi=0.0,
    )

    # --------------------------------------------------------
    # 1. Métrique de Schwarzschild
    # --------------------------------------------------------

    metric = kerr_metric(
        mass=mass,
        spin=spin,
        r=radius,
        theta=theta,
    )

    expected_gtt = -(1.0 - 2.0 * mass / radius)

    assert np.isclose(
        metric[0, 0],
        expected_gtt,
        atol=1e-14,
        rtol=0.0,
    )

    assert np.allclose(
        metric,
        metric.T,
        atol=1e-14,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 2. Observateur stationnaire
    # --------------------------------------------------------

    probe = create_stationary_probe_A(
        position=position,
        mass_parameter=mass,
        spin_parameter=spin,
    )

    expected_ut = 1.0 / np.sqrt(
        1.0 - 2.0 * mass / radius
    )

    assert np.isclose(
        probe.kinematics.ut,
        expected_ut,
        atol=1e-14,
        rtol=0.0,
    )

    assert np.isclose(
        probe.validate_timelike(),
        -1.0,
        atol=1e-12,
        rtol=0.0,
    )

    assert probe.validate_future_directed()

    assert probe.is_outside_outer_horizon()
    assert probe.is_outside_stationary_limit()
    assert not probe.is_inside_ergoregion()

    assert probe.kinematics.ur == 0.0
    assert probe.kinematics.utheta == 0.0
    assert probe.kinematics.uphi == 0.0

    # --------------------------------------------------------
    # 3. Quadrivitesse covariante
    # --------------------------------------------------------

    covariant = probe.covariant_four_velocity()

    assert covariant.shape == (4,)
    assert np.all(np.isfinite(covariant))

    assert np.isclose(
        covariant[0],
        -expected_ut * (1.0 - 2.0 * mass / radius),
        atol=1e-13,
        rtol=0.0,
    )

    # --------------------------------------------------------
    # 4. Sonde fournie manuellement
    # --------------------------------------------------------

    manual_probe = create_probe_A(
        position=position,
        kinematics=ProbeAKinematics(
            components=(expected_ut, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    assert np.isclose(
        manual_probe.four_velocity_norm,
        -1.0,
        atol=1e-12,
        rtol=0.0,
    )

    assert not manual_probe.is_radially_infalling()

    # --------------------------------------------------------
    # 5. Métrique de Kerr en rotation
    # --------------------------------------------------------

    rotating_metric = kerr_metric(
        mass=1.0,
        spin=0.5,
        r=8.0,
        theta=np.pi / 2.0,
    )

    assert rotating_metric[0, 3] != 0.0
    assert rotating_metric[3, 0] == rotating_metric[0, 3]

    # --------------------------------------------------------
    # 6. Rejet d'une quadrivitesse non normalisée
    # --------------------------------------------------------

    invalid_probe = create_probe_A(
        position=position,
        kinematics=ProbeAKinematics(
            components=(1.0, 0.0, 0.0, 0.0)
        ),
        mass_parameter=mass,
        spin_parameter=spin,
    )

    try:
        invalid_probe.validate_timelike()
    except ProbeAError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )

    # --------------------------------------------------------
    # 7. Rejet dans l'ergorégion
    # --------------------------------------------------------

    ergoregion_position = ProbeAPosition(
        t=0.0,
        r=1.5,
        theta=np.pi / 2.0,
        phi=0.0,
    )

    try:
        create_stationary_probe_A(
            position=ergoregion_position,
            mass_parameter=1.0,
            spin_parameter=0.9,
        )
    except ProbeAError:
        pass
    else:
        raise AssertionError(
            "Un observateur stationnaire ne doit pas être "
            "construit dans l'ergorégion."
        )

    # --------------------------------------------------------
    # 8. Rejet d'une position sur l'horizon de Schwarzschild
    # --------------------------------------------------------

    try:
        kerr_metric(
            mass=1.0,
            spin=0.0,
            r=2.0,
            theta=np.pi / 2.0,
        )
    except ProbeAError:
        pass
    else:
        raise AssertionError(
            "La métrique BL aurait dû rejeter le point horizon."
        )

    print("probe_A.py : tous les tests internes sont réussis.")


if __name__ == "__main__":
    run_self_tests()
