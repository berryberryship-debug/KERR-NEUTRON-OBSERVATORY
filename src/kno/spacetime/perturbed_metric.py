#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
perturbed_metric.py
===================

KERR_NEUTRON_OBSERVATORY

Construction d'une métrique perturbée autour de Kerr.

Définition :
    g'_mu_nu = g^Kerr_mu_nu + h_mu_nu

La perturbation est un objet paramétrique. Elle ne représente pas
automatiquement une solution des équations d'Einstein.

Coordonnées : Boyer-Lindquist (t, r, theta, phi)
Signature : (-, +, +, +)
Unités géométriques : G = c = 1

Le module ne calcule pas les géodésiques, le tenseur de Riemann
ou les équations de champ.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .kerr_metric import KerrMetric, KerrParameters


METRIC_DIMENSION = 4
SYMMETRY_ATOL = 1e-12


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_coordinates(r: float, theta: float) -> None:
    """Valide les coordonnées de Boyer-Lindquist utilisées ici."""
    if not math.isfinite(r) or not math.isfinite(theta):
        raise ValueError("r et theta doivent être finis.")

    if r <= 0.0:
        raise ValueError("r doit être strictement positif.")

    if not 0.0 <= theta <= math.pi:
        raise ValueError("theta doit appartenir à [0, pi].")


def validate_perturbation(
    perturbation: np.ndarray,
    *,
    atol: float = SYMMETRY_ATOL,
) -> np.ndarray:
    """
    Valide une matrice h_mu_nu : forme 4x4, finitude et symétrie.

    Retourne une copie indépendante.
    """
    if not math.isfinite(atol) or atol < 0.0:
        raise ValueError("atol doit être fini et positif ou nul.")

    try:
        h = np.asarray(perturbation, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "La perturbation doit être convertible en matrice numérique."
        ) from exc

    if h.shape != (METRIC_DIMENSION, METRIC_DIMENSION):
        raise ValueError("La perturbation doit avoir la forme (4, 4).")

    if not np.all(np.isfinite(h)):
        raise ValueError("La perturbation contient des valeurs non finies.")

    if not np.allclose(h, h.T, atol=atol, rtol=0.0):
        raise ValueError("La perturbation doit être symétrique.")

    return np.array(h, dtype=float, copy=True)


def zero_perturbation() -> np.ndarray:
    """Retourne la matrice nulle 4x4."""
    return np.zeros((4, 4), dtype=float)


def _validate_metric_matrix(g: np.ndarray) -> np.ndarray:
    """Valide une matrice métrique covariante."""
    matrix = np.asarray(g, dtype=float)

    if matrix.shape != (4, 4):
        raise ValueError("La métrique doit avoir la forme (4, 4).")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("La métrique contient des valeurs non finies.")

    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0.0):
        raise ValueError("La métrique doit être symétrique.")

    return matrix


# ---------------------------------------------------------------------------
# Modèle paramétrique de perturbation
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PerturbationModel:
    """
    Perturbation diagonale paramétrique.

    Profil sans dimension :
        f = epsilon * (M/r)**power * angular_profile(theta)

    Composantes :
        h_tt       = f
        h_rr       = f * radial_factor
        h_thetaθ   = f * angular_factor * M**2
        h_phi phi  = f * azimuthal_factor * M**2

    Les facteurs M**2 rétablissent la cohérence dimensionnelle
    des composantes angulaires en coordonnées de Boyer-Lindquist.

    Ce modèle est une prescription mathématique, pas une solution
    physique déduite d'une théorie de gravité modifiée.
    """

    epsilon: float = 0.0
    power: int = 2
    radial_factor: float = 1.0
    angular_factor: float = 1.0
    azimuthal_factor: float = 1.0
    angular_mode: str = "constant"

    def __post_init__(self) -> None:
        if not math.isfinite(self.epsilon):
            raise ValueError("epsilon doit être fini.")

        if (
            isinstance(self.power, bool)
            or not isinstance(self.power, (int, np.integer))
            or self.power < 0
        ):
            raise ValueError("power doit être un entier >= 0.")

        for name, value in (
            ("radial_factor", self.radial_factor),
            ("angular_factor", self.angular_factor),
            ("azimuthal_factor", self.azimuthal_factor),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} doit être fini.")

        if self.angular_mode not in {"constant", "cos2", "sin2"}:
            raise ValueError(
                "angular_mode doit être 'constant', 'cos2' ou 'sin2'."
            )

    def angular_profile(self, theta: float) -> float:
        """Retourne le profil angulaire."""
        if not math.isfinite(theta):
            raise ValueError("theta doit être fini.")

        if self.angular_mode == "constant":
            return 1.0
        if self.angular_mode == "cos2":
            return math.cos(theta) ** 2
        if self.angular_mode == "sin2":
            return math.sin(theta) ** 2

        raise RuntimeError("Mode angulaire invalide.")

    def radial_profile(
        self,
        r: float,
        params: KerrParameters,
    ) -> float:
        """Retourne (M/r)**power."""
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError("r doit être fini et strictement positif.")

        return (params.M / r) ** self.power

    def scalar_profile(
        self,
        r: float,
        theta: float,
        params: KerrParameters,
    ) -> float:
        """Construit le profil scalaire sans dimension."""
        _validate_coordinates(r, theta)

        return (
            self.epsilon
            * self.radial_profile(r, params)
            * self.angular_profile(theta)
        )

    def tensor(
        self,
        r: float,
        theta: float,
        params: KerrParameters,
    ) -> np.ndarray:
        """Construit le tenseur symétrique h_mu_nu."""
        f = self.scalar_profile(r, theta, params)
        m2 = params.M ** 2

        h = np.zeros((4, 4), dtype=float)
        h[0, 0] = f
        h[1, 1] = f * self.radial_factor
        h[2, 2] = f * self.angular_factor * m2
        h[3, 3] = f * self.azimuthal_factor * m2

        return validate_perturbation(h)


# ---------------------------------------------------------------------------
# Construction de la métrique perturbée
# ---------------------------------------------------------------------------

def perturbed_metric(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Retourne g'_mu_nu = g^Kerr_mu_nu + h_mu_nu.
    """
    _validate_coordinates(r, theta)

    if not isinstance(kerr, KerrMetric):
        raise TypeError("kerr doit être une instance de KerrMetric.")

    g = _validate_metric_matrix(kerr.covariant(r, theta))
    h = (
        zero_perturbation()
        if perturbation is None
        else validate_perturbation(perturbation)
    )

    return _validate_metric_matrix(g + h)


def metric_from_model(
    r: float,
    theta: float,
    kerr: KerrMetric,
    model: PerturbationModel,
) -> np.ndarray:
    """Construit g' à partir d'un modèle paramétrique."""
    if not isinstance(model, PerturbationModel):
        raise TypeError("model doit être un PerturbationModel.")

    h = model.tensor(r, theta, kerr.params)
    return perturbed_metric(r, theta, kerr, h)


def perturbation_tensor(
    r: float,
    theta: float,
    kerr: KerrMetric,
    model: PerturbationModel,
) -> np.ndarray:
    """Retourne uniquement h_mu_nu."""
    if not isinstance(model, PerturbationModel):
        raise TypeError("model doit être un PerturbationModel.")

    return model.tensor(r, theta, kerr.params)


# ---------------------------------------------------------------------------
# Inversion et contrôles numériques
# ---------------------------------------------------------------------------

def inverse_perturbed_metric(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
) -> np.ndarray:
    """Calcule l'inverse numérique de la métrique perturbée."""
    g = perturbed_metric(r, theta, kerr, perturbation)

    singular_values = np.linalg.svd(g, compute_uv=False)

    if (
        not np.all(np.isfinite(singular_values))
        or singular_values[-1]
        <= np.finfo(float).eps * singular_values[0] * 16.0
    ):
        raise np.linalg.LinAlgError(
            "La métrique perturbée est numériquement singulière."
        )

    return np.linalg.inv(g)


def verify_perturbation_symmetry(
    perturbation: np.ndarray,
    *,
    atol: float = SYMMETRY_ATOL,
) -> bool:
    """Vérifie la symétrie de h_mu_nu."""
    validate_perturbation(perturbation, atol=atol)
    return True


def verify_zero_limit(
    r: float,
    theta: float,
    kerr: KerrMetric,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> bool:
    """Vérifie que h=0 redonne la métrique de Kerr."""
    g = _validate_metric_matrix(kerr.covariant(r, theta))
    g0 = perturbed_metric(r, theta, kerr, zero_perturbation())

    return bool(np.allclose(g0, g, atol=atol, rtol=rtol))


def verify_inverse(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """Vérifie g'_mu_alpha g'^alpha_nu = delta_mu_nu."""
    g = perturbed_metric(r, theta, kerr, perturbation)
    g_inv = inverse_perturbed_metric(r, theta, kerr, perturbation)

    return bool(
        np.allclose(
            g @ g_inv,
            np.eye(4),
            atol=atol,
            rtol=rtol,
        )
    )


def verify_lorentzian_signature(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
) -> bool:
    """
    Vérifie ponctuellement la signature (-,+,+,+).

    Le contrôle utilise les valeurs propres de la matrice symétrique.
    Il s'agit d'un diagnostic numérique local, pas d'une preuve
    de signature sur tout le domaine de l'espace-temps.
    """
    g = perturbed_metric(r, theta, kerr, perturbation)
    eigenvalues = np.linalg.eigvalsh(g)

    scale = float(np.max(np.abs(eigenvalues)))
    tolerance = 64.0 * np.finfo(float).eps * scale

    negative = np.count_nonzero(eigenvalues < -tolerance)
    positive = np.count_nonzero(eigenvalues > tolerance)

    return bool(negative == 1 and positive == 3)


# ---------------------------------------------------------------------------
# Interface objet
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PerturbedKerrMetric:
    """
    Interface objet pour une métrique de Kerr perturbée.

    Choix possible :
        - aucune perturbation ;
        - un PerturbationModel ;
        - une matrice fixe h_mu_nu.
    """

    kerr: KerrMetric
    model: PerturbationModel | None = None
    fixed_perturbation: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kerr, KerrMetric):
            raise TypeError("kerr doit être une instance de KerrMetric.")

        if self.model is not None and self.fixed_perturbation is not None:
            raise ValueError(
                "Choisir model ou fixed_perturbation, pas les deux."
            )

        if self.model is not None and not isinstance(
            self.model, PerturbationModel
        ):
            raise TypeError("model doit être un PerturbationModel.")

        if self.fixed_perturbation is not None:
            h = validate_perturbation(self.fixed_perturbation)
            h.setflags(write=False)
            object.__setattr__(self, "fixed_perturbation", h)

    def perturbation(self, r: float, theta: float) -> np.ndarray:
        """Retourne h_mu_nu au point demandé."""
        _validate_coordinates(r, theta)

        if self.model is not None:
            return self.model.tensor(r, theta, self.kerr.params)

        if self.fixed_perturbation is not None:
            return np.array(self.fixed_perturbation, copy=True)

        return zero_perturbation()

    def covariant(self, r: float, theta: float) -> np.ndarray:
        """Retourne g'_mu_nu."""
        return perturbed_metric(
            r,
            theta,
            self.kerr,
            self.perturbation(r, theta),
        )

    def contravariant(self, r: float, theta: float) -> np.ndarray:
        """Retourne g'^mu_nu."""
        return inverse_perturbed_metric(
            r,
            theta,
            self.kerr,
            self.perturbation(r, theta),
        )

    def determinant(self, r: float, theta: float) -> float:
        """Retourne det(g')."""
        sign, log_abs_det = np.linalg.slogdet(self.covariant(r, theta))

        if sign == 0 or not math.isfinite(float(log_abs_det)):
            raise np.linalg.LinAlgError(
                "Déterminant de la métrique perturbée invalide."
            )

        return float(sign * math.exp(log_abs_det))


# ---------------------------------------------------------------------------
# Auto-test minimal
# ---------------------------------------------------------------------------

def _self_test() -> None:
    kerr = KerrMetric(KerrParameters(M=1.0, a=0.5))
    r = 10.0
    theta = math.pi / 3.0

    # 1. Limite sans perturbation
    assert verify_zero_limit(r, theta, kerr)

    # 2. Perturbation fixe symétrique
    h = np.zeros((4, 4), dtype=float)
    h[0, 0] = 1e-4
    h[1, 1] = 2e-4
    h[2, 2] = 3e-4
    h[3, 3] = 4e-4

    assert verify_perturbation_symmetry(h)

    g_pert = perturbed_metric(r, theta, kerr, h)
    g_kerr = kerr.covariant(r, theta)

    assert np.allclose(g_pert, g_kerr + h, atol=1e-14, rtol=0.0)
    assert verify_inverse(r, theta, kerr, h)
    assert verify_lorentzian_signature(r, theta, kerr, h)

    # 3. Modèle paramétrique nul
    model_zero = PerturbationModel(epsilon=0.0)
    assert np.allclose(
        model_zero.tensor(r, theta, kerr.params),
        np.zeros((4, 4)),
        atol=1e-15,
        rtol=0.0,
    )

    # 4. Modèle paramétrique non nul
    model = PerturbationModel(
        epsilon=1e-4,
        power=2,
        angular_mode="cos2",
    )

    h_model = model.tensor(r, theta, kerr.params)
    assert h_model.shape == (4, 4)
    assert np.all(np.isfinite(h_model))
    assert np.allclose(h_model, h_model.T, atol=1e-15, rtol=0.0)

    metric_model = metric_from_model(r, theta, kerr, model)
    assert np.allclose(
        metric_model,
        g_kerr + h_model,
        atol=1e-14,
        rtol=0.0,
    )

    assert verify_inverse(r, theta, kerr, h_model)
    assert verify_lorentzian_signature(r, theta, kerr, h_model)

    # 5. Interface objet
    perturbed = PerturbedKerrMetric(kerr=kerr, model=model)

    assert np.allclose(
        perturbed.covariant(r, theta),
        metric_model,
        atol=1e-14,
        rtol=0.0,
    )

    assert np.allclose(
        perturbed.contravariant(r, theta) @ metric_model,
        np.eye(4),
        atol=1e-10,
        rtol=1e-10,
    )

    print("perturbed_metric.py : self-test OK")


if __name__ == "__main__":
    _self_test()
