#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
perturbed_metric.py
===================

KERR_NEUTRON_OBSERVATORY
Module : métrique perturbée autour de Kerr

Responsabilité
--------------
Construire une métrique perturbée à partir de la métrique de Kerr :

    g^pert_mu_nu = g^Kerr_mu_nu + h_mu_nu

où h_mu_nu représente une perturbation symétrique du tenseur métrique.

Ce module NE définit PAS une théorie particulière de gravité modifiée.
La perturbation est un objet paramétrique permettant d'étudier
des déformations de la géométrie de référence.

Le module ne calcule pas :
    - le tenseur de Riemann ;
    - les géodésiques ;
    - les équations de champ ;
    - les ondes gravitationnelles ;
    - une correction physique déterminée à partir d'une théorie externe.

Convention des coordonnées
--------------------------
x^mu = (t, r, theta, phi)

Signature
---------
(-, +, +, +)

Unités
------
G = c = 1.

Convention
----------
La métrique perturbée est définie par :

    g'_mu_nu = g_mu_nu + h_mu_nu

avec :

    h_mu_nu = h_nu_mu

Une perturbation nulle redonne exactement la métrique de Kerr.

Référence
---------
Le module dépend de l'interface définie dans kerr_metric.py.
La métrique de Kerr constitue ici la géométrie de fond.

Important
---------
Une perturbation numérique arbitraire n'est pas automatiquement
une solution physiquement admissible des équations d'Einstein.

Ce module sépare donc explicitement :
    1. la géométrie de fond ;
    2. la perturbation prescrite ;
    3. la construction de la métrique résultante.

Cette séparation sera nécessaire lorsque des modèles physiques
plus spécifiques seront introduits ultérieurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .kerr_metric import (
    KerrMetric,
    KerrParameters,
)


# ---------------------------------------------------------------------------
# Types et constantes
# ---------------------------------------------------------------------------

METRIC_DIMENSION = 4
SYMMETRY_ATOL = 1e-12


# ---------------------------------------------------------------------------
# Validation des perturbations
# ---------------------------------------------------------------------------

def validate_perturbation(
    perturbation: np.ndarray,
    *,
    atol: float = SYMMETRY_ATOL,
) -> np.ndarray:
    """
    Valide et retourne une perturbation métrique 4 x 4.

    Conditions vérifiées :
        - tableau numérique ;
        - dimension (4, 4) ;
        - valeurs finies ;
        - symétrie.

    La perturbation métrique doit satisfaire :

        h_mu_nu = h_nu_mu

    La fonction retourne une copie indépendante du tableau.

    Parameters
    ----------
    perturbation:
        Matrice h_mu_nu.

    atol:
        Tolérance utilisée pour vérifier la symétrie.

    Raises
    ------
    TypeError
        Si l'objet n'est pas convertible en tableau NumPy.

    ValueError
        Si la dimension, les valeurs ou la symétrie sont invalides.
    """
    try:
        h = np.asarray(perturbation, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "La perturbation doit être convertible en tableau "
            "numérique."
        ) from exc

    if h.shape != (METRIC_DIMENSION, METRIC_DIMENSION):
        raise ValueError(
            "Une perturbation métrique doit avoir la forme (4, 4)."
        )

    if not np.all(np.isfinite(h)):
        raise ValueError(
            "La perturbation métrique contient des valeurs non finies."
        )

    if not np.allclose(
        h,
        h.T,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError(
            "La perturbation métrique doit être symétrique."
        )

    return np.array(h, dtype=float, copy=True)


def zero_perturbation() -> np.ndarray:
    """
    Retourne la perturbation nulle h_mu_nu = 0.
    """
    return np.zeros(
        (METRIC_DIMENSION, METRIC_DIMENSION),
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Modèle de perturbation paramétrique
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PerturbationModel:
    """
    Modèle simple de perturbation radiale, sans prétendre représenter
    une théorie physique particulière.

    La perturbation est diagonale dans les coordonnées de Boyer-Lindquist :

        h_tt       = epsilon * f(r, theta)
        h_rr       = epsilon * f(r, theta) * radial_factor
        h_thetaθ  = epsilon * f(r, theta) * angular_factor
        h_phi phi  = epsilon * f(r, theta) * azimuthal_factor

    Le profil radial est :

        f(r, theta)
        = (M / r)^power * angular_profile(theta)

    Le modèle est volontairement simple et paramétrique.

    Il sert à tester la robustesse numérique des modules qui suivront.
    Il ne constitue pas une correction physique dérivée des équations
    d'Einstein.

    Parameters
    ----------
    epsilon:
        Amplitude sans dimension de la perturbation.

    power:
        Puissance du profil radial.

    radial_factor:
        Facteur relatif appliqué à h_rr.

    angular_factor:
        Facteur relatif appliqué à h_theta theta.

    azimuthal_factor:
        Facteur relatif appliqué à h_phi phi.

    angular_mode:
        Mode angulaire simple :
            "constant"
            "cos2"
            "sin2"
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

        if self.power < 0:
            raise ValueError("power doit être >= 0.")

        for name, value in (
            ("radial_factor", self.radial_factor),
            ("angular_factor", self.angular_factor),
            ("azimuthal_factor", self.azimuthal_factor),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} doit être fini.")

        allowed_modes = {
            "constant",
            "cos2",
            "sin2",
        }

        if self.angular_mode not in allowed_modes:
            raise ValueError(
                f"angular_mode doit appartenir à {sorted(allowed_modes)}."
            )

    def angular_profile(self, theta: float) -> float:
        """
        Retourne le profil angulaire sélectionné.
        """
        if self.angular_mode == "constant":
            return 1.0

        if self.angular_mode == "cos2":
            return math.cos(theta) ** 2

        if self.angular_mode == "sin2":
            return math.sin(theta) ** 2

        raise RuntimeError(
            "Mode angulaire impossible après validation."
        )

    def radial_profile(
        self,
        r: float,
        params: KerrParameters,
    ) -> float:
        """
        Retourne le facteur radial :

            (M / r)^power

        avec protection contre r = 0.
        """
        if r == 0.0:
            raise ZeroDivisionError(
                "Le profil radial n'est pas défini pour r = 0."
            )

        return (params.M / r) ** self.power

    def scalar_profile(
        self,
        r: float,
        theta: float,
        params: KerrParameters,
    ) -> float:
        """
        Retourne le profil scalaire sans les facteurs de composantes.
        """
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
        """
        Construit h_mu_nu à partir du profil paramétrique.
        """
        f = self.scalar_profile(r, theta, params)

        h = np.zeros(
            (METRIC_DIMENSION, METRIC_DIMENSION),
            dtype=float,
        )

        h[0, 0] = f
        h[1, 1] = f * self.radial_factor
        h[2, 2] = f * self.angular_factor
        h[3, 3] = f * self.azimuthal_factor

        return h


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
    Retourne :

        g'_mu_nu = g^Kerr_mu_nu + h_mu_nu

    Parameters
    ----------
    r:
        Coordonnée radiale de Boyer-Lindquist.

    theta:
        Coordonnée polaire.

    kerr:
        Géométrie de Kerr de fond.

    perturbation:
        Matrice h_mu_nu. Si None, la perturbation est nulle.

    Returns
    -------
    numpy.ndarray
        Matrice covariante g'_mu_nu.
    """
    g = kerr.covariant(r, theta)

    if perturbation is None:
        h = zero_perturbation()
    else:
        h = validate_perturbation(perturbation)

    return g + h


def metric_from_model(
    r: float,
    theta: float,
    kerr: KerrMetric,
    model: PerturbationModel,
) -> np.ndarray:
    """
    Construit la métrique perturbée à partir d'un modèle paramétrique.
    """
    h = model.tensor(
        r,
        theta,
        kerr.params,
    )

    return perturbed_metric(
        r,
        theta,
        kerr,
        h,
    )


# ---------------------------------------------------------------------------
# Quantités dérivées
# ---------------------------------------------------------------------------

def perturbation_tensor(
    r: float,
    theta: float,
    kerr: KerrMetric,
    model: PerturbationModel,
) -> np.ndarray:
    """
    Retourne uniquement h_mu_nu.
    """
    return model.tensor(
        r,
        theta,
        kerr.params,
    )


def inverse_perturbed_metric(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Retourne l'inverse numérique de la métrique perturbée.

    Cette fonction utilise l'inversion matricielle numérique générale.

    Elle ne suppose donc pas que la perturbation possède une forme
    analytique particulière.
    """
    g_pert = perturbed_metric(
        r,
        theta,
        kerr,
        perturbation,
    )

    determinant = np.linalg.det(g_pert)

    if not math.isfinite(float(determinant)):
        raise ValueError(
            "Le déterminant de la métrique perturbée n'est pas fini."
        )

    if abs(determinant) < np.finfo(float).eps:
        raise np.linalg.LinAlgError(
            "La métrique perturbée est numériquement singulière."
        )

    return np.linalg.inv(g_pert)


def verify_perturbation_symmetry(
    perturbation: np.ndarray,
    *,
    atol: float = SYMMETRY_ATOL,
) -> bool:
    """
    Vérifie :

        h_mu_nu = h_nu_mu
    """
    h = validate_perturbation(
        perturbation,
        atol=atol,
    )

    return np.allclose(
        h,
        h.T,
        atol=atol,
        rtol=0.0,
    )


def verify_zero_limit(
    r: float,
    theta: float,
    kerr: KerrMetric,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> bool:
    """
    Vérifie que h = 0 redonne exactement la métrique de Kerr.
    """
    g = kerr.covariant(r, theta)

    g_pert = perturbed_metric(
        r,
        theta,
        kerr,
        zero_perturbation(),
    )

    return np.allclose(
        g_pert,
        g,
        atol=atol,
        rtol=rtol,
    )


def verify_inverse(
    r: float,
    theta: float,
    kerr: KerrMetric,
    perturbation: np.ndarray | None = None,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> bool:
    """
    Vérifie numériquement :

        g'_mu_alpha g'^alpha_nu = delta_mu_nu
    """
    g = perturbed_metric(
        r,
        theta,
        kerr,
        perturbation,
    )

    g_inv = inverse_perturbed_metric(
        r,
        theta,
        kerr,
        perturbation,
    )

    identity = g @ g_inv

    return np.allclose(
        identity,
        np.eye(METRIC_DIMENSION),
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------------------------
# Interface objet
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PerturbedKerrMetric:
    """
    Interface objet combinant une géométrie de Kerr et une perturbation.

    La perturbation peut être :
        - nulle ;
        - une matrice h_mu_nu fixe ;
        - générée par un PerturbationModel.
    """

    kerr: KerrMetric
    model: PerturbationModel | None = None
    fixed_perturbation: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (
            self.model is not None
            and self.fixed_perturbation is not None
        ):
            raise ValueError(
                "Choisir soit model, soit fixed_perturbation, "
                "pas les deux."
            )

        if self.fixed_perturbation is not None:
            validated = validate_perturbation(
                self.fixed_perturbation
            )

            object.__setattr__(
                self,
                "fixed_perturbation",
                validated,
            )

    def perturbation(
        self,
        r: float,
        theta: float,
    ) -> np.ndarray:
        """
        Retourne h_mu_nu au point demandé.
        """
        if self.model is not None:
            return self.model.tensor(
                r,
                theta,
                self.kerr.params,
            )

        if self.fixed_perturbation is not None:
            return np.array(
                self.fixed_perturbation,
                copy=True,
            )

        return zero_perturbation()

    def covariant(
        self,
        r: float,
        theta: float,
    ) -> np.ndarray:
        """
        Retourne g'_mu_nu.
        """
        return self.kerr.covariant(r, theta) + self.perturbation(
            r,
            theta,
        )

    def contravariant(
        self,
        r: float,
        theta: float,
    ) -> np.ndarray:
        """
        Retourne g'^mu_nu.
        """
        return np.linalg.inv(
            self.covariant(r, theta)
        )

    def determinant(
        self,
        r: float,
        theta: float,
    ) -> float:
        """
        Retourne det(g').
        """
        return float(
            np.linalg.det(
                self.covariant(r, theta)
            )
        )


# ---------------------------------------------------------------------------
# Auto-test minimal
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Vérifications minimales exécutables directement.

    Ces vérifications ne remplacent pas les tests pytest du projet.
    """
    kerr = KerrMetric(
        KerrParameters(
            M=1.0,
            a=0.5,
        )
    )

    r = 10.0
    theta = math.pi / 3.0

    # ---------------------------------------------------------------
    # 1. Perturbation nulle
    # ---------------------------------------------------------------

    assert verify_zero_limit(
        r,
        theta,
        kerr,
    )

    # ---------------------------------------------------------------
    # 2. Perturbation symétrique explicite
    # ---------------------------------------------------------------

    h = np.zeros((4, 4), dtype=float)

    h[0, 0] = 1e-4
    h[1, 1] = 2e-4
    h[2, 2] = 3e-4
    h[3, 3] = 4e-4

    assert verify_perturbation_symmetry(h)

    g_pert = perturbed_metric(
        r,
        theta,
        kerr,
        h,
    )

    g_kerr = kerr.covariant(r, theta)

    assert np.allclose(
        g_pert,
        g_kerr + h,
        atol=1e-14,
        rtol=0.0,
    )

    assert verify_inverse(
        r,
        theta,
        kerr,
        h,
    )

    # ---------------------------------------------------------------
    # 3. Modèle paramétrique avec epsilon nul
    # ---------------------------------------------------------------

    model_zero = PerturbationModel(
        epsilon=0.0,
    )

    h_zero = model_zero.tensor(
        r,
        theta,
        kerr.params,
    )

    assert np.allclose(
        h_zero,
        np.zeros((4, 4)),
        atol=1e-15,
        rtol=0.0,
    )

    # ---------------------------------------------------------------
    # 4. Modèle paramétrique non nul
    # ---------------------------------------------------------------

    model = PerturbationModel(
        epsilon=1e-4,
        power=2,
        angular_mode="cos2",
    )

    h_model = model.tensor(
        r,
        theta,
        kerr.params,
    )

    assert h_model.shape == (4, 4)
    assert np.all(np.isfinite(h_model))
    assert np.allclose(
        h_model,
        h_model.T,
        atol=1e-15,
        rtol=0.0,
    )

    metric_model = metric_from_model(
        r,
        theta,
        kerr,
        model,
    )

    assert np.allclose(
        metric_model,
        g_kerr + h_model,
        atol=1e-14,
        rtol=0.0,
    )

    # ---------------------------------------------------------------
    # 5. Interface objet
    # ---------------------------------------------------------------

    perturbed = PerturbedKerrMetric(
        kerr=kerr,
        model=model,
    )

    g_object = perturbed.covariant(
        r,
        theta,
    )

    assert np.allclose(
        g_object,
        metric_model,
        atol=1e-14,
        rtol=0.0,
    )

    print("perturbed_metric.py : self-test OK")


if __name__ == "__main__":
    _self_test()
