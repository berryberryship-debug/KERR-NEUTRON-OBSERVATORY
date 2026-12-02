#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tidal_tensor.py
===============

KERR_NEUTRON_OBSERVATORY
Module : tenseur de marée

Responsabilité
--------------
Extraire la composante électrique du tenseur de Riemann,
interprétée comme tenseur de marée relativement à un observateur
de quadrivitesse u^mu.

Pour un observateur de quadrivitesse unitaire :

    g_{mu nu} u^mu u^nu = -1

on définit ici le tenseur de marée covariant :

    E_{mu nu}
        = R_{mu alpha nu beta}
          u^alpha u^beta

dans la convention de Riemann utilisée par riemann_tensor.py.

Le tenseur E est spatial relativement à u :

    E_{mu nu} u^nu = 0

dans la limite où le tenseur de Riemann et la quadrivitesse
satisfont exactement les identités géométriques correspondantes.

Interprétation
--------------
Dans un référentiel local comobile, les composantes spatiales
de E décrivent la déformation relative de deux géodésiques
initialement voisines.

L'équation de déviation géodésique prend, selon la convention
de signe adoptée pour le tenseur de Riemann, une forme du type :

    D^2 xi^mu / D tau^2
        = - R^mu_{ alpha nu beta}
          u^alpha xi^nu u^beta

Le signe de l'accélération relative dépend donc de la convention
de Riemann. Ce module conserve explicitement la convention
du module riemann_tensor.py.

Convention
----------
Coordonnées :

    x^mu = (t, r, theta, phi)

Signature :

    (-, +, +, +)

Unités :

    G = c = 1

Quadrivitesse
-------------
La quadrivitesse doit être normalisée selon :

    u^mu u_mu = -1

Le module fournit une fonction de normalisation lorsque le vecteur
est de type temps, mais ne modifie pas silencieusement un vecteur
qui serait nul ou spatial.

Important
---------
Le tenseur de marée dépend de l'observateur.

Deux observateurs placés au même événement mais ayant des
quadrivitesses différentes peuvent mesurer des composantes
de marée différentes.

Cela constitue une distinction essentielle entre :

    courbure intrinsèque
        et
    courbure effectivement décomposée par un observateur.

Le module ne calcule pas :
    - une trajectoire géodésique ;
    - la quadrivitesse dynamique d'un observateur ;
    - les forces non gravitationnelles ;
    - une déformation matérielle d'une étoile ou d'une sonde.

Ces éléments relèvent des modules ultérieurs.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DIM = 4

DEFAULT_NORMALIZATION_ATOL = 1e-12
DEFAULT_PROJECTOR_ATOL = 1e-10


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_vector(
    vector: np.ndarray,
) -> np.ndarray:
    """
    Valide un quadrivecteur de dimension 4.
    """
    try:
        v = np.asarray(
            vector,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Le vecteur doit être convertible en tableau NumPy."
        ) from exc

    if v.shape != (DIM,):
        raise ValueError(
            "Un quadrivecteur doit avoir la forme (4,)."
        )

    if not np.all(np.isfinite(v)):
        raise ValueError(
            "Le quadrivecteur contient des valeurs non finies."
        )

    return np.array(
        v,
        dtype=float,
        copy=True,
    )


def validate_metric(
    metric: np.ndarray,
) -> np.ndarray:
    """
    Valide une métrique covariante 4 x 4.
    """
    try:
        g = np.asarray(
            metric,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "La métrique doit être convertible en tableau NumPy."
        ) from exc

    if g.shape != (DIM, DIM):
        raise ValueError(
            "La métrique doit avoir la forme (4,4)."
        )

    if not np.all(np.isfinite(g)):
        raise ValueError(
            "La métrique contient des valeurs non finies."
        )

    if not np.allclose(
        g,
        g.T,
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError(
            "La métrique covariante doit être symétrique."
        )

    return np.array(
        g,
        dtype=float,
        copy=True,
    )


def validate_riemann(
    riemann: np.ndarray,
) -> np.ndarray:
    """
    Valide un tenseur de Riemann de forme (4,4,4,4).

    Convention :

        R[rho, sigma, mu, nu]
        =
        R^rho_{ sigma mu nu}
    """
    try:
        R = np.asarray(
            riemann,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Le tenseur de Riemann doit être convertible "
            "en tableau NumPy."
        ) from exc

    if R.shape != (DIM, DIM, DIM, DIM):
        raise ValueError(
            "Le tenseur de Riemann doit avoir la forme (4,4,4,4)."
        )

    if not np.all(np.isfinite(R)):
        raise ValueError(
            "Le tenseur de Riemann contient des valeurs non finies."
        )

    return np.array(
        R,
        dtype=float,
        copy=True,
    )


# ---------------------------------------------------------------------------
# Quadrivitesse
# ---------------------------------------------------------------------------

def metric_norm(
    vector: np.ndarray,
    metric: np.ndarray,
) -> float:
    """
    Calcule :

        v^mu v_mu

    """
    v = validate_vector(vector)
    g = validate_metric(metric)

    return float(
        v @ g @ v
    )


def normalize_timelike_velocity(
    velocity: np.ndarray,
    metric: np.ndarray,
    *,
    atol: float = DEFAULT_NORMALIZATION_ATOL,
) -> np.ndarray:
    """
    Normalise un vecteur de type temps afin d'obtenir :

        u^mu u_mu = -1

    Si :

        v^mu v_mu < 0

    alors :

        u^mu = v^mu / sqrt(-v^mu v_mu)

    Aucun changement de direction n'est effectué.

    Raises
    ------
    ValueError
        Si le vecteur n'est pas de type temps.
    """
    v = validate_vector(velocity)
    g = validate_metric(metric)

    norm = metric_norm(
        v,
        g,
    )

    if not np.isfinite(norm):
        raise ValueError(
            "La norme métrique n'est pas finie."
        )

    if norm >= -atol:
        raise ValueError(
            "Le vecteur fourni n'est pas suffisamment de type "
            "temps pour être normalisé comme quadrivitesse."
        )

    factor = np.sqrt(-norm)

    u = v / factor

    normalized_norm = metric_norm(
        u,
        g,
    )

    if not np.isclose(
        normalized_norm,
        -1.0,
        atol=atol,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Échec de la normalisation de la quadrivitesse."
        )

    return u


def verify_timelike_normalization(
    velocity: np.ndarray,
    metric: np.ndarray,
    *,
    atol: float = DEFAULT_NORMALIZATION_ATOL,
) -> bool:
    """
    Vérifie :

        u^mu u_mu = -1
    """
    norm = metric_norm(
        velocity,
        metric,
    )

    return np.isclose(
        norm,
        -1.0,
        atol=atol,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
# Tenseur de Riemann covariant
# ---------------------------------------------------------------------------

def lower_first_riemann_index(
    riemann: np.ndarray,
    metric: np.ndarray,
) -> np.ndarray:
    """
    Transforme :

        R^rho_{ sigma mu nu}

    en :

        R_{rho sigma mu nu}

    selon :

        R_{rho sigma mu nu}
            =
            g_{rho lambda}
            R^lambda_{ sigma mu nu}
    """
    R = validate_riemann(riemann)
    g = validate_metric(metric)

    return np.einsum(
        "rl,lsmn->rsmn",
        g,
        R,
    )


# ---------------------------------------------------------------------------
# Tenseur de marée
# ---------------------------------------------------------------------------

def tidal_tensor_covariant(
    riemann: np.ndarray,
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    normalize_velocity: bool = False,
) -> np.ndarray:
    """
    Calcule le tenseur de marée covariant :

        E_{mu nu}
            =
            R_{mu alpha nu beta}
            u^alpha u^beta

    où u est la quadrivitesse de l'observateur.

    Parameters
    ----------
    riemann:
        R^rho_{ sigma mu nu}.

    metric:
        Métrique covariante g_{mu nu}.

    velocity:
        Quadrivitesse u^mu.

    normalize_velocity:
        Si True, la vitesse fournie est normalisée avant le calcul.

    Returns
    -------
    numpy.ndarray
        E_{mu nu}, forme (4,4).
    """
    g = validate_metric(metric)
    u = validate_vector(velocity)

    if normalize_velocity:
        u = normalize_timelike_velocity(
            u,
            g,
        )

    R_lower = lower_first_riemann_index(
        riemann,
        g,
    )

    # E_{mu nu}
    # = R_{mu alpha nu beta} u^alpha u^beta
    E = np.einsum(
        "manb,a,b->mn",
        R_lower,
        u,
        u,
    )

    return E


def tidal_tensor_mixed(
    riemann: np.ndarray,
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    normalize_velocity: bool = False,
) -> np.ndarray:
    """
    Retourne le tenseur de marée avec un indice relevé :

        E^mu_nu
            =
            g^{mu alpha} E_{alpha nu}

    """
    g = validate_metric(metric)

    E_covariant = tidal_tensor_covariant(
        riemann,
        g,
        velocity,
        normalize_velocity=normalize_velocity,
    )

    g_inv = np.linalg.inv(g)

    return np.einsum(
        "ma,an->mn",
        g_inv,
        E_covariant,
    )


# ---------------------------------------------------------------------------
# Projection spatiale
# ---------------------------------------------------------------------------

def spatial_projector(
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    normalize_velocity: bool = False,
) -> np.ndarray:
    """
    Construit le projecteur spatial covariant :

        h_{mu nu}
            =
            g_{mu nu}
            + u_mu u_nu

    pour une quadrivitesse normalisée :

        u^mu u_mu = -1.

    Ce projecteur vérifie :

        h_{mu nu} u^nu = 0
    """
    g = validate_metric(metric)
    u = validate_vector(velocity)

    if normalize_velocity:
        u = normalize_timelike_velocity(
            u,
            g,
        )

    u_cov = g @ u

    projector = (
        g
        + np.outer(
            u_cov,
            u_cov,
        )
    )

    return projector


def project_tidal_tensor(
    tidal_tensor: np.ndarray,
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    normalize_velocity: bool = False,
) -> np.ndarray:
    """
    Projette explicitement un tenseur de marée sur l'espace
    orthogonal à u.

    Pour un tenseur de marée correctement construit à partir
    du tenseur de Riemann et d'une quadrivitesse normalisée,
    cette opération ne devrait pas modifier significativement
    le résultat, hors erreurs numériques.
    """
    E = np.asarray(
        tidal_tensor,
        dtype=float,
    )

    if E.shape != (DIM, DIM):
        raise ValueError(
            "Le tenseur de marée doit avoir la forme (4,4)."
        )

    g = validate_metric(metric)

    u = validate_vector(velocity)

    if normalize_velocity:
        u = normalize_timelike_velocity(
            u,
            g,
        )

    projector = spatial_projector(
        g,
        u,
        normalize_velocity=False,
    )

    g_inv = np.linalg.inv(g)

    # P^mu_alpha = g^{mu beta} h_{beta alpha}
    projector_mixed = (
        g_inv @ projector
    )

    projected = (
        projector_mixed
        @ E
        @ projector_mixed.T
    )

    return projected


# ---------------------------------------------------------------------------
# Propriétés du tenseur de marée
# ---------------------------------------------------------------------------

def verify_tidal_symmetry(
    tidal_tensor: np.ndarray,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-8,
) -> bool:
    """
    Vérifie la symétrie :

        E_{mu nu} = E_{nu mu}
    """
    E = np.asarray(
        tidal_tensor,
        dtype=float,
    )

    if E.shape != (DIM, DIM):
        raise ValueError(
            "Le tenseur de marée doit avoir la forme (4,4)."
        )

    return np.allclose(
        E,
        E.T,
        atol=atol,
        rtol=rtol,
    )


def tidal_trace(
    tidal_tensor: np.ndarray,
    metric: np.ndarray,
) -> float:
    """
    Calcule la trace métrique :

        E^mu_mu
            =
            g^{mu nu} E_{nu mu}

    Pour une géométrie de vide et une quadrivitesse normalisée,
    cette trace est liée au tenseur de Ricci.
    Elle doit donc être nulle dans le cas de Kerr exact,
    à l'erreur numérique près.
    """
    E = np.asarray(
        tidal_tensor,
        dtype=float,
    )

    g = validate_metric(metric)

    if E.shape != (DIM, DIM):
        raise ValueError(
            "Le tenseur de marée doit avoir la forme (4,4)."
        )

    g_inv = np.linalg.inv(g)

    return float(
        np.einsum(
            "mn,mn",
            g_inv,
            E,
        )
    )


def verify_tidal_orthogonality(
    tidal_tensor: np.ndarray,
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    atol: float = 1e-7,
    rtol: float = 1e-7,
) -> bool:
    """
    Vérifie :

        E_{mu nu} u^nu = 0

    """
    E = np.asarray(
        tidal_tensor,
        dtype=float,
    )

    g = validate_metric(metric)
    u = validate_vector(velocity)

    if E.shape != (DIM, DIM):
        raise ValueError(
            "Le tenseur de marée doit avoir la forme (4,4)."
        )

    if not verify_timelike_normalization(
        u,
        g,
        atol=1e-7,
    ):
        raise ValueError(
            "La quadrivitesse doit être normalisée "
            "avant de tester l'orthogonalité."
        )

    contraction = E @ u

    return np.allclose(
        contraction,
        0.0,
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------------------------
# Décomposition dans une base spatiale
# ---------------------------------------------------------------------------

def spatial_eigenvalues(
    tidal_tensor: np.ndarray,
    metric: np.ndarray,
    velocity: np.ndarray,
    *,
    normalize_velocity: bool = False,
) -> np.ndarray:
    """
    Extrait les valeurs propres spatiales du tenseur de marée.

    Le calcul est effectué dans une représentation mixte :

        E^mu_nu

    puis les valeurs propres sont déterminées.

    Les quatre valeurs propres peuvent contenir une valeur
    numériquement proche de zéro associée à la direction temporelle.

    Cette fonction ne prétend pas fournir automatiquement une
    base orthonormée physiquement interprétable pour chaque cas.
    Pour une analyse locale complète, une tétrade adaptée devra
    être construite explicitement.
    """
    E_mixed = tidal_tensor_mixed(
        tidal_tensor,
        metric,
        velocity,
        normalize_velocity=normalize_velocity,
    )

    eigenvalues = np.linalg.eigvals(
        E_mixed
    )

    if np.max(
        np.abs(
            np.imag(eigenvalues)
        )
    ) > 1e-7:
        raise ValueError(
            "Les valeurs propres du tenseur de marée "
            "présentent une composante imaginaire significative."
        )

    return np.sort(
        np.real(eigenvalues)
    )


# ---------------------------------------------------------------------------
# Interface objet
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TidalTensorCalculator:
    """
    Encapsule une métrique, un tenseur de Riemann et une
    quadrivitesse d'observateur.
    """

    metric: np.ndarray
    riemann: np.ndarray
    velocity: np.ndarray

    def __post_init__(self) -> None:
        g = validate_metric(
            self.metric
        )

        R = validate_riemann(
            self.riemann
        )

        u = validate_vector(
            self.velocity
        )

        if not verify_timelike_normalization(
            u,
            g,
            atol=1e-8,
        ):
            raise ValueError(
                "La quadrivitesse doit satisfaire "
                "u^mu u_mu = -1."
            )

        object.__setattr__(
            self,
            "metric",
            g,
        )

        object.__setattr__(
            self,
            "riemann",
            R,
        )

        object.__setattr__(
            self,
            "velocity",
            u,
        )

    @classmethod
    def from_velocity(
        cls,
        metric: np.ndarray,
        riemann: np.ndarray,
        velocity: np.ndarray,
    ) -> "TidalTensorCalculator":
        """
        Construit un calculateur à partir d'un vecteur
        qui sera explicitement normalisé.
        """
        g = validate_metric(metric)

        u = normalize_timelike_velocity(
            velocity,
            g,
        )

        return cls(
            metric=g,
            riemann=riemann,
            velocity=u,
        )

    def covariant(self) -> np.ndarray:
        """
        Retourne E_{mu nu}.
        """
        return tidal_tensor_covariant(
            self.riemann,
            self.metric,
            self.velocity,
        )

    def mixed(self) -> np.ndarray:
        """
        Retourne E^mu_nu.
        """
        return tidal_tensor_mixed(
            self.riemann,
            self.metric,
            self.velocity,
        )

    def projector(self) -> np.ndarray:
        """
        Retourne le projecteur spatial h_{mu nu}.
        """
        return spatial_projector(
            self.metric,
            self.velocity,
        )

    def trace(self) -> float:
        """
        Retourne la trace métrique de E.
        """
        return tidal_trace(
            self.covariant(),
            self.metric,
        )

    def eigenvalues(self) -> np.ndarray:
        """
        Retourne les valeurs propres du tenseur mixte.
        """
        return spatial_eigenvalues(
            self.covariant(),
            self.metric,
            self.velocity,
        )


# ---------------------------------------------------------------------------
# Auto-test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Tests élémentaires sur Minkowski.

    Dans l'espace-temps plat :

        Riemann = 0

        E_mu nu = 0

        trace(E) = 0

    Le test vérifie également la normalisation d'une quadrivitesse
    simple.
    """

    metric = np.diag(
        [
            -1.0,
            1.0,
            1.0,
            1.0,
        ]
    )

    riemann = np.zeros(
        (4, 4, 4, 4),
        dtype=float,
    )

    velocity = np.array(
        [
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=float,
    )

    assert verify_timelike_normalization(
        velocity,
        metric,
    )

    E = tidal_tensor_covariant(
        riemann,
        metric,
        velocity,
    )

    assert np.allclose(
        E,
        0.0,
        atol=1e-14,
        rtol=0.0,
    )

    assert verify_tidal_symmetry(
        E,
        atol=1e-14,
        rtol=0.0,
    )

    assert verify_tidal_orthogonality(
        E,
        metric,
        velocity,
        atol=1e-14,
        rtol=0.0,
    )

    assert abs(
        tidal_trace(
            E,
            metric,
        )
    ) <= 1e-14

    projector = spatial_projector(
        metric,
        velocity,
    )

    expected_projector = np.diag(
        [
            0.0,
            1.0,
            1.0,
            1.0,
        ]
    )

    assert np.allclose(
        projector,
        expected_projector,
        atol=1e-14,
        rtol=0.0,
    )

    calculator = TidalTensorCalculator(
        metric=metric,
        riemann=riemann,
        velocity=velocity,
    )

    assert np.allclose(
        calculator.covariant(),
        0.0,
        atol=1e-14,
        rtol=0.0,
    )

    assert abs(
        calculator.trace()
    ) <= 1e-14

    print("tidal_tensor.py : self-test OK")


if __name__ == "__main__":
    _self_test()
