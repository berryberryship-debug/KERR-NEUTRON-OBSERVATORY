
"""
redshift_measurement.py

Mesure locale de fréquence et décalage spectral entre deux événements.

Convention métrique : signature (-,+,+,+).
Convention quadrivecteurs : composantes contravariantes.

La fréquence mesurée par un observateur est :

    omega = -g_mu_nu u^mu k^nu

Le décalage spectral est défini par :

    1 + z = omega_emission / omega_reception

Le module ne propage pas le photon et ne calcule pas sa trajectoire.
Les métriques, quadrivitesses et quadrivecteurs d'onde doivent être
fournis aux deux événements.

Ce module ne suppose pas que les observateurs sont géodésiques.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class RedshiftMeasurementError(ValueError):
    """Erreur de validation ou de mesure du décalage spectral."""


@dataclass(frozen=True)
class FrequencyMeasurement:
    """Résultat d'une mesure locale de fréquence."""

    frequency: float
    observer_norm: float
    photon_norm: float
    null_residual: float


@dataclass(frozen=True)
class RedshiftMeasurement:
    """Comparaison des fréquences à l'émission et à la réception."""

    emission: FrequencyMeasurement
    reception: FrequencyMeasurement
    frequency_ratio: float
    redshift: float


def _as_vector(value: Any, name: str) -> np.ndarray:
    """Valide un quadrivecteur de quatre composantes."""

    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RedshiftMeasurementError(
            f"{name} doit être un vecteur numérique."
        ) from exc

    if vector.shape != (4,):
        raise RedshiftMeasurementError(
            f"{name} doit avoir exactement quatre composantes."
        )

    if not np.all(np.isfinite(vector)):
        raise RedshiftMeasurementError(
            f"{name} contient une valeur non finie."
        )

    return vector


def _as_metric(value: Any) -> np.ndarray:
    """Valide une métrique covariante 4x4."""

    try:
        metric = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RedshiftMeasurementError(
            "La métrique doit être une matrice numérique."
        ) from exc

    if metric.shape != (4, 4):
        raise RedshiftMeasurementError(
            "La métrique doit être une matrice 4x4."
        )

    if not np.all(np.isfinite(metric)):
        raise RedshiftMeasurementError(
            "La métrique contient une valeur non finie."
        )

    scale = max(float(np.max(np.abs(metric))), 1.0)

    if not np.allclose(
        metric,
        metric.T,
        rtol=1e-10,
        atol=1e-12 * scale,
    ):
        raise RedshiftMeasurementError(
            "La métrique covariante doit être symétrique."
        )

    sign, _ = np.linalg.slogdet(metric)

    if sign == 0:
        raise RedshiftMeasurementError(
            "La métrique est singulière."
        )

    return metric


def _quadratic_form(
    metric: np.ndarray,
    vector: np.ndarray,
) -> float:
    """Calcule g_mu_nu v^mu v^nu."""

    return float(np.einsum(
        "i,ij,j->",
        vector,
        metric,
        vector,
    ))


def _bilinear_form(
    metric: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    """Calcule g_mu_nu a^mu b^nu."""

    return float(np.einsum(
        "i,ij,j->",
        first,
        metric,
        second,
    ))


def measure_frequency(
    metric_covariant: Any,
    observer_velocity: Any,
    photon_wavevector: Any,
    *,
    normalization_tolerance: float = 1e-8,
    null_tolerance: float = 1e-8,
) -> FrequencyMeasurement:
    """
    Mesure la fréquence locale d'un photon.

    Paramètres
    ----------
    metric_covariant:
        Métrique covariante g_mu_nu au point de mesure.

    observer_velocity:
        Quadrivitesse contravariante u^mu de l'observateur.

    photon_wavevector:
        Quadrivecteur d'onde contravariant k^mu.

    normalization_tolerance:
        Tolérance sur u_mu u^mu = -1.

    null_tolerance:
        Tolérance relative sur k_mu k^mu = 0.

    Retour
    ------
    FrequencyMeasurement

    Notes
    -----
    Une fréquence strictement positive est exigée. Cela sélectionne
    un photon de direction temporelle future relativement à
    l'observateur fourni.
    """

    if normalization_tolerance <= 0:
        raise RedshiftMeasurementError(
            "normalization_tolerance doit être positive."
        )

    if null_tolerance <= 0:
        raise RedshiftMeasurementError(
            "null_tolerance doit être positive."
        )

    metric = _as_metric(metric_covariant)
    observer = _as_vector(
        observer_velocity,
        "observer_velocity",
    )
    photon = _as_vector(
        photon_wavevector,
        "photon_wavevector",
    )

    # Normalisation de la quadrivitesse.
    observer_norm = _quadratic_form(metric, observer)

    if not np.isclose(
        observer_norm,
        -1.0,
        rtol=normalization_tolerance,
        atol=normalization_tolerance,
    ):
        raise RedshiftMeasurementError(
            "La quadrivitesse n'est pas normalisée : "
            f"u_mu u^mu = {observer_norm:.12g}, attendu -1."
        )

    # Condition de nullité du photon.
    photon_norm = _quadratic_form(metric, photon)

    null_scale = float(np.sum(
        np.abs(metric)
        * np.outer(np.abs(photon), np.abs(photon))
    ))

    null_scale = max(null_scale, np.finfo(float).tiny)

    null_residual = abs(photon_norm) / null_scale

    if null_residual > null_tolerance:
        raise RedshiftMeasurementError(
            "Le quadrivecteur d'onde n'est pas nul dans "
            "la tolérance demandée : "
            f"résidu relatif = {null_residual:.6e}."
        )

    # Fréquence mesurée localement.
    frequency = -_bilinear_form(
        metric,
        observer,
        photon,
    )

    if not np.isfinite(frequency) or frequency <= 0:
        raise RedshiftMeasurementError(
            "La fréquence mesurée doit être strictement positive."
        )

    return FrequencyMeasurement(
        frequency=float(frequency),
        observer_norm=float(observer_norm),
        photon_norm=float(photon_norm),
        null_residual=float(null_residual),
    )


def measure_redshift(
    emission_metric: Any,
    emission_observer: Any,
    emission_photon: Any,
    reception_metric: Any,
    reception_observer: Any,
    reception_photon: Any,
    *,
    normalization_tolerance: float = 1e-8,
    null_tolerance: float = 1e-8,
) -> RedshiftMeasurement:
    """
    Calcule le décalage spectral entre émission et réception.

    Les métriques, observateurs et quadrivecteurs d'onde sont évalués
    séparément aux deux événements.

    Définition :
        ratio = omega_emission / omega_reception
        z = ratio - 1

    Interprétation :
        z > 0 : décalage vers le rouge.
        z = 0 : aucune variation de fréquence mesurée.
        z < 0 : décalage vers le bleu.
    """

    emission = measure_frequency(
        emission_metric,
        emission_observer,
        emission_photon,
        normalization_tolerance=normalization_tolerance,
        null_tolerance=null_tolerance,
    )

    reception = measure_frequency(
        reception_metric,
        reception_observer,
        reception_photon,
        normalization_tolerance=normalization_tolerance,
        null_tolerance=null_tolerance,
    )

    ratio = emission.frequency / reception.frequency
    redshift = ratio - 1.0

    if not np.isfinite(ratio) or not np.isfinite(redshift):
        raise RedshiftMeasurementError(
            "Le calcul du décalage spectral a produit une valeur non finie."
        )

    return RedshiftMeasurement(
        emission=emission,
        reception=reception,
        frequency_ratio=float(ratio),
        redshift=float(redshift),
    )


def _self_test() -> None:
    """Tests algébriques locaux en espace-temps de Minkowski."""

    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])

    # Observateur immobile.
    static_observer = np.array([
        1.0, 0.0, 0.0, 0.0
    ])

    # Photon radial sortant, normalisé à omega = 1.
    photon = np.array([
        1.0, 1.0, 0.0, 0.0
    ])

    local = measure_frequency(
        minkowski,
        static_observer,
        photon,
    )

    assert np.isclose(local.frequency, 1.0)
    assert np.isclose(local.observer_norm, -1.0)
    assert np.isclose(local.photon_norm, 0.0)
    assert local.null_residual < 1e-12

    # Comparaison de deux fréquences locales.
    emission_photon = np.array([
        2.0, 2.0, 0.0, 0.0
    ])

    result = measure_redshift(
        minkowski,
        static_observer,
        emission_photon,
        minkowski,
        static_observer,
        photon,
    )

    assert np.isclose(result.emission.frequency, 2.0)
    assert np.isclose(result.reception.frequency, 1.0)
    assert np.isclose(result.frequency_ratio, 2.0)
    assert np.isclose(result.redshift, 1.0)

    # Contrôle d'un observateur en mouvement inertiel.
    beta = 0.5
    gamma = 1.0 / np.sqrt(1.0 - beta**2)

    moving_observer = np.array([
        gamma,
        gamma * beta,
        0.0,
        0.0,
    ])

    moving_result = measure_frequency(
        minkowski,
        moving_observer,
        photon,
    )

    assert np.isclose(
        moving_result.observer_norm,
        -1.0,
    )

    assert np.isclose(
        moving_result.frequency,
        gamma * (1.0 - beta),
    )

    # Rejet d'une quadrivitesse non normalisée.
    try:
        measure_frequency(
            minkowski,
            np.array([2.0, 0.0, 0.0, 0.0]),
            photon,
        )
    except RedshiftMeasurementError:
        pass
    else:
        raise AssertionError(
            "Une quadrivitesse non normalisée aurait dû être rejetée."
        )

    # Rejet d'un quadrivecteur d'onde non nul.
    try:
        measure_frequency(
            minkowski,
            static_observer,
            np.array([1.0, 0.0, 0.0, 0.0]),
        )
    except RedshiftMeasurementError:
        pass
    else:
        raise AssertionError(
            "Un quadrivecteur non nul aurait dû être rejeté."
        )

    print("redshift_measurement.py : self-test OK")


if __name__ == "__main__":
    _self_test()
