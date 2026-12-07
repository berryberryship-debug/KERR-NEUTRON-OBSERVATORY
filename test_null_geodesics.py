
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests de propagation des géodésiques nulles dans Kerr.

Module testé :
    kno.propagation.null_geodesics

Couverture :
    1. Construction d'un rayon.
    2. Nullité initiale.
    3. Conservation de l'énergie et du moment cinétique.
    4. Conservation de la condition de nullité.
    5. Déflexion en géométrie de Schwarzschild.
    6. Validation des paramètres d'impact.
"""

import numpy as np
import pytest

from kno.propagation.null_geodesics import (
    KerrParameters,
    GeodesicError,
    make_ray_from_impact_parameter,
    integrate_null_geodesic,
    compute_deflection,
)


def test_ray_construction_and_initial_nullity():
    """Vérifie la construction du rayon et sa nullité initiale."""

    params = KerrParameters(M=1.0, a=0.0)
    impact_parameter = 20.0
    r_start = 200.0

    ray = make_ray_from_impact_parameter(
        params=params,
        impact_parameter=impact_parameter,
        r_start=r_start,
    )

    assert ray.position.shape == (4,)
    assert ray.wave_vector.shape == (4,)

    assert ray.position.dtype == np.float64
    assert ray.wave_vector.dtype == np.float64

    assert np.isclose(ray.position[1], r_start)
    assert ray.wave_vector[1] < 0.0


def test_geodesic_invariants_and_nullity():
    """Vérifie les invariants le long de la géodésique."""

    params = KerrParameters(M=1.0, a=0.0)

    ray = make_ray_from_impact_parameter(
        params=params,
        impact_parameter=20.0,
        r_start=200.0,
    )

    trajectory = integrate_null_geodesic(
        ray=ray,
        params=params,
        lambda_max=1000.0,
        max_step=0.35,
        rtol=1e-8,
        atol=1e-8,
    )

    assert trajectory.ndim == 2
    assert trajectory.shape[1] == 8
    assert np.all(np.isfinite(trajectory))

    energies = []
    angular_momenta = []
    null_residuals = []

    for state in trajectory:
        t, r, theta, phi, kt, kr, ktheta, kphi = state

        k = np.array([kt, kr, ktheta, kphi])

        metric = params.metric(r, theta)

        covariant_momentum = metric @ k

        energy = -covariant_momentum[0]
        angular_momentum = covariant_momentum[3]

        residual = float(k @ metric @ k)

        scale = max(
            1.0,
            np.linalg.norm(metric) * np.linalg.norm(k) ** 2,
        )

        normalized_residual = abs(residual) / scale

        energies.append(energy)
        angular_momenta.append(angular_momentum)
        null_residuals.append(normalized_residual)

    energies = np.asarray(energies)
    angular_momenta = np.asarray(angular_momenta)
    null_residuals = np.asarray(null_residuals)

    assert np.max(null_residuals) < 1e-8

    energy_drift = (
        np.max(np.abs(energies - energies[0]))
        / abs(energies[0])
    )

    angular_drift = (
        np.max(
            np.abs(
                angular_momenta - angular_momenta[0]
            )
        )
        / abs(angular_momenta[0])
    )

    assert energy_drift < 1e-6
    assert angular_drift < 1e-6


def test_schwarzschild_deflection_matches_reference():
    """Compare la déflexion à une référence numérique indépendante."""

    params = KerrParameters(M=1.0, a=0.0)

    impact_parameter = 20.0
    r_start = 200.0
    lambda_max = 1000.0

    ray = make_ray_from_impact_parameter(
        params=params,
        impact_parameter=impact_parameter,
        r_start=r_start,
    )

    trajectory = integrate_null_geodesic(
        ray=ray,
        params=params,
        lambda_max=lambda_max,
        max_step=0.35,
        rtol=1e-8,
        atol=1e-8,
    )

    numerical_deflection = compute_deflection(
        params=params,
        impact_parameter=impact_parameter,
        trajectory=trajectory,
        r_start=r_start,
        lambda_max=lambda_max,
    )

    reference_deflection = 0.236135995389

    assert abs(
        numerical_deflection - reference_deflection
    ) < 2e-6


@pytest.mark.parametrize(
    "impact_parameter",
    [0.0, -5.0],
)
def test_invalid_impact_parameter_rejected(
    impact_parameter,
):
    """Un paramètre d'impact non positif doit être rejeté."""

    params = KerrParameters(M=1.0, a=0.0)

    with pytest.raises(
        GeodesicError,
        match="strictement positif",
    ):
        make_ray_from_impact_parameter(
            params=params,
            impact_parameter=impact_parameter,
            r_start=200.0,
        )


def test_impact_parameter_larger_than_initial_radius_rejected():
    """Le paramètre d'impact ne peut dépasser le rayon initial."""

    params = KerrParameters(M=1.0, a=0.0)

    with pytest.raises(
        GeodesicError,
        match="ne peut pas dépasser",
    ):
        make_ray_from_impact_parameter(
            params=params,
            impact_parameter=250.0,
            r_start=200.0,
        )
