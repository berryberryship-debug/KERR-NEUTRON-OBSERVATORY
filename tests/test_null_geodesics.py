from __future__ import annotations

import numpy as np
import pytest

from kno.propagation.null_geodesics import (
    GeodesicError,
    KerrParameters,
    _metric_matrix,
    _null_residual,
    _null_tolerance_scale,
    compute_deflection,
    integrate_null_geodesic,
    make_ray_from_impact_parameter,
)


def test_ray_construction_and_initial_nullity():
    params = KerrParameters(M=1.0, a=0.0)
    ray = make_ray_from_impact_parameter(
        params, 15.0, r_start=100.0
    )

    assert ray.position.shape == (4,)
    assert ray.wave_vector.shape == (4,)
    assert ray.position.dtype == np.float64
    assert ray.wave_vector.dtype == np.float64
    assert ray.wave_vector[1] < 0.0

    assert np.isclose(ray.position[1], 100.0)
    assert np.isclose(ray.position[2], np.pi / 2.0)

    metric = _metric_matrix(
        ray.position[1], ray.position[2], params
    )
    residual = _null_residual(metric, ray.wave_vector)
    scale = _null_tolerance_scale(metric, ray.wave_vector)

    assert scale > 0.0
    assert abs(residual) <= 1e-8 * scale


def test_geodesic_preserves_constants_and_null_condition():
    params = KerrParameters(M=1.0, a=0.0)
    ray = make_ray_from_impact_parameter(
        params, 15.0, r_start=100.0
    )

    lambdas, trajectory = integrate_null_geodesic(
        params,
        ray,
        lambda_max=400.0,
        max_step=0.5,
        rtol=1e-9,
        atol=1e-10,
    )

    assert lambdas.ndim == 1
    assert trajectory.shape == (lambdas.size, 8)
    assert np.all(np.isfinite(trajectory))

    residuals = []
    energies = []
    angular_momenta = []

    for state in trajectory:
        metric = _metric_matrix(
            float(state[1]), float(state[2]), params
        )
        k_up = state[4:]
        p_down = metric @ k_up

        residual = _null_residual(metric, k_up)
        scale = _null_tolerance_scale(metric, k_up)

        residuals.append(abs(residual) / scale)
        energies.append(-float(p_down[0]))
        angular_momenta.append(float(p_down[3]))

    assert np.max(residuals) < 1e-8
    assert np.allclose(
        energies, energies[0], rtol=1e-5, atol=1e-7
    )
    assert np.allclose(
        angular_momenta,
        angular_momenta[0],
        rtol=1e-5,
        atol=1e-7,
    )


def test_schwarzschild_deflection_matches_reference():
    params = KerrParameters(M=1.0, a=0.0)
    reference = 0.236135995389

    numerical = compute_deflection(
        params,
        20.0,
        r_start=200.0,
        lambda_max=1000.0,
    )

    assert np.isfinite(numerical)
    assert abs(numerical - reference) < 2e-6


@pytest.mark.parametrize(
    ("invalid_b", "expected_message"),
    [
        (0.0, "strictement positif"),
        (-5.0, "strictement positif"),
    ],
)
def test_non_positive_impact_parameter_is_rejected(
    invalid_b, expected_message
):
    params = KerrParameters(M=1.0, a=0.0)

    with pytest.raises(
        GeodesicError, match=expected_message
    ):
        compute_deflection(params, invalid_b)


def test_impact_parameter_larger_than_initial_radius_is_rejected():
    params = KerrParameters(M=1.0, a=0.0)

    with pytest.raises(
        GeodesicError, match="ne peut pas dépasser"
    ):
        compute_deflection(
            params, 20.0, r_start=10.0
        )
