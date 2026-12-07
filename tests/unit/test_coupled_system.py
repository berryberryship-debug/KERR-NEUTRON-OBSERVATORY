
"""Tests unitaires et d'intégration de l'expérience couplée E4.

Vérifie :
- la validation des paramètres ;
- leur immutabilité ;
- le rejet des entrées invalides ;
- l'exécution complète via le moteur central ;
- la transmission de la fréquence gravitationnelle de E1 vers E2 ;
- la cohérence des observables produites.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from kno.experiments.coupled_system import (
    CoupledSystemError,
    CoupledSystemParameters,
    CoupledSystemResult,
)
from kno.experiments.experiment_runner import (
    ExperimentStatus,
    run_experiment,
)


@pytest.fixture
def parameters() -> CoupledSystemParameters:
    return CoupledSystemParameters(
        black_hole_mass=10.0,
        dimensionless_spin=0.5,
        neutron_star_mass=1.4,
        neutron_star_radius=1.2,
        binary_separation=100.0,
        kerr_orbit_radius=100.0,
        gw_distance=1.0e6,
        decoherence_probability=0.25,
        reflection_impact_parameter=10.0,
        signal_start_radius=100.0,
        mirror_radius=25.0,
        receiver_radius=40.0,
    )


def test_valid_parameters_are_accepted(
    parameters: CoupledSystemParameters,
) -> None:
    parameters.validate()


def test_parameters_are_immutable(
    parameters: CoupledSystemParameters,
) -> None:
    with pytest.raises(FrozenInstanceError):
        parameters.black_hole_mass = 20.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("black_hole_mass", 0.0, "black_hole_mass"),
        ("neutron_star_mass", -1.0, "neutron_star_mass"),
        ("neutron_star_radius", 0.0, "neutron_star_radius"),
        ("binary_separation", -1.0, "binary_separation"),
        ("kerr_orbit_radius", 0.0, "kerr_orbit_radius"),
        ("gw_distance", 0.0, "gw_distance"),
        ("signal_start_radius", 0.0, "signal_start_radius"),
        ("mirror_radius", 0.0, "mirror_radius"),
        ("receiver_radius", 0.0, "receiver_radius"),
        ("signal_energy", 0.0, "signal_energy"),
        ("signal_lambda_max", 0.0, "signal_lambda_max"),
        ("signal_max_step", 0.0, "signal_max_step"),
    ],
)
def test_non_positive_parameters_are_rejected(
    field: str,
    value: float,
    message: str,
) -> None:
    values = {
        "black_hole_mass": 10.0,
        "dimensionless_spin": 0.5,
        "neutron_star_mass": 1.4,
        "neutron_star_radius": 1.2,
        "binary_separation": 100.0,
        "kerr_orbit_radius": 100.0,
        "gw_distance": 1.0e6,
        "decoherence_probability": 0.25,
        "reflection_impact_parameter": 10.0,
        "signal_start_radius": 100.0,
        "mirror_radius": 25.0,
        "receiver_radius": 40.0,
    }
    values[field] = value

    with pytest.raises(CoupledSystemError, match=message):
        CoupledSystemParameters(**values)


@pytest.mark.parametrize(
    "spin",
    [-1.1, 1.1, 2.0],
)
def test_invalid_dimensionless_spin_is_rejected(
    spin: float,
) -> None:
    with pytest.raises(
        CoupledSystemError,
        match="dimensionless_spin",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=spin,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, 2.0],
)
def test_invalid_decoherence_probability_is_rejected(
    probability: float,
) -> None:
    with pytest.raises(
        CoupledSystemError,
        match="decoherence_probability",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=probability,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [math.nan, math.inf, -math.inf],
)
def test_non_finite_mass_is_rejected(
    invalid_value: float,
) -> None:
    with pytest.raises(
        CoupledSystemError,
        match="black_hole_mass",
    ):
        CoupledSystemParameters(
            black_hole_mass=invalid_value,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


def test_boolean_is_rejected_as_numeric_mass() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="black_hole_mass",
    ):
        CoupledSystemParameters(
            black_hole_mass=True,  # type: ignore[arg-type]
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


def test_non_boolean_prograde_is_rejected() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="prograde",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
            prograde=1,  # type: ignore[arg-type]
        )


def test_binary_separation_must_exceed_neutron_star_radius() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="binary_separation",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=12.0,
            binary_separation=10.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


def test_kerr_orbit_must_be_outside_outer_horizon() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="kerr_orbit_radius",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=18.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


def test_signal_start_must_exceed_mirror_radius() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="signal_start_radius",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=25.0,
            mirror_radius=25.0,
            receiver_radius=40.0,
        )


def test_receiver_must_exceed_mirror_radius() -> None:
    with pytest.raises(
        CoupledSystemError,
        match="receiver_radius",
    ):
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=0.5,
            neutron_star_mass=1.4,
            neutron_star_radius=1.2,
            binary_separation=100.0,
            kerr_orbit_radius=100.0,
            gw_distance=1.0e6,
            decoherence_probability=0.25,
            reflection_impact_parameter=10.0,
            signal_start_radius=100.0,
            mirror_radius=25.0,
            receiver_radius=25.0,
        )


def test_run_coupled_system_rejects_wrong_parameter_type() -> None:
    from kno.experiments.coupled_system import run_coupled_system

    with pytest.raises(TypeError, match="CoupledSystemParameters"):
        run_coupled_system(object())  # type: ignore[arg-type]


def test_e4_runs_through_central_experiment_registry(
    parameters: CoupledSystemParameters,
) -> None:
    execution = run_experiment("E4", parameters)

    assert execution.status is ExperimentStatus.COMPLETED
    assert execution.error_message is None
    assert execution.result is not None
    assert isinstance(execution.result, CoupledSystemResult)


def test_e4_results_are_numerically_consistent(
    parameters: CoupledSystemParameters,
) -> None:
    execution = run_experiment("E4", parameters)

    assert execution.status is ExperimentStatus.COMPLETED
    result = execution.result

    assert isinstance(result, CoupledSystemResult)

    # E2 doit recevoir la fréquence gravitationnelle calculée par E1.
    assert result.gravitational_wave_frequency_used == pytest.approx(
        result.companion.gravitational_wave_frequency
    )
    assert result.gravitational_wave.frequency == pytest.approx(
        result.gravitational_wave_frequency_used
    )
    assert result.gw_frequency_consistency_residual == pytest.approx(
        0.0,
        abs=1e-14,
    )

    # Vérification des observables exposées par E4.
    assert math.isfinite(result.measured_redshift)
    assert math.isfinite(result.final_quantum_purity)
    assert math.isfinite(result.final_logarithmic_negativity)
    assert math.isfinite(result.gravitational_wave_strain_scale)
    assert math.isfinite(
        result.kerr_to_newtonian_orbital_frequency_ratio
    )

    assert result.final_quantum_purity >= 0.0
    assert result.gravitational_wave_strain_scale >= 0.0
