
"""
E4 — Coupled Kerr / neutron-star / gravitational-wave / quantum experiment.

This module orchestrates existing experiments. It does not duplicate
their physical calculations.

Conventions:
- Geometrized units G = c = 1 for gravitational and binary quantities.
- Boyer-Lindquist coordinates for the Kerr reflection experiment.
- Metric signature (-, +, +, +).

Scientific scope:
The modules share a common black-hole mass and spin. The binary result
supplies the gravitational-wave frequency used by E2. The Kerr
reflection experiment supplies the measured redshift.

The quantum decoherence calculation remains a controlled channel
experiment. No environment-induced coupling to curvature or GW strain
is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from kno.experiments.baseline_kerr import (
    KerrBaselineParameters,
    KerrBaselineResult,
    evaluate_baseline_kerr,
)
from kno.experiments.companion_only import (
    CompanionParameters,
    CompanionExperimentResult,
    run_companion_only,
)
from kno.experiments.gw_only import (
    GWExperimentParameters,
    GWExperimentResult,
    run_gw_experiment,
)
from kno.experiments.quantum_decoherence import (
    QuantumDecoherenceParameters,
    QuantumDecoherenceResult,
    evaluate_quantum_decoherence,
)
from kno.experiments.reflected_signal_measurement import (
    ReflectedSignalResult,
    run_reflected_signal_measurement,
)
from kno.spacetime.kerr_metric import KerrParameters


class CoupledSystemError(ValueError):
    """Invalid parameters for the coupled E4 experiment."""


@dataclass(frozen=True, slots=True)
class CoupledSystemParameters:
    """Shared physical and numerical parameters for E4.

    All gravitational masses, radii, separations and distances use
    geometrized units unless otherwise specified by an underlying
    experiment.

    `gw_distance` is the source-observer distance used by E2.
    `decoherence_probability` controls the existing phase-damping
    channel; it is not derived from the gravitational environment.
    """

    black_hole_mass: float
    dimensionless_spin: float

    neutron_star_mass: float
    neutron_star_radius: float
    binary_separation: float

    kerr_orbit_radius: float
    gw_distance: float

    decoherence_probability: float

    reflection_impact_parameter: float
    signal_start_radius: float
    mirror_radius: float
    receiver_radius: float

    prograde: bool = True
    signal_energy: float = 1.0
    signal_lambda_max: float = 800.0
    signal_max_step: float = 0.2

    def __post_init__(self) -> None:
        finite_values = {
            "black_hole_mass": self.black_hole_mass,
            "dimensionless_spin": self.dimensionless_spin,
            "neutron_star_mass": self.neutron_star_mass,
            "neutron_star_radius": self.neutron_star_radius,
            "binary_separation": self.binary_separation,
            "kerr_orbit_radius": self.kerr_orbit_radius,
            "gw_distance": self.gw_distance,
            "decoherence_probability": self.decoherence_probability,
            "reflection_impact_parameter": self.reflection_impact_parameter,
            "signal_start_radius": self.signal_start_radius,
            "mirror_radius": self.mirror_radius,
            "receiver_radius": self.receiver_radius,
            "signal_energy": self.signal_energy,
            "signal_lambda_max": self.signal_lambda_max,
            "signal_max_step": self.signal_max_step,
        }

        for name, value in finite_values.items():
            if isinstance(value, bool):
                raise CoupledSystemError(
                    f"{name} must be a finite real number."
                )
            try:
                finite = math.isfinite(float(value))
            except (TypeError, ValueError, OverflowError) as exc:
                raise CoupledSystemError(
                    f"{name} must be a finite real number."
                ) from exc

            if not finite:
                raise CoupledSystemError(
                    f"{name} must be finite."
                )

        positive_values = (
            "black_hole_mass",
            "neutron_star_mass",
            "neutron_star_radius",
            "binary_separation",
            "kerr_orbit_radius",
            "gw_distance",
            "signal_start_radius",
            "mirror_radius",
            "receiver_radius",
            "signal_energy",
            "signal_lambda_max",
            "signal_max_step",
        )

        for name in positive_values:
            if getattr(self, name) <= 0.0:
                raise CoupledSystemError(
                    f"{name} must be strictly positive."
                )

        if abs(self.dimensionless_spin) > 1.0:
            raise CoupledSystemError(
                "dimensionless_spin must belong to [-1, 1]."
            )

        if not 0.0 <= self.decoherence_probability <= 1.0:
            raise CoupledSystemError(
                "decoherence_probability must belong to [0, 1]."
            )

        if not isinstance(self.prograde, bool):
            raise CoupledSystemError(
                "prograde must be a boolean."
            )

        if self.binary_separation <= self.neutron_star_radius:
            raise CoupledSystemError(
                "binary_separation must exceed neutron_star_radius."
            )

        spin_parameter = (
            self.dimensionless_spin * self.black_hole_mass
        )

        horizon_outer = (
            self.black_hole_mass
            + math.sqrt(
                self.black_hole_mass**2 - spin_parameter**2
            )
        )

        if self.kerr_orbit_radius <= horizon_outer:
            raise CoupledSystemError(
                "kerr_orbit_radius must be outside the outer horizon."
            )

        if self.mirror_radius <= horizon_outer:
            raise CoupledSystemError(
                "mirror_radius must be outside the outer horizon."
            )

        if self.signal_start_radius <= self.mirror_radius:
            raise CoupledSystemError(
                "signal_start_radius must exceed mirror_radius."
            )

        if self.receiver_radius <= self.mirror_radius:
            raise CoupledSystemError(
                "receiver_radius must exceed mirror_radius."
            )

    def validate(self) -> None:
        """Re-run parameter validation."""
        self.__post_init__()


@dataclass(frozen=True, slots=True)
class CoupledSystemResult:
    """Structured result of the E4 orchestration."""

    kerr: KerrBaselineResult
    companion: CompanionExperimentResult
    gravitational_wave: GWExperimentResult
    quantum: QuantumDecoherenceResult
    reflected_signal: ReflectedSignalResult

    gravitational_wave_frequency_used: float
    gw_frequency_consistency_residual: float
    kerr_to_newtonian_orbital_frequency_ratio: float

    @property
    def measured_redshift(self) -> float:
        """Redshift measured between emission and reception."""
        return float(self.reflected_signal.redshift.redshift)

    @property
    def final_quantum_purity(self) -> float:
        """Purity after the configured decoherence channel."""
        return float(self.quantum.final_purity)

    @property
    def final_logarithmic_negativity(self) -> float:
        """Logarithmic negativity after the decoherence channel."""
        return float(self.quantum.final_logarithmic_negativity)

    @property
    def gravitational_wave_strain_scale(self) -> float:
        """Leading-order strain amplitude scale returned by E2."""
        return float(self.gravitational_wave.strain_amplitude_scale)


def run_coupled_system(
    parameters: CoupledSystemParameters,
) -> CoupledSystemResult:
    """Run E0, E1, E2, E3 and the reflected-signal measurement.

    Execution order:
    1. E0 computes the Kerr reference geometry and circular orbit.
    2. E1 computes the binary reference quantities.
    3. E2 uses the GW frequency computed by E1.
    4. E3 computes the configured bipartite decoherence experiment.
    5. The reflected-signal module propagates, reflects and measures
       a photon in the same Kerr mass-spin geometry.

    Exceptions from the underlying experiments are allowed to propagate.
    A failed physical calculation is not converted into a successful
    partial result.
    """

    if not isinstance(parameters, CoupledSystemParameters):
        raise TypeError(
            "parameters must be a CoupledSystemParameters instance."
        )

    parameters.validate()

    mass = float(parameters.black_hole_mass)
    spin = float(parameters.dimensionless_spin)

    # E0 — Kerr reference geometry.
    kerr_result = evaluate_baseline_kerr(
        KerrBaselineParameters(
            mass=mass,
            dimensionless_spin=spin,
            radius=float(parameters.kerr_orbit_radius),
            prograde=parameters.prograde,
        )
    )

    # E1 — Binary black-hole / neutron-star reference.
    companion_result = run_companion_only(
        CompanionParameters(
            black_hole_mass=mass,
            neutron_star_mass=float(parameters.neutron_star_mass),
            neutron_star_radius=float(parameters.neutron_star_radius),
            separation=float(parameters.binary_separation),
            dimensionless_spin=spin,
        )
    )

    # E2 — The GW frequency is inherited from E1, not independently
    # entered. This is the first explicit numerical coupling.
    gw_frequency = float(
        companion_result.gravitational_wave_frequency
    )

    gw_result = run_gw_experiment(
        GWExperimentParameters(
            black_hole_mass=mass,
            neutron_star_mass=float(parameters.neutron_star_mass),
            frequency=gw_frequency,
            distance=float(parameters.gw_distance),
            separation=float(parameters.binary_separation),
        )
    )

    # E3 — Controlled quantum decoherence.
    quantum_result = evaluate_quantum_decoherence(
        QuantumDecoherenceParameters(
            decoherence_probability=float(
                parameters.decoherence_probability
            )
        )
    )

    # Reflected signal — same Kerr mass and spin as E0.
    kerr_parameters = KerrParameters(
        M=mass,
        a=spin * mass,
    )

    reflected_result = run_reflected_signal_measurement(
        kerr_parameters,
        float(parameters.reflection_impact_parameter),
        r_start=float(parameters.signal_start_radius),
        r_mirror=float(parameters.mirror_radius),
        r_receiver=float(parameters.receiver_radius),
        energy=float(parameters.signal_energy),
        lambda_max=float(parameters.signal_lambda_max),
        max_step=float(parameters.signal_max_step),
    )

    # Explicit consistency residual: E2 receives exactly the E1
    # gravitational-wave frequency.
    frequency_residual = (
        gw_result.frequency - gw_frequency
    )

    # Comparison of two orbital approximations. This is a diagnostic,
    # not an assertion that the Newtonian and Kerr models are identical.
    newtonian_frequency = float(
        companion_result.orbital_angular_frequency
    )

    kerr_frequency = abs(float(kerr_result.angular_velocity))

    frequency_ratio = (
        kerr_frequency / newtonian_frequency
        if newtonian_frequency > 0.0
        else math.nan
    )

    return CoupledSystemResult(
        kerr=kerr_result,
        companion=companion_result,
        gravitational_wave=gw_result,
        quantum=quantum_result,
        reflected_signal=reflected_result,
        gravitational_wave_frequency_used=gw_frequency,
        gw_frequency_consistency_residual=float(
            frequency_residual
        ),
        kerr_to_newtonian_orbital_frequency_ratio=float(
            frequency_ratio
        ),
    )


def _self_test() -> None:
    """Validate E4 parameters and public interface without a full run."""

    parameters = CoupledSystemParameters(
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

    parameters.validate()

    assert parameters.black_hole_mass == 10.0
    assert parameters.dimensionless_spin == 0.5
    assert parameters.decoherence_probability == 0.25

    try:
        CoupledSystemParameters(
            black_hole_mass=10.0,
            dimensionless_spin=1.5,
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
    except CoupledSystemError:
        pass
    else:
        raise AssertionError("Invalid Kerr spin should be rejected.")

    print(
        "coupled_system.py : parameter validation OK "
        "(full coupled run not executed)"
    )


if __name__ == "__main__":
    _self_test()
