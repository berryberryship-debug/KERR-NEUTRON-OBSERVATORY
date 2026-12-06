# KERR-NEUTRON-OBSERVATORY — Audit global d'intégration

- Fichiers Python trouvés : **60**
- Modules analysés : **60**
- Erreurs d'analyse syntaxique : **0**
- Imports internes non résolus par l'inventaire : **0**

> Audit statique uniquement. Aucune expérience ni suite de tests n'a été exécutée.

## 1. Erreurs de syntaxe

- Aucune erreur de syntaxe détectée.

## 2. Inventaire des modules et interfaces

### `kno.binary_system.disruption_limit`
- Classes : DisruptionLimitError, DisruptionParameters, DisruptionLimitModel
- Fonctions : self_test
- Dépendances internes : aucune détectée

### `kno.binary_system.inspiral`
- Classes : InspiralParameters, InspiralState
- Fonctions : total_mass, symmetric_mass_ratio, chirp_mass, orbital_frequency, gravitational_wave_frequency, separation_derivative, frequency_derivative, time_to_coalescence, state_at_separation, integrate_circular_inspiral, self_test
- Dépendances internes : aucune détectée

### `kno.binary_system.orbital_dynamics`
- Classes : OrbitalDynamicsError, BinaryParameters, NewtonianBinaryModel
- Fonctions : solar_masses_to_geometric_mass, frequency_geometric_to_hz, create_binary_from_solar_units, self_test
- Dépendances internes : aucune détectée

### `kno.binary_systemtidal_deformation`
- Classes : TidalDeformationError, TidalParameters, TidalDeformationModel
- Fonctions : tidal_field_from_point_mass, self_test
- Dépendances internes : aucune détectée

### `kno.communication.causal_accessibility`
- Classes : CausalAccessibilityError, CausalCharacter, CausalClassification, AccessibilityResult
- Fonctions : _finite_scalar, _positive_scalar, _nonnegative_scalar, _as_vector, _as_metric, classify_causal_character, flat_spacetime_interval, flat_spacetime_accessibility, causal_ordering, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.communication.optical_link`
- Classes : OpticalLinkError, OpticalLink
- Fonctions : _positive_finite, _nonnegative_finite, _unit_interval, geometric_capture_fraction, beer_lambert_transmission, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.communication.redshift`
- Classes : RedshiftError, FrequencyShift
- Fonctions : _validate_tolerance, _as_real_vector, _validate_metric, measured_frequency, frequency_shift, gravitational_redshift_static_schwarzschild, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.communication.signal_attenuation`
- Classes : SignalAttenuationError, AttenuationResult
- Fonctions : _positive_finite, _nonnegative_finite, _unit_interval, geometric_power_factor, exponential_transmission, power_ratio_to_db, amplitude_ratio_to_db, apply_attenuation, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.communication.signal_delay`
- Classes : SignalDelayError, SignalDelayResult
- Fonctions : _positive_finite, _finite_vector, flat_spacetime_delay, _validate_metric, coordinate_delay_from_path, proper_time_along_observer_path, curved_path_delay, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.communication.snr`
- Classes : SNRError, SNRResult
- Fonctions : _as_finite_array, _validate_sampling_interval, time_domain_snr, amplitude_snr, optimal_matched_filter_snr, broadband_frequency_domain_snr, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.diagnostics.causal_consistency`
- Classes : CausalStatus, CausalTolerance, CausalConsistencyResult
- Fonctions : _stable_euclidean_norm, _validate_inputs, evaluate_causal_consistency, self_test
- Dépendances internes : aucune détectée

### `kno.diagnostics.conservation`
- Classes : ConservationStatus, ConservationTolerance, ConservationResult, ConservationReport
- Fonctions : _validate_quantity_name, _as_finite_series, _validate_times, evaluate_conservation, evaluate_conservation_report, conservation_residual, relative_conservation_residual, is_conserved, _assert_close, _test_exact_conservation, _test_small_numerical_drift, _test_conservation_violation, _test_zero_reference, _test_zero_reference_violation, _test_residual_functions, _test_report, _test_time_validation, _test_invalid_inputs, run_self_tests
- Dépendances internes : aucune détectée

### `kno.diagnostics.convergence`
- Classes : ConvergenceStatus, ConvergenceTolerance, ConvergenceResult
- Fonctions : _validate_resolutions, _validate_observables, _stable_norm, _stable_rms, _observed_order, evaluate_convergence, self_test
- Dépendances internes : aucune détectée

### `kno.diagnostics.numerical_stability`
- Classes : StabilityStatus, StabilityTolerance, StabilityResult, PerturbationResult, StabilityReport
- Fonctions : _as_numeric_array, _validate_trajectory, _validate_time_array, evaluate_trajectory_stability, evaluate_perturbation_sensitivity, evaluate_stability_report, _test_constant_trajectory, _test_multidimensional_trajectory, _test_amplitude_threshold, _test_step_variation_threshold, _test_non_finite_trajectory, _test_perturbation_amplification, _test_zero_initial_separation, _test_combined_report, _test_time_validation, _test_invalid_inputs, _assert_close, run_self_tests
- Dépendances internes : aucune détectée

### `kno.diagnostics.physical_validity`
- Classes : PhysicalStatus, ConstraintType, PhysicalConstraint, ConstraintResult, PhysicalValidityReport
- Fonctions : _finite_real, _extract_scalar, evaluate_constraint, evaluate_physical_validity, standard_constraints, self_test
- Dépendances internes : aucune détectée

### `kno.experiments.baseline_kerr`
- Classes : BaselineKerrError, KerrBaselineParameters, KerrBaselineResult
- Fonctions : horizon_radii, ergosurface_radius, circular_orbit_angular_velocity, circular_orbit_time_dilation, _equatorial_metric_components, circular_orbit_four_velocity, evaluate_baseline_kerr, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.experiments.companion_only`
- Classes : CompanionExperimentError, CompanionParameters, CompanionExperimentResult
- Fonctions : _finite, total_mass, mass_ratio, symmetric_mass_ratio, orbital_angular_frequency, gravitational_wave_frequency, orbital_period, barycentric_radii, barycentric_radii_and_speeds, neutron_star_compactness, black_hole_schwarzschild_radius, tidal_strength_scale, run_companion_only, run_self_tests
- Dépendances internes : aucune détectée

### `kno.experiments.experiment_runner`
- Classes : ExperimentStatus, ExperimentDefinition, ExperimentExecution, ExperimentReport, ExperimentInterfaceError
- Fonctions : _load_experiment, _validate_parameter_object, run_experiment, run_experiments, list_experiments, inspect_experiment, _test_registry, _test_unknown_experiment, _test_parameter_type_validation, _test_report_properties, _assert_close, run_self_tests
- Dépendances internes : aucune détectée

### `kno.experiments.gw_only`
- Classes : GWExperimentParameters, GWExperimentResult
- Fonctions : _finite, total_mass, symmetric_mass_ratio, chirp_mass, gravitational_wave_angular_frequency, chirp_rate, inspiral_rate, time_to_coalescence, strain_amplitude_scale, accumulated_gw_phase, run_gw_experiment, run_self_tests
- Dépendances internes : aucune détectée

### `kno.experiments.lensing_demo`
- Classes : TrajectoryAudit, CriticalAudit
- Fonctions : _validate_parameters, _positive_finite, _validate_ray_parameters, _validate_trajectory, photon_sphere_radius, critical_impact_parameter, classify_impact_parameter, weak_field_kerr_deflection, _weak_field_reference, audit_equatorial_invariants, _integrate_ray, _capture_confirmed, audit_critical_threshold_behavior, print_header, run_deflection_table, run_single_ray_audit, run_schwarzschild_experiment, run_kerr_experiment, main
- Dépendances internes : kno.propagation.null_geodesics, kno.spacetime.kerr_metric

### `kno.experiments.quantum_decoherence`
- Classes : QuantumDecoherenceExperimentError, QuantumDecoherenceParameters, QuantumDecoherenceResult
- Fonctions : _validate_density_matrix, bell_phi_plus_state, phase_damping_kraus, apply_kraus_channel, _kron_local_operator, apply_local_phase_damping, purity, von_neumann_entropy, _partial_trace_one_qubit, trace_distance, partial_transpose, logarithmic_negativity, quantum_mutual_information, evaluate_quantum_decoherence, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.experiments.redshift_measurement`
- Classes : RedshiftMeasurementError, FrequencyMeasurement, RedshiftMeasurement
- Fonctions : _as_vector, _as_metric, _quadratic_form, _bilinear_form, measure_frequency, measure_redshift, _self_test
- Dépendances internes : aucune détectée

### `kno.experiments.reflected_signal`
- Classes : ReflectionError, ReflectionResult
- Fonctions : _validate_vector, _validate_metric, scalar_product, kerr_radial_outward_unit_normal, specular_reflection, test_reflection_preserves_null_character, test_reflection_conserves_mirror_frequency, test_reflection_reverses_normal_component, test_tangential_component_is_preserved, test_invalid_non_null_photon_is_rejected, test_reflection_in_kerr_metric, test_reflection_with_rotating_mirror
- Dépendances internes : kno.spacetime.kerr_metric

### `kno.experiments.reflected_signal_measurement`
- Classes : ReflectedSignalMeasurementError, ReflectedSignalResult
- Fonctions : zamo_four_velocity, _metric_at, run_reflected_signal_measurement, _self_test
- Dépendances internes : kno.experiments.redshift_measurement, kno.experiments.reflected_signal, kno.propagation.null_geodesics, kno.spacetime.kerr_metric

### `kno.gravitational_waves.gw_observables`
- Classes : GWObservableSummary, PolarizationSummary, SNRResult
- Fonctions : _validate_time_series, sampling_rate, instantaneous_frequency, amplitude_observables, summarize_signal, summarize_polarizations, optimal_snr, self_test
- Dépendances internes : aucune détectée

### `kno.gravitational_waves.gw_propagation`
- Classes : GWPropagationParameters, GWPropagationResult
- Fonctions : _finite_real, flat_spacetime_propagation_time, inverse_distance_strain, cosmological_frequency_redshift, cosmological_period_redshift, cosmological_strain_from_luminosity_distance, evaluate_propagation, self_test
- Dépendances internes : aucune détectée

### `kno.gravitational_waves.memory_effect`
- Classes : MemoryParticle, MemoryResult
- Fonctions : _as_unit_vector, transverse_projector, transverse_traceless_projection, asymptotic_memory_source, memory_tensor, polarization_components, evaluate_memory, self_test
- Dépendances internes : aucune détectée

### `kno.gravitational_waves.tidal_phase`
- Classes : TidalPhaseParameters, TidalPhaseResult
- Fonctions : dimensionless_tidal_deformability, effective_tidal_deformability, velocity_parameter, leading_tidal_phase_correction, evaluate_tidal_phase, corrected_frequency_domain_phase, self_test
- Dépendances internes : aucune détectée

### `kno.gravitational_waves.waveform`
- Classes : WaveformParameters, WaveformSample
- Fonctions : chirp_mass, frequency_at_time, phase_from_frequency, leading_amplitude, polarizations, waveform_sample, generate_waveform, self_test
- Dépendances internes : aucune détectée

### `kno.probes.observer_C`
- Classes : ObserverCPosition, ObserverCKinematics, ObserverCLocalFrame, ObserverC
- Fonctions : kerr_metric, create_observer_C, self_test
- Dépendances internes : aucune détectée

### `kno.probes.probe_A`
- Classes : ProbePosition, ProbeKinematics, ProbeA
- Fonctions : kerr_metric, create_probe_A, self_test
- Dépendances internes : aucune détectée

### `kno.probes.probe_B`
- Classes : ProbeBPosition, ProbeBKinematics, ProbeB
- Fonctions : kerr_metric, create_probe_B, self_test
- Dépendances internes : aucune détectée

### `kno.probes.probe_dynamics`
- Classes : ProbeDynamicsError, ProbeState, DynamicsEvaluation
- Fonctions : _finite_scalar, _finite_vector, _validate_metric, _validate_christoffel, four_velocity_norm, validate_timelike_state, christoffel_acceleration, evaluate_dynamics, geodesic_rhs, forced_rhs_with_metric, minkowski_metric, zero_christoffel, run_self_tests
- Dépendances internes : aucune détectée

### `kno.propagation.null_geodesics`
- Classes : GeodesicError, NullRay
- Fonctions : _sigma, _delta, _validate_positive_finite, _validate_finite, _validate_equatorial_theta, _validate_kerr_parameters, _metric_matrix, _null_residual, _null_tolerance_scale, make_ray_from_impact_parameter, _null_geodesic_rhs, integrate_null_geodesic, weak_field_deflection, _is_outgoing_at_end, _reached_asymptotic_region, compute_deflection, compare_with_weak_field, _self_test
- Dépendances internes : kno.spacetime.kerr_christoffel, kno.spacetime.kerr_metric

### `kno.quantum.bell_correlations`
- Classes : BellCorrelationError, CHSHResult
- Fonctions : _validate_tolerance, validate_two_qubit_density_matrix, _validate_direction, measurement_observable, correlation, chsh_value, correlation_tensor, maximal_chsh_value, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.decoherence`
- Classes : DecoherenceError
- Fonctions : _finite_real, _validate_probability, _validate_tolerance, _as_matrix, validate_density_matrix, _validate_kraus_operators, apply_kraus_channel, phase_damping_operators, amplitude_damping_operators, depolarizing_operators, apply_dephasing, apply_amplitude_damping, apply_depolarizing, purity, coherence_norm, run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.density_matrix`
- Classes : DensityMatrixError
- Fonctions : _validate_tolerance, _as_complex_matrix, _as_complex_vector, validate_density_matrix, normalize_state_vector, density_matrix_from_state, maximally_mixed_state, mixture_of_states, eigenvalues, purity, linear_entropy, von_neumann_entropy, trace_distance, hilbert_schmidt_distance, fidelity, run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.entangled_state`
- Classes : QuantumStateError, BipartiteDimensions, BipartiteState
- Fonctions : _as_complex_array, _validate_tolerance, _coerce_dimensions, validate_density_matrix, partial_trace, reduced_density_matrix, purity, _validated_spectrum, von_neumann_entropy, _validated_pure_state, schmidt_coefficients, pure_state_entanglement_entropy, product_state_ket, bell_state_ket, density_matrix_from_ket, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.logarithmic_negativity`
- Classes : LogarithmicNegativityError
- Fonctions : _validate_tolerance, _validate_dimensions, _as_matrix, validate_density_matrix, validate_bipartite_density_matrix, partial_transpose, trace_norm, negativity, logarithmic_negativity, minimum_partial_transpose_eigenvalue, is_ppt, run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.mutual_information`
- Classes : MutualInformationError, BipartiteDimensions
- Fonctions : _validate_tolerance, _as_complex_matrix, validate_density_matrix, _validate_bipartite_state, partial_trace, von_neumann_entropy, quantum_mutual_information, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.phase_evolution`
- Classes : PhaseEvolutionError
- Fonctions : _finite_real, _validate_tolerance, _as_complex_vector, _as_complex_matrix, validate_state_vector, validate_density_matrix, global_phase_unitary, diagonal_phase_unitary, qubit_phase_unitary, phase_from_frequency, evolve_state_vector, evolve_density_matrix, evolve_qubit_phase, evolve_bipartite_local_phase, apply_global_phase_to_state, density_matrix_from_state, phase_coherence, run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.photon_pairs`
- Classes : PhotonPairError, PhotonPairDimensions, PhotonPairState
- Fonctions : _as_complex_vector, _validate_tolerance, _normalize, computational_basis_state, bell_state, product_state, product_basis_state, reduced_density_matrix, concurrence_pure_state, correlation_z, correlation_x, correlation_y, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.quantum.quantum_channels`
- Classes : QuantumChannelError, QuantumChannel
- Fonctions : _as_complex_matrix, _immutable_complex_matrix, _validate_tolerance, _validate_probability, _validate_subsystem, _validate_density_matrix, _validate_kraus_operators, _is_unitary, apply_kraus_channel, unitary_channel, depolarizing_channel, dephasing_channel, amplitude_damping_channel, apply_local_channel, apply_local_depolarizing_channel, apply_local_dephasing_channel, apply_local_amplitude_damping_channel, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.reconstruction.geometric_reconstruction`
- Classes : GeometricReconstructionError, ReconstructionResult
- Fonctions : _finite_real, _validate_distance_matrix, _validate_coordinates, squared_distance_matrix, distance_matrix_from_coordinates, double_centered_gram_matrix, _spectral_scale, reconstruct_euclidean_geometry, is_euclidean_distance_matrix, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.reconstruction.information_accessibility`
- Classes : InformationAccessibilityError, AccessibilitySummary, InformationLossResult
- Fonctions : _as_finite_array, _validate_mask, summarize_accessibility, select_accessible_channels, accessible_information_fraction, shannon_entropy, compare_information_distributions, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.reconstruction.inverse_problem`
- Classes : InverseProblemError, InverseProblemResult
- Fonctions : _as_finite_vector, _evaluate_forward_model, numerical_jacobian, solve_inverse_problem, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.reconstruction.reconstruction_error`
- Classes : ReconstructionErrorException, ReconstructionErrorResult
- Fonctions : _as_finite_array, residual_vector, mean_absolute_error, root_mean_square_error, maximum_absolute_error, relative_error, normalized_error, weighted_root_mean_square_error, evaluate_reconstruction, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.reconstruction.reliability_threshold`
- Classes : ReliabilityThresholdError, ReliabilityStatus, ReliabilityThreshold, ReliabilityEvaluation
- Fonctions : _read_measurement, evaluate_reliability, _run_self_tests
- Dépendances internes : aucune détectée

### `kno.spacetime.binary_system.black_hole_model`
- Classes : BlackHoleError, BlackHoleParameters, BlackHoleModel
- Fonctions : solar_masses_to_geometric_mass, create_black_hole_from_solar_units, self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.binary_system.neutron_star_model`
- Classes : NeutronStarError, NeutronStarParameters, NeutronStarModel
- Fonctions : solar_masses_to_geometric_mass, kilometres_to_geometric_length, geometric_density_to_si, create_neutron_star_from_solar_units, self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.covariant_derivative`
- Classes : aucune
- Fonctions : validate_point, validate_metric_matrix, evaluate_metric, default_step, validate_steps, metric_derivatives, christoffel_symbols, covariant_derivative_vector, covariant_derivative_covector, covariant_derivative_tensor2, metric_compatibility_residual, verify_metric_compatibility, make_kerr_metric_function, make_perturbed_metric_function, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.curvature_invariants`
- Classes : CurvatureInvariants
- Fonctions : sigma, validate_kerr_point, ricci_scalar, ricci_tensor_squared, kretschmann_scalar, curvature_invariants, curvature_from_kerr, verify_vacuum_ricci, verify_schwarzschild_limit, verify_asymptotic_decay, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.geodesics`
- Classes : GeodesicError, GeodesicSettings, GeodesicState
- Fonctions : metric_derivatives, christoffel_symbols, geodesic_acceleration, geodesic_rhs, four_velocity_norm, normalization_error, conserved_energy, conserved_angular_momentum, radial_potential_kerr, validate_initial_state, minkowski_metric, self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.horizon_geometry`
- Classes : HorizonGeometry
- Fonctions : validate_parameters, dimensionless_spin, extremality_parameter, is_extremal, outer_horizon_radius, inner_horizon_radius, horizon_separation, delta_function, stationary_limit_radius, is_inside_ergoregion, horizon_area, horizon_angular_velocity, horizon_surface_gravity, horizon_geometry, verify_horizon_roots, verify_area_identity, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.kerr_christoffel`
- Classes : ChristoffelError
- Fonctions : _validate_params, _validate_scalar, _validate_coordinates, _validate_eps, _metric_at, _inverse_metric_at, _validate_inverse, numerical_christoffel, christoffel_at_point, verify_christoffel_symmetry, _self_test
- Dépendances internes : kno.spacetime.kerr_metric

### `kno.spacetime.kerr_metric`
- Classes : KerrParameters, KerrMetric
- Fonctions : sigma, delta, outer_horizon_radius, inner_horizon_radius, ergosurface_radius, metric, inverse_metric, lapse_squared, frame_dragging_angular_velocity, metric_determinant, verify_metric_inverse, verify_determinant, verify_symmetry, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.perturbed_metric`
- Classes : PerturbationModel, PerturbedKerrMetric
- Fonctions : _validate_coordinates, validate_perturbation, zero_perturbation, _validate_metric_matrix, perturbed_metric, metric_from_model, perturbation_tensor, inverse_perturbed_metric, verify_perturbation_symmetry, verify_zero_limit, verify_inverse, verify_lorentzian_signature, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.riemann_tensor`
- Classes : RiemannTensorCalculator
- Fonctions : validate_metric_matrix, validate_point, default_step, metric_derivative, metric_first_derivatives, christoffel_symbols, verify_christoffel_symmetry, christoffel_derivative, riemann_tensor, lower_first_riemann_index, ricci_tensor_from_riemann, ricci_scalar_from_riemann, kretschmann_from_riemann, verify_antisymmetry_last_pair, verify_first_bianchi, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.tidal_tensor`
- Classes : TidalTensorCalculator
- Fonctions : validate_vector, validate_metric, validate_riemann, metric_norm, normalize_timelike_velocity, verify_timelike_normalization, lower_first_riemann_index, tidal_tensor_covariant, tidal_tensor_mixed, spatial_projector, project_tidal_tensor, verify_tidal_symmetry, tidal_trace, verify_tidal_orthogonality, spatial_eigenvalues, _self_test
- Dépendances internes : aucune détectée

### `kno.spacetime.weyl_tensor`
- Classes : WeylTensorError
- Fonctions : _validate_metric, _validate_riemann, weyl_tensor_from_riemann, weyl_squared, weyl_diagnostics, _self_test
- Dépendances internes : aucune détectée

## 3. Imports internes non résolus

- Aucun import interne non résolu détecté.

## 4. Noms définis dans plusieurs modules

- `BipartiteDimensions` : kno.quantum.entangled_state, kno.quantum.mutual_information
- `GeodesicError` : kno.propagation.null_geodesics, kno.spacetime.geodesics
- `SNRResult` : kno.communication.snr, kno.gravitational_waves.gw_observables
- `_as_complex_matrix` : kno.quantum.density_matrix, kno.quantum.mutual_information, kno.quantum.phase_evolution, kno.quantum.quantum_channels
- `_as_complex_vector` : kno.quantum.density_matrix, kno.quantum.phase_evolution, kno.quantum.photon_pairs
- `_as_finite_array` : kno.communication.snr, kno.reconstruction.information_accessibility, kno.reconstruction.reconstruction_error
- `_as_matrix` : kno.quantum.decoherence, kno.quantum.logarithmic_negativity
- `_as_metric` : kno.communication.causal_accessibility, kno.experiments.redshift_measurement
- `_as_vector` : kno.communication.causal_accessibility, kno.experiments.redshift_measurement
- `_assert_close` : kno.diagnostics.conservation, kno.diagnostics.numerical_stability, kno.experiments.experiment_runner
- `_finite` : kno.experiments.companion_only, kno.experiments.gw_only
- `_finite_real` : kno.diagnostics.physical_validity, kno.gravitational_waves.gw_propagation, kno.quantum.decoherence, kno.quantum.phase_evolution, kno.reconstruction.geometric_reconstruction
- `_finite_scalar` : kno.communication.causal_accessibility, kno.probes.probe_dynamics
- `_finite_vector` : kno.communication.signal_delay, kno.probes.probe_dynamics
- `_metric_at` : kno.experiments.reflected_signal_measurement, kno.spacetime.kerr_christoffel
- `_nonnegative_finite` : kno.communication.optical_link, kno.communication.signal_attenuation
- `_positive_finite` : kno.communication.optical_link, kno.communication.signal_attenuation, kno.communication.signal_delay, kno.experiments.lensing_demo
- `_run_self_tests` : kno.communication.causal_accessibility, kno.communication.optical_link, kno.communication.redshift, kno.communication.signal_attenuation, kno.communication.signal_delay, kno.communication.snr, kno.experiments.baseline_kerr, kno.experiments.quantum_decoherence, kno.quantum.bell_correlations, kno.quantum.entangled_state, kno.quantum.mutual_information, kno.quantum.photon_pairs, kno.quantum.quantum_channels, kno.reconstruction.geometric_reconstruction, kno.reconstruction.information_accessibility, kno.reconstruction.inverse_problem, kno.reconstruction.reconstruction_error, kno.reconstruction.reliability_threshold
- `_self_test` : kno.experiments.redshift_measurement, kno.experiments.reflected_signal_measurement, kno.propagation.null_geodesics, kno.spacetime.covariant_derivative, kno.spacetime.curvature_invariants, kno.spacetime.horizon_geometry, kno.spacetime.kerr_christoffel, kno.spacetime.kerr_metric, kno.spacetime.perturbed_metric, kno.spacetime.riemann_tensor, kno.spacetime.tidal_tensor, kno.spacetime.weyl_tensor
- `_test_invalid_inputs` : kno.diagnostics.conservation, kno.diagnostics.numerical_stability
- `_test_time_validation` : kno.diagnostics.conservation, kno.diagnostics.numerical_stability
- `_unit_interval` : kno.communication.optical_link, kno.communication.signal_attenuation
- `_validate_coordinates` : kno.reconstruction.geometric_reconstruction, kno.spacetime.kerr_christoffel, kno.spacetime.perturbed_metric
- `_validate_density_matrix` : kno.experiments.quantum_decoherence, kno.quantum.quantum_channels
- `_validate_kraus_operators` : kno.quantum.decoherence, kno.quantum.quantum_channels
- `_validate_metric` : kno.communication.redshift, kno.communication.signal_delay, kno.experiments.reflected_signal, kno.probes.probe_dynamics, kno.spacetime.weyl_tensor
- `_validate_probability` : kno.quantum.decoherence, kno.quantum.quantum_channels
- `_validate_tolerance` : kno.communication.redshift, kno.quantum.bell_correlations, kno.quantum.decoherence, kno.quantum.density_matrix, kno.quantum.entangled_state, kno.quantum.logarithmic_negativity, kno.quantum.mutual_information, kno.quantum.phase_evolution, kno.quantum.photon_pairs, kno.quantum.quantum_channels
- `_validate_trajectory` : kno.diagnostics.numerical_stability, kno.experiments.lensing_demo
- `apply_kraus_channel` : kno.experiments.quantum_decoherence, kno.quantum.decoherence, kno.quantum.quantum_channels
- `chirp_mass` : kno.binary_system.inspiral, kno.experiments.gw_only, kno.gravitational_waves.waveform
- `christoffel_symbols` : kno.spacetime.covariant_derivative, kno.spacetime.geodesics, kno.spacetime.riemann_tensor
- `default_step` : kno.spacetime.covariant_derivative, kno.spacetime.riemann_tensor
- `density_matrix_from_state` : kno.quantum.density_matrix, kno.quantum.phase_evolution
- `ergosurface_radius` : kno.experiments.baseline_kerr, kno.spacetime.kerr_metric
- `four_velocity_norm` : kno.probes.probe_dynamics, kno.spacetime.geodesics
- `geodesic_rhs` : kno.probes.probe_dynamics, kno.spacetime.geodesics
- `gravitational_wave_frequency` : kno.binary_system.inspiral, kno.experiments.companion_only
- `inner_horizon_radius` : kno.spacetime.horizon_geometry, kno.spacetime.kerr_metric
- `kerr_metric` : kno.probes.observer_C, kno.probes.probe_A, kno.probes.probe_B
- `logarithmic_negativity` : kno.experiments.quantum_decoherence, kno.quantum.logarithmic_negativity
- `lower_first_riemann_index` : kno.spacetime.riemann_tensor, kno.spacetime.tidal_tensor
- `metric_derivatives` : kno.spacetime.covariant_derivative, kno.spacetime.geodesics
- `minkowski_metric` : kno.probes.probe_dynamics, kno.spacetime.geodesics
- `outer_horizon_radius` : kno.spacetime.horizon_geometry, kno.spacetime.kerr_metric
- `partial_trace` : kno.quantum.entangled_state, kno.quantum.mutual_information
- `partial_transpose` : kno.experiments.quantum_decoherence, kno.quantum.logarithmic_negativity
- `phase_from_frequency` : kno.gravitational_waves.waveform, kno.quantum.phase_evolution
- `purity` : kno.experiments.quantum_decoherence, kno.quantum.decoherence, kno.quantum.density_matrix, kno.quantum.entangled_state
- `quantum_mutual_information` : kno.experiments.quantum_decoherence, kno.quantum.mutual_information
- `reduced_density_matrix` : kno.quantum.entangled_state, kno.quantum.photon_pairs
- `run_self_tests` : kno.diagnostics.conservation, kno.diagnostics.numerical_stability, kno.experiments.companion_only, kno.experiments.experiment_runner, kno.experiments.gw_only, kno.probes.probe_dynamics, kno.quantum.decoherence, kno.quantum.density_matrix, kno.quantum.logarithmic_negativity, kno.quantum.phase_evolution
- `self_test` : kno.binary_system.disruption_limit, kno.binary_system.inspiral, kno.binary_system.orbital_dynamics, kno.binary_systemtidal_deformation, kno.diagnostics.causal_consistency, kno.diagnostics.convergence, kno.diagnostics.physical_validity, kno.gravitational_waves.gw_observables, kno.gravitational_waves.gw_propagation, kno.gravitational_waves.memory_effect, kno.gravitational_waves.tidal_phase, kno.gravitational_waves.waveform, kno.probes.observer_C, kno.probes.probe_A, kno.probes.probe_B, kno.spacetime.binary_system.black_hole_model, kno.spacetime.binary_system.neutron_star_model, kno.spacetime.geodesics
- `sigma` : kno.spacetime.curvature_invariants, kno.spacetime.kerr_metric
- `solar_masses_to_geometric_mass` : kno.binary_system.orbital_dynamics, kno.spacetime.binary_system.black_hole_model, kno.spacetime.binary_system.neutron_star_model
- `symmetric_mass_ratio` : kno.binary_system.inspiral, kno.experiments.companion_only, kno.experiments.gw_only
- `time_to_coalescence` : kno.binary_system.inspiral, kno.experiments.gw_only
- `total_mass` : kno.binary_system.inspiral, kno.experiments.companion_only, kno.experiments.gw_only
- `trace_distance` : kno.experiments.quantum_decoherence, kno.quantum.density_matrix
- `validate_density_matrix` : kno.quantum.decoherence, kno.quantum.density_matrix, kno.quantum.entangled_state, kno.quantum.logarithmic_negativity, kno.quantum.mutual_information, kno.quantum.phase_evolution
- `validate_metric_matrix` : kno.spacetime.covariant_derivative, kno.spacetime.riemann_tensor
- `validate_point` : kno.spacetime.covariant_derivative, kno.spacetime.riemann_tensor
- `verify_christoffel_symmetry` : kno.spacetime.kerr_christoffel, kno.spacetime.riemann_tensor
- `von_neumann_entropy` : kno.experiments.quantum_decoherence, kno.quantum.density_matrix, kno.quantum.entangled_state, kno.quantum.mutual_information

## 5. Registre des expériences

- **E0** : `kno.experiments.baseline_kerr.run_baseline_kerr` | paramètres `KerrBaselineParameters` | module=présent | fonction=ABSENTE | classe=présente
- **E1** : `kno.experiments.companion_only.run_companion_only` | paramètres `CompanionParameters` | module=présent | fonction=présente | classe=présente
- **E2** : `kno.experiments.gw_only.run_gw_experiment` | paramètres `GWExperimentParameters` | module=présent | fonction=présente | classe=présente
- **E3** : `kno.experiments.quantum_decoherence.run_quantum_decoherence` | paramètres `QuantumDecoherenceParameters` | module=présent | fonction=ABSENTE | classe=présente
- **E4** : `kno.experiments.coupled_system.run_coupled_system` | paramètres `CoupledSystemParameters` | module=ABSENT | fonction=ABSENTE | classe=ABSENTE

## 6. Modules sans fonctions ou classes publiques détectées

- Aucun.

## 7. Limites de cet audit

- Les imports dynamiques et les dépendances construites à l'exécution peuvent échapper à l'analyse.
- La présence d'une fonction ne prouve pas sa compatibilité avec les autres modules.
- Les contrats physiques, unités, conventions et transferts de résultats nécessitent une analyse sémantique.
- Aucun résultat physique n'est déclaré validé par ce rapport.
