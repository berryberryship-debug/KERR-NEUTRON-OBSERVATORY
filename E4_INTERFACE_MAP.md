# E4 — Cartographie des interfaces physiques

> Extraction statique des contrats Python. Les couplages physiques ne sont pas présumés.

## E0 — `baseline_kerr.py`

### Classe `KerrBaselineParameters`
Physical parameters defining the baseline Kerr scenario.
- `mass: float`
- `dimensionless_spin: float`
- `radius: float`
- `prograde: bool = True`
- `theta: float = math.pi / 2.0`

### Classe `KerrBaselineResult`
Computed observables for the baseline Kerr scenario.
- `mass: float`
- `spin_parameter: float`
- `dimensionless_spin: float`
- `radius: float`
- `horizon_outer: float`
- `horizon_inner: float`
- `ergosurface_radius: float`
- `angular_velocity: float`
- `time_dilation_factor: float`
- `four_velocity: tuple[float, float, float, float]`
- `normalization_residual: float`
- `orbit_direction: str`
- `outside_outer_horizon: bool`

### Fonction `evaluate_baseline_kerr`
```python
def evaluate_baseline_kerrparameters: KerrBaselineParameters -> KerrBaselineResult: ...
```
Evaluate the isolated Kerr baseline scenario.

The selected circular orbit must lie outside the outer
event horizon. This routine does not require it to be stable.

## E1 — `companion_only.py`

### Classe `CompanionParameters`
- `black_hole_mass: float`
- `neutron_star_mass: float`
- `neutron_star_radius: float`
- `separation: float`
- `dimensionless_spin: float = 0.0`

### Classe `CompanionExperimentResult`
- `black_hole_mass: float`
- `neutron_star_mass: float`
- `neutron_star_radius: float`
- `separation: float`
- `dimensionless_spin: float`
- `total_mass: float`
- `mass_ratio: float`
- `symmetric_mass_ratio: float`
- `orbital_angular_frequency: float`
- `gravitational_wave_frequency: float`
- `orbital_period: float`
- `black_hole_barycentric_radius: float`
- `neutron_star_barycentric_radius: float`
- `black_hole_orbital_speed: float`
- `neutron_star_orbital_speed: float`
- `neutron_star_compactness: float`
- `black_hole_schwarzschild_radius: float`
- `tidal_strength_at_neutron_star: float`

### Fonction `run_companion_only`
```python
def run_companion_onlyparameters: CompanionParameters -> CompanionExperimentResult: ...
```

## E2 — `gw_only.py`

### Classe `GWExperimentParameters`
- `black_hole_mass: float`
- `neutron_star_mass: float`
- `frequency: float`
- `distance: float`
- `separation: Optional[float] = None`

### Classe `GWExperimentResult`
- `black_hole_mass: float`
- `neutron_star_mass: float`
- `total_mass: float`
- `symmetric_mass_ratio: float`
- `chirp_mass: float`
- `frequency: float`
- `distance: float`
- `separation: Optional[float]`
- `gravitational_wave_angular_frequency: float`
- `chirp_rate: float`
- `inspiral_rate: Optional[float]`
- `strain_amplitude_scale: float`
- `time_to_coalescence: Optional[float]`

### Fonction `run_gw_experiment`
```python
def run_gw_experimentparameters: GWExperimentParameters -> GWExperimentResult: ...
```
Run the standalone leading-order gravitational-wave calculation.

## E3 — `quantum_decoherence.py`

### Classe `QuantumDecoherenceParameters`
Parameters defining the local decoherence experiment.
- `decoherence_probability: float`

### Classe `QuantumDecoherenceResult`
Observables computed before and after local decoherence.
- `decoherence_probability: float`
- `initial_density_matrix: np.ndarray`
- `final_density_matrix: np.ndarray`
- `initial_purity: float`
- `final_purity: float`
- `initial_entropy: float`
- `final_entropy: float`
- `trace_distance: float`
- `initial_logarithmic_negativity: float`
- `final_logarithmic_negativity: float`
- `initial_mutual_information: float`
- `final_mutual_information: float`

### Fonction `evaluate_quantum_decoherence`
```python
def evaluate_quantum_decoherenceparameters: QuantumDecoherenceParameters -> QuantumDecoherenceResult: ...
```
Evaluate the Bell-state local-decoherence experiment.
