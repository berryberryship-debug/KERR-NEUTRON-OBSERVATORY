mkdir -p src/kno/tests

cat > src/kno/tests/audit_kerr_trajectories.py <<'PY'
import numpy as np

from src.kno.probes.trajectories import (
    TrajectoryParameters,
    outer_horizon_radius,
    integrate_stationary_probe,
    integrate_infall_probe,
    integrate_circular_probe,
)


# ------------------------------------------------------------
# Paramètres physiques : unités géométrisées G = c = 1
# ------------------------------------------------------------

M = 1.0
A_SPIN = 0.5


# ------------------------------------------------------------
# Métrique analytique de Kerr en coordonnées BL
# Ordre : (t, r, theta, phi)
# Signature : (-,+,+,+)
# ------------------------------------------------------------

def kerr_metric(position):
    _, r, theta, _ = np.asarray(position, dtype=float)

    a = A_SPIN
    sigma = r**2 + a**2 * np.cos(theta)**2
    delta = r**2 - 2.0 * M * r + a**2
    sin2 = np.sin(theta)**2

    if abs(delta) < 1e-14:
        raise ValueError("Métrique singulière à l'horizon.")

    g = np.zeros((4, 4), dtype=float)

    g[0, 0] = -(1.0 - 2.0 * M * r / sigma)
    g[0, 3] = -2.0 * M * a * r * sin2 / sigma
    g[3, 0] = g[0, 3]

    g[1, 1] = sigma / delta
    g[2, 2] = sigma

    g[3, 3] = sin2 * (
        r**2 + a**2
        + 2.0 * M * a**2 * r * sin2 / sigma
    )

    return g


def report(name, values):
    print(f"\n--- {name} ---")
    for key, value in values.items():
        print(f"{key:32s}: {value}")


# ============================================================
# SONDE A — STATIONNAIRE ACCÉLÉRÉE
# ============================================================

r_A = 8.0
theta_A = np.pi / 2.0
position_A = np.array([0.0, r_A, theta_A, 0.0])

params_A = TrajectoryParameters(
    step_size=0.02,
    steps=20,
    derivative_step=1e-5,
    norm_tolerance=1e-7,
)

g_A = kerr_metric(position_A)
expected_ut_A = 1.0 / np.sqrt(-g_A[0, 0])

probe_A = integrate_stationary_probe(
    initial_position=position_A,
    metric_function=kerr_metric,
    mass=M,
    spin=A_SPIN,
    parameters=params_A,
)

dt_dtau_A = np.diff(probe_A.positions[:, 0]) / np.diff(
    probe_A.proper_time
)

report("SONDE A", {
    "statut": probe_A.status,
    "échantillons": probe_A.sample_count,
    "écart maximal r": float(
        np.max(np.abs(probe_A.positions[:, 1] - r_A))
    ),
    "écart maximal theta": float(
        np.max(np.abs(probe_A.positions[:, 2] - theta_A))
    ),
    "u^t théorique": expected_ut_A,
    "u^t numérique moyen": float(np.mean(dt_dtau_A)),
    "erreur normalisation max": probe_A.maximum_normalization_error,
    "accélération propre initiale": float(
        probe_A.proper_acceleration[0]
    ),
})


# ============================================================
# SONDE B — CHUTE LIBRE DEPUIS LE REPOS COORDONNÉ
# ============================================================

r_B = 10.0
position_B = np.array([0.0, r_B, np.pi / 2.0, 0.0])

g_B = kerr_metric(position_B)

# Observateur initialement immobile dans les coordonnées BL.
# Cette condition définit une vitesse initiale temporelle
# normalisée, mais pas une trajectoire stationnaire géodésique.

velocity_B = np.array([
    1.0 / np.sqrt(-g_B[0, 0]),
    0.0,
    0.0,
    0.0,
])

r_plus = outer_horizon_radius(M, A_SPIN)
stop_B = r_plus + 0.5

params_B = TrajectoryParameters(
    step_size=0.02,
    steps=1200,
    derivative_step=1e-5,
    stop_radius=stop_B,
    norm_tolerance=1e-7,
)

probe_B = integrate_infall_probe(
    initial_position=position_B,
    initial_velocity=velocity_B,
    metric_function=kerr_metric,
    mass=M,
    spin=A_SPIN,
    parameters=params_B,
)

report("SONDE B", {
    "statut": probe_B.status,
    "échantillons": probe_B.sample_count,
    "horizon extérieur": r_plus,
    "rayon d'arrêt demandé": stop_B,
    "rayon final": float(probe_B.final_position[1]),
    "erreur normalisation max": probe_B.maximum_normalization_error,
    "dérive énergie absolue": probe_B.maximum_energy_drift,
    "dérive Lz absolue": probe_B.maximum_angular_momentum_drift,
    "dérive Carter absolue": probe_B.maximum_carter_drift,
})


# ============================================================
# SONDE C — ORBITE CIRCULAIRE ÉQUATORIALE
# ============================================================

r_C = 8.0

params_C = TrajectoryParameters(
    step_size=0.02,
    steps=400,
    derivative_step=1e-5,
    norm_tolerance=1e-7,
)

probe_C = integrate_circular_probe(
    radius=r_C,
    metric_function=kerr_metric,
    mass=M,
    spin=A_SPIN,
    parameters=params_C,
    orientation=1,
)

t_C = probe_C.positions[:, 0]
phi_C = probe_C.positions[:, 3]

omega_numeric = np.diff(phi_C) / np.diff(t_C)

omega_theoretical = (
    np.sqrt(M) /
    (r_C**1.5 + A_SPIN * np.sqrt(M))
)

report("SONDE C", {
    "statut": probe_C.status,
    "échantillons": probe_C.sample_count,
    "rayon initial": r_C,
    "rayon final": float(probe_C.final_position[1]),
    "dérive radiale maximale": float(
        np.max(np.abs(probe_C.positions[:, 1] - r_C))
    ),
    "écart équatorial maximal": float(
        np.max(np.abs(probe_C.positions[:, 2] - np.pi / 2.0))
    ),
    "Omega théorique": omega_theoretical,
    "Omega numérique moyen": float(np.mean(omega_numeric)),
    "erreur normalisation max": probe_C.maximum_normalization_error,
    "dérive énergie absolue": probe_C.maximum_energy_drift,
    "dérive Lz absolue": probe_C.maximum_angular_momentum_drift,
    "dérive Carter absolue": probe_C.maximum_carter_drift,
})


print("\n=== FIN DU BANC DE TEST KERR ===")
PY

python -m py_compile src/kno/tests/audit_kerr_trajectories.py
python src/kno/tests/audit_kerr_trajectories.py
