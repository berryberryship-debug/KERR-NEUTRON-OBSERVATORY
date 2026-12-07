"""Tests scientifiques de référence pour la réflexion photon-miroir dans Kerr.

Exécution depuis la racine du dépôt :
PYTHONPATH=src python -m pytest -q tests/test_reflection_energy_transfer.py
"""

from pathlib import Path
import runpy

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit_transfert_energetique_reflexion.py"


@pytest.fixture(scope="module")
def experiment():
    """Exécute l'audit de référence une seule fois."""
    if not AUDIT.is_file():
        pytest.fail(f"Script d'audit introuvable : {AUDIT}")

    return runpy.run_path(str(AUDIT))


def test_audit_couvre_les_quatre_vitesses(experiment):
    assert tuple(experiment["VELOCITIES"]) == (-0.1, 0.0, 0.1, 0.2)
    assert len(experiment["results"]) == 4


@pytest.mark.parametrize("index", range(4))
def test_conservation_quadrivectorielle(experiment, index):
    result = experiment["results"][index]

    residuals = np.array([
        result["four_residual_t"],
        result["four_residual_r"],
        result["four_residual_theta"],
        result["four_residual_phi"],
    ])

    assert np.all(np.isfinite(residuals))
    assert np.max(np.abs(residuals)) < 1e-9


@pytest.mark.parametrize("index", range(4))
def test_couche_de_masse_du_miroir(experiment, index):
    result = experiment["results"][index]
    mass = experiment["MIRROR_MASS"]

    assert result["mass_squared_in"] == pytest.approx(
        mass**2, abs=1e-9
    )
    assert result["mass_squared_out"] == pytest.approx(
        mass**2, abs=1e-8
    )
    assert abs(result["mass_shell_residual"]) < 1e-8


@pytest.mark.parametrize("index", range(4))
def test_nullite_du_photon_sortant(experiment, index):
    result = experiment["results"][index]

    assert np.isfinite(result["null_residual_out"])
    assert abs(result["null_residual_out"]) < 1e-9


@pytest.mark.parametrize("index", range(4))
def test_reflexion_ideale_dans_le_referentiel_du_miroir(
    experiment, index
):
    result = experiment["results"][index]

    assert result["ideal_mirror_frame_ratio"] == pytest.approx(
        1.0, rel=1e-9, abs=1e-9
    )


@pytest.mark.parametrize("index", range(4))
def test_formule_analytique_du_recul_materiel(experiment, index):
    velocity = experiment["VELOCITIES"][index]
    gamma = 1.0 / np.sqrt(1.0 - velocity**2)

    g = experiment["g_mirror"]
    u_zamo = experiment["u_zamo"]
    e_radial = experiment["e_radial"]
    photon_in = experiment["p_in"]

    mirror_velocity = gamma * (u_zamo + velocity * e_radial)
    normal = gamma * (e_radial + velocity * u_zamo)

    collision = experiment["finite_mass_reflection"](
        g, photon_in, mirror_velocity, normal
    )

    epsilon_in = collision["epsilon_in"]
    epsilon_out = collision["epsilon_out"]
    mu_squared = collision["mu_squared"]
    mass = experiment["MIRROR_MASS"]

    expected = (
        mass * epsilon_in
        / (mass + 2.0 * epsilon_in * mu_squared)
    )

    assert epsilon_out == pytest.approx(
        expected, rel=1e-11, abs=1e-12
    )

    result = experiment["results"][index]

    assert result["mirror_frame_ratio"] == pytest.approx(
        epsilon_out / epsilon_in,
        rel=1e-10,
        abs=1e-11,
    )


@pytest.mark.parametrize("index", range(4))
def test_identite_energetique_de_killing(experiment, index):
    """Vérifie ΔE = α Δν_ZAMO + ω ΔLz au point de collision."""

    result = experiment["results"][index]
    g = experiment["g_mirror"]

    omega = -g[0, 3] / g[3, 3]

    lapse_squared = -(
        g[0, 0]
        + 2.0 * omega * g[0, 3]
        + omega**2 * g[3, 3]
    )

    assert lapse_squared > 0.0

    lapse = np.sqrt(lapse_squared)
    frequency_in = experiment["frequency_zamo_in"]

    delta_frequency = frequency_in * (
        result["doppler_material"] - 1.0
    )

    reconstructed_delta_energy = (
        lapse * delta_frequency
        + omega * result["delta_L_material"]
    )

    assert result["delta_E_material"] == pytest.approx(
        reconstructed_delta_energy,
        rel=1e-9,
        abs=1e-9,
    )


@pytest.mark.parametrize("index", range(4))
def test_observables_finies(experiment, index):
    result = experiment["results"][index]

    keys = (
        "E_ratio_material",
        "E_ratio_ideal",
        "receiver_frequency_material",
        "receiver_frequency_ideal",
    )

    for key in keys:
        assert np.isfinite(result[key]), f"{key} n'est pas fini"
