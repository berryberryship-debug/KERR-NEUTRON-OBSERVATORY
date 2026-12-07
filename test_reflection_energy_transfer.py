
"""Tests scientifiques de référence pour la réflexion photon-miroir dans Kerr.

Contrôles cinématiques, conservation quadrivectorielle, couche de masse,
réflexion normale et identité énergétique de Killing.

Exécution depuis la racine du dépôt :
PYTHONPATH=src python -m pytest -v tests/test_reflection_energy_transfer.py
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


def collision_for_velocity(experiment, index):
    """Reconstruit l'état du miroir et la collision pour une vitesse donnée."""
    velocity = experiment["VELOCITIES"][index]
    gamma = 1.0 / np.sqrt(1.0 - velocity**2)

    g = experiment["g_mirror"]
    u_zamo = experiment["u_zamo"]
    e_radial = experiment["e_radial"]

    mirror_velocity = gamma * (u_zamo + velocity * e_radial)
    normal = gamma * (e_radial + velocity * u_zamo)

    collision = experiment["finite_mass_reflection"](
        g,
        experiment["p_in"],
        mirror_velocity,
        normal,
    )

    return g, mirror_velocity, collision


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

    assert np.all(np.isfinite(residuals)), (
        f"Résidu non fini à l'index {index}"
    )
    assert np.max(np.abs(residuals)) < 1e-9, (
        f"Défaut de conservation 4-impulsion : {residuals}"
    )


@pytest.mark.parametrize("index", range(4))
def test_couche_de_masse_du_miroir(experiment, index):
    result = experiment["results"][index]
    target_m2 = experiment["MIRROR_MASS"] ** 2

    # Signature (-,+,+,+) : -g(P,P) = M² > 0.
    assert result["mass_squared_in"] == pytest.approx(
        target_m2, abs=1e-8
    )
    assert result["mass_squared_out"] == pytest.approx(
        target_m2, abs=1e-8
    )
    assert abs(result["mass_shell_residual"]) < 1e-8


@pytest.mark.parametrize("index", range(4))
def test_couche_de_masse_reconstruite_independamment(experiment, index):
    """Reconstruit le quadrivecteur final par conservation de l'impulsion."""
    g, mirror_velocity, collision = collision_for_velocity(
        experiment, index
    )

    mass = experiment["MIRROR_MASS"]
    photon_in = experiment["p_in"]
    photon_out = collision["photon_out"]

    mirror_momentum_out = (
        mass * mirror_velocity + photon_in - photon_out
    )

    invariant_mass_squared = -float(
        np.dot(mirror_momentum_out, g @ mirror_momentum_out)
    )

    assert np.isfinite(invariant_mass_squared)
    assert invariant_mass_squared == pytest.approx(
        mass**2, rel=1e-9, abs=1e-8
    ), "Le quadrivecteur final du miroir ne respecte pas sa couche de masse"


@pytest.mark.parametrize("index", range(4))
def test_nullite_du_photon_sortant(experiment, index):
    result = experiment["results"][index]

    assert np.isfinite(result["null_residual_out"])
    assert abs(result["null_residual_out"]) < 1e-9, (
        "Le photon sortant n'est pas de genre nul"
    )


@pytest.mark.parametrize("index", range(4))
def test_reflexion_ideale_dans_le_referentiel_du_miroir(
    experiment, index
):
    result = experiment["results"][index]

    assert result["ideal_mirror_frame_ratio"] == pytest.approx(
        1.0, rel=1e-9, abs=1e-9
    ), "Le ratio de fréquence propre de la réflexion idéale n'est pas unitaire"


@pytest.mark.parametrize("index", range(4))
def test_formule_analytique_du_recul_materiel(experiment, index):
    """Contrôle de régression de la formule analytique implémentée."""
    _, _, collision = collision_for_velocity(experiment, index)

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
def test_sens_physique_de_la_reflexion(experiment, index):
    """Vérifie l'inversion de la composante normale du photon."""
    g, _, collision = collision_for_velocity(experiment, index)

    photon_in = experiment["p_in"]
    photon_out = collision["photon_out"]

    normal_velocity = experiment["VELOCITIES"][index]
    gamma = 1.0 / np.sqrt(1.0 - normal_velocity**2)

    normal = gamma * (
        experiment["e_radial"]
        + normal_velocity * experiment["u_zamo"]
    )

    proj_in = float(np.dot(g @ photon_in, normal))
    proj_out = float(np.dot(g @ photon_out, normal))

    assert np.isfinite(proj_in)
    assert np.isfinite(proj_out)
    assert proj_in * proj_out < 0.0, (
        "La composante normale n'a pas changé de signe lors de la réflexion"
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
    ), "Violation de l'identité énergétique de Killing"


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
