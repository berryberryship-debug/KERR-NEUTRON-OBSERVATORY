
# -*- coding: utf-8 -*-

"""
Tests analytiques des corrélations de Bell et de l'inégalité CHSH.

Module testé :
    src/kno/quantum/bell_correlations.py

Périmètre :
    - validation des états à deux qubits ;
    - matrices de Pauli ;
    - observables projectifs ;
    - corrélations E(a,b) ;
    - expression CHSH ;
    - tenseur de corrélation ;
    - critère de Horodecki ;
    - borne locale et borne de Tsirelson ;
    - stabilité et tolérances numériques.

Ces tests concernent des mesures projectives idéales.
Ils ne modélisent pas les inefficacités instrumentales.
"""

import numpy as np
import pytest

from kno.quantum.bell_correlations import (
    BellCorrelationError,
    CHSHResult,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    chsh_value,
    correlation,
    correlation_tensor,
    maximal_chsh_value,
    measurement_observable,
    validate_two_qubit_density_matrix,
)


TOL = 1e-10
TSIRELSON = 2.0 * np.sqrt(2.0)


# ---------------------------------------------------------------------
# 1. États quantiques de référence
# ---------------------------------------------------------------------

def bell_phi_plus():
    ket = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return np.outer(ket, ket.conj())


def bell_phi_minus():
    ket = np.array(
        [1.0, 0.0, 0.0, -1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return np.outer(ket, ket.conj())


def bell_psi_plus():
    ket = np.array(
        [0.0, 1.0, 1.0, 0.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return np.outer(ket, ket.conj())


def bell_psi_minus():
    ket = np.array(
        [0.0, 1.0, -1.0, 0.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return np.outer(ket, ket.conj())


def product_state_00():
    ket = np.array(
        [1.0, 0.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    return np.outer(ket, ket.conj())


def maximally_mixed_state():
    return np.eye(4, dtype=np.complex128) / 4.0


def unit_vector(x, y, z):
    vector = np.array([x, y, z], dtype=float)
    return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------------
# 2. Validation des matrices de densité
# ---------------------------------------------------------------------

def test_valid_bell_density_matrix_is_accepted():
    rho = bell_phi_plus()

    validated = validate_two_qubit_density_matrix(rho)

    assert validated.shape == (4, 4)
    assert np.allclose(validated, rho)
    assert np.trace(validated) == pytest.approx(1.0)


def test_validation_returns_defensive_copy():
    rho = bell_phi_plus()

    validated = validate_two_qubit_density_matrix(rho)
    validated[0, 0] = 0.0

    assert not np.array_equal(validated, rho)
    assert rho[0, 0] == pytest.approx(0.5)


def test_nearly_hermitian_density_matrix_is_symmetrized():
    rho = product_state_00()
    rho[0, 1] = 1e-12

    validated = validate_two_qubit_density_matrix(rho)

    assert np.allclose(
        validated,
        validated.conj().T,
        atol=TOL,
    )


def test_non_hermitian_density_matrix_is_rejected():
    rho = product_state_00()
    rho[0, 1] = 0.1

    with pytest.raises(BellCorrelationError):
        validate_two_qubit_density_matrix(rho)


def test_non_normalized_density_matrix_is_rejected():
    rho = np.eye(4, dtype=np.complex128) / 3.0

    with pytest.raises(BellCorrelationError):
        validate_two_qubit_density_matrix(rho)


def test_non_positive_density_matrix_is_rejected():
    rho = np.diag(
        [1.1, -0.1, 0.0, 0.0]
    ).astype(np.complex128)

    with pytest.raises(BellCorrelationError):
        validate_two_qubit_density_matrix(rho)


@pytest.mark.parametrize(
    "rho",
    [
        np.eye(3),
        np.eye(5),
        np.ones((2, 4)),
        np.array([[np.nan] * 4] * 4),
        np.array([[np.inf] * 4] * 4),
    ],
)
def test_invalid_density_matrix_shapes_and_values_are_rejected(rho):
    with pytest.raises(BellCorrelationError):
        validate_two_qubit_density_matrix(rho)


@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1e-10,
        np.nan,
        np.inf,
    ],
)
def test_invalid_density_matrix_tolerance_is_rejected(tolerance):
    with pytest.raises(BellCorrelationError):
        validate_two_qubit_density_matrix(
            bell_phi_plus(),
            tolerance=tolerance,
        )


# ---------------------------------------------------------------------
# 3. Matrices de Pauli
# ---------------------------------------------------------------------

def test_pauli_matrices_are_hermitian():
    for sigma in (PAULI_X, PAULI_Y, PAULI_Z):
        assert np.allclose(sigma, sigma.conj().T)


def test_pauli_matrices_are_traceless():
    for sigma in (PAULI_X, PAULI_Y, PAULI_Z):
        assert np.trace(sigma) == pytest.approx(0.0)


def test_pauli_matrices_square_to_identity():
    identity = np.eye(2, dtype=np.complex128)

    for sigma in (PAULI_X, PAULI_Y, PAULI_Z):
        assert np.allclose(sigma @ sigma, identity)


def test_pauli_matrices_have_eigenvalues_plus_minus_one():
    for sigma in (PAULI_X, PAULI_Y, PAULI_Z):
        eigenvalues = np.linalg.eigvalsh(sigma)

        assert np.allclose(
            np.sort(eigenvalues),
            [-1.0, 1.0],
        )


def test_pauli_matrices_anticommute_pairwise():
    matrices = (PAULI_X, PAULI_Y, PAULI_Z)

    for i in range(3):
        for j in range(i + 1, 3):
            anticommutator = (
                matrices[i] @ matrices[j]
                + matrices[j] @ matrices[i]
            )

            assert np.allclose(
                anticommutator,
                np.zeros((2, 2)),
                atol=TOL,
            )


# ---------------------------------------------------------------------
# 4. Observables de mesure
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "direction",
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
)
def test_measurement_observable_is_hermitian(direction):
    vector = unit_vector(*direction)

    observable = measurement_observable(vector)

    assert np.allclose(
        observable,
        observable.conj().T,
        atol=TOL,
    )


@pytest.mark.parametrize(
    "direction",
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
)
def test_measurement_observable_squares_to_identity(direction):
    vector = unit_vector(*direction)

    observable = measurement_observable(vector)

    assert np.allclose(
        observable @ observable,
        np.eye(2),
        atol=TOL,
    )


def test_measurement_observable_x_axis_equals_pauli_x():
    observable = measurement_observable([1.0, 0.0, 0.0])

    assert np.allclose(observable, PAULI_X)


def test_measurement_observable_y_axis_equals_pauli_y():
    observable = measurement_observable([0.0, 1.0, 0.0])

    assert np.allclose(observable, PAULI_Y)


def test_measurement_observable_z_axis_equals_pauli_z():
    observable = measurement_observable([0.0, 0.0, 1.0])

    assert np.allclose(observable, PAULI_Z)


@pytest.mark.parametrize(
    "direction",
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ],
)
def test_invalid_measurement_directions_are_rejected(direction):
    with pytest.raises(BellCorrelationError):
        measurement_observable(direction)


def test_measurement_direction_is_not_silently_normalized():
    with pytest.raises(BellCorrelationError):
        measurement_observable([0.0, 0.0, 2.0])


# ---------------------------------------------------------------------
# 5. Corrélations de Bell
# ---------------------------------------------------------------------

def test_phi_plus_correlates_identical_z_directions():
    rho = bell_phi_plus()
    z = np.array([0.0, 0.0, 1.0])

    assert correlation(rho, z, z) == pytest.approx(1.0)


def test_phi_plus_correlates_identical_x_directions():
    rho = bell_phi_plus()
    x = np.array([1.0, 0.0, 0.0])

    assert correlation(rho, x, x) == pytest.approx(1.0)


def test_phi_plus_correlates_opposite_y_directions():
    rho = bell_phi_plus()
    y = np.array([0.0, 1.0, 0.0])

    assert correlation(rho, y, y) == pytest.approx(-1.0)


def test_phi_plus_has_zero_cross_correlation_xz():
    rho = bell_phi_plus()

    x = np.array([1.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, 1.0])

    assert correlation(rho, x, z) == pytest.approx(0.0, abs=TOL)


def test_phi_minus_has_expected_z_correlation():
    rho = bell_phi_minus()
    z = np.array([0.0, 0.0, 1.0])

    assert correlation(rho, z, z) == pytest.approx(1.0)


def test_psi_plus_has_expected_z_anticorrelation():
    rho = bell_psi_plus()
    z = np.array([0.0, 0.0, 1.0])

    assert correlation(rho, z, z) == pytest.approx(-1.0)


def test_psi_minus_is_singlet_state():
    rho = bell_psi_minus()

    for direction in (
        unit_vector(1.0, 0.0, 0.0),
        unit_vector(0.0, 1.0, 0.0),
        unit_vector(0.0, 0.0, 1.0),
        unit_vector(1.0, 2.0, 3.0),
    ):
        assert correlation(
            rho,
            direction,
            direction,
        ) == pytest.approx(-1.0, abs=TOL)


def test_product_state_z_correlation_is_one():
    rho = product_state_00()
    z = np.array([0.0, 0.0, 1.0])

    assert correlation(rho, z, z) == pytest.approx(1.0)


def test_product_state_x_correlation_is_zero():
    rho = product_state_00()

    x = np.array([1.0, 0.0, 0.0])

    assert correlation(rho, x, x) == pytest.approx(0.0, abs=TOL)


def test_maximally_mixed_state_has_zero_correlations():
    rho = maximally_mixed_state()

    directions = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    for a in directions:
        for b in directions:
            assert correlation(rho, a, b) == pytest.approx(
                0.0,
                abs=TOL,
            )


def test_correlation_is_symmetric_under_subsystem_exchange():
    rho = bell_phi_plus()

    a = unit_vector(1.0, 2.0, 3.0)
    b = unit_vector(3.0, -2.0, 1.0)

    assert correlation(rho, a, b) == pytest.approx(
        correlation(rho, b, a),
        abs=TOL,
    )


def test_correlation_is_bounded_by_one():
    states = [
        bell_phi_plus(),
        bell_phi_minus(),
        bell_psi_plus(),
        bell_psi_minus(),
        product_state_00(),
        maximally_mixed_state(),
    ]

    directions = [
        unit_vector(1.0, 0.0, 0.0),
        unit_vector(0.0, 1.0, 0.0),
        unit_vector(0.0, 0.0, 1.0),
        unit_vector(1.0, 2.0, 3.0),
    ]

    for rho in states:
        for a in directions:
            for b in directions:
                value = correlation(rho, a, b)

                assert -1.0 <= value <= 1.0


# ---------------------------------------------------------------------
# 6. Tenseur de corrélation
# ---------------------------------------------------------------------

def test_phi_plus_correlation_tensor():
    expected = np.diag([1.0, -1.0, 1.0])

    actual = correlation_tensor(bell_phi_plus())

    assert np.allclose(actual, expected, atol=TOL)


def test_phi_minus_correlation_tensor():
    expected = np.diag([-1.0, 1.0, 1.0])

    actual = correlation_tensor(bell_phi_minus())

    assert np.allclose(actual, expected, atol=TOL)


def test_psi_plus_correlation_tensor():
    expected = np.diag([1.0, 1.0, -1.0])

    actual = correlation_tensor(bell_psi_plus())

    assert np.allclose(actual, expected, atol=TOL)


def test_psi_minus_correlation_tensor():
    expected = -np.eye(3)

    actual = correlation_tensor(bell_psi_minus())

    assert np.allclose(actual, expected, atol=TOL)


def test_product_state_correlation_tensor():
    expected = np.diag([0.0, 0.0, 1.0])

    actual = correlation_tensor(product_state_00())

    assert np.allclose(actual, expected, atol=TOL)


def test_maximally_mixed_correlation_tensor_is_zero():
    actual = correlation_tensor(maximally_mixed_state())

    assert actual.shape == (3, 3)
    assert np.allclose(actual, np.zeros((3, 3)), atol=TOL)


def test_correlation_tensor_contains_only_finite_values():
    tensor = correlation_tensor(bell_phi_plus())

    assert np.all(np.isfinite(tensor))


# ---------------------------------------------------------------------
# 7. Configuration CHSH optimale pour Phi+
# ---------------------------------------------------------------------

def optimal_phi_plus_directions():
    a = np.array([0.0, 0.0, 1.0])
    a_prime = np.array([1.0, 0.0, 0.0])

    b = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    b_prime = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)

    return a, a_prime, b, b_prime


def test_phi_plus_reaches_tsirelson_bound():
    rho = bell_phi_plus()

    result = chsh_value(
        rho,
        *optimal_phi_plus_directions(),
    )

    assert isinstance(result, CHSHResult)
    assert result.absolute_value == pytest.approx(
        TSIRELSON,
        abs=TOL,
    )


def test_phi_plus_optimal_chsh_violates_local_bound():
    result = chsh_value(
        bell_phi_plus(),
        *optimal_phi_plus_directions(),
    )

    assert result.violates_local_bound
    assert result.local_bound == pytest.approx(2.0)
    assert result.quantum_bound == pytest.approx(TSIRELSON)


def test_phi_plus_optimal_chsh_correlations_have_expected_signs():
    result = chsh_value(
        bell_phi_plus(),
        *optimal_phi_plus_directions(),
    )

    expected = (
        1.0 / np.sqrt(2.0),
        1.0 / np.sqrt(2.0),
        1.0 / np.sqrt(2.0),
        -1.0 / np.sqrt(2.0),
    )

    assert np.allclose(
        result.correlations,
        expected,
        atol=TOL,
    )


def test_chsh_signed_value_matches_correlation_sum():
    result = chsh_value(
        bell_phi_plus(),
        *optimal_phi_plus_directions(),
    )

    e1, e2, e3, e4 = result.correlations

    expected = e1 + e2 + e3 - e4

    assert result.signed_value == pytest.approx(expected)
    assert result.absolute_value == pytest.approx(abs(expected))


# ---------------------------------------------------------------------
# 8. Bornes CHSH pour les états de référence
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("rho", "expected_maximum"),
    [
        (bell_phi_plus(), TSIRELSON),
        (bell_phi_minus(), TSIRELSON),
        (bell_psi_plus(), TSIRELSON),
        (bell_psi_minus(), TSIRELSON),
        (product_state_00(), 2.0),
        (maximally_mixed_state(), 0.0),
    ],
)
def test_horodecki_maximum_for_reference_states(rho, expected_maximum):
    actual = maximal_chsh_value(rho)

    assert actual == pytest.approx(expected_maximum, abs=TOL)


def test_maximal_chsh_value_never_exceeds_tsirelson_bound():
    states = [
        bell_phi_plus(),
        bell_phi_minus(),
        bell_psi_plus(),
        bell_psi_minus(),
        product_state_00(),
        maximally_mixed_state(),
    ]

    for rho in states:
        assert maximal_chsh_value(rho) <= TSIRELSON + TOL


def test_product_state_does_not_violate_chsh_bound():
    rho = product_state_00()

    assert maximal_chsh_value(rho) == pytest.approx(2.0, abs=TOL)


def test_maximally_mixed_state_has_zero_maximal_chsh_value():
    assert maximal_chsh_value(
        maximally_mixed_state()
    ) == pytest.approx(0.0, abs=TOL)


# ---------------------------------------------------------------------
# 9. Cohérence du critère de Horodecki
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "rho",
    [
        bell_phi_plus(),
        bell_phi_minus(),
        bell_psi_plus(),
        bell_psi_minus(),
        product_state_00(),
        maximally_mixed_state(),
    ],
)
def test_horodecki_formula_matches_correlation_tensor(rho):
    tensor = correlation_tensor(rho)

    eigenvalues = np.linalg.eigvalsh(
        tensor.T @ tensor
    )

    expected = 2.0 * np.sqrt(
        np.sum(np.sort(eigenvalues)[-2:])
    )

    assert maximal_chsh_value(rho) == pytest.approx(
        expected,
        abs=TOL,
    )


def test_horodecki_value_is_nonnegative():
    states = [
        bell_phi_plus(),
        product_state_00(),
        maximally_mixed_state(),
    ]

    for rho in states:
        assert maximal_chsh_value(rho) >= 0.0


# ---------------------------------------------------------------------
# 10. Mélanges bruités de Bell
# ---------------------------------------------------------------------

def werner_state(p):
    """
    État de Werner à deux qubits :
        rho = p |Psi-><Psi-| + (1-p) I/4.
    """
    return (
        p * bell_psi_minus()
        + (1.0 - p) * maximally_mixed_state()
    )


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (0.0, 0.0),
        (0.2, 2.0 * np.sqrt(2.0) * 0.2),
        (0.5, 2.0 * np.sqrt(2.0) * 0.5),
        (1.0, TSIRELSON),
    ],
)
def test_werner_state_horodecki_value(p, expected):
    rho = werner_state(p)

    assert maximal_chsh_value(rho) == pytest.approx(
        expected,
        abs=TOL,
    )


def test_werner_state_chsh_violation_threshold():
    # Pour l'état de Werner à deux qubits, la violation CHSH
    # apparaît lorsque p > 1/sqrt(2).
    threshold = 1.0 / np.sqrt(2.0)

    below = werner_state(threshold - 1e-5)
    above = werner_state(threshold + 1e-5)

    assert maximal_chsh_value(below) <= 2.0 + TOL
    assert maximal_chsh_value(above) > 2.0


# ---------------------------------------------------------------------
# 11. Validation des directions dans les corrélations
# ---------------------------------------------------------------------

def test_correlation_rejects_invalid_first_direction():
    with pytest.raises(BellCorrelationError):
        correlation(
            bell_phi_plus(),
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
        )


def test_correlation_rejects_invalid_second_direction():
    with pytest.raises(BellCorrelationError):
        correlation(
            bell_phi_plus(),
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        )


def test_chsh_rejects_invalid_direction():
    a, a_prime, b, b_prime = optimal_phi_plus_directions()

    with pytest.raises(BellCorrelationError):
        chsh_value(
            bell_phi_plus(),
            [0.0, 0.0, 2.0],
            a_prime,
            b,
            b_prime,
        )


# ---------------------------------------------------------------------
# 12. Tolérances et limites numériques
# ---------------------------------------------------------------------

def test_direction_within_normalization_tolerance_is_accepted():
    direction = np.array(
        [1.0 + 1e-12, 0.0, 0.0]
    )

    observable = measurement_observable(
        direction,
        tolerance=1e-10,
    )

    assert np.allclose(
        observable,
        PAULI_X,
        atol=1e-10,
    )


def test_direction_outside_normalization_tolerance_is_rejected():
    direction = np.array(
        [1.0 + 1e-6, 0.0, 0.0]
    )

    with pytest.raises(BellCorrelationError):
        measurement_observable(
            direction,
            tolerance=1e-10,
        )


def test_correlation_tolerance_must_be_positive():
    with pytest.raises(BellCorrelationError):
        correlation(
            bell_phi_plus(),
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            tolerance=0.0,
        )


# ---------------------------------------------------------------------
# 13. Cohérence des symétries
# ---------------------------------------------------------------------

def test_correlation_tensor_transforms_under_local_pauli_signs():
    rho = bell_phi_plus()

    tensor = correlation_tensor(rho)

    expected = np.diag([1.0, -1.0, 1.0])

    assert np.allclose(tensor, expected, atol=TOL)


def test_correlation_is_bilinear_in_measurement_directions():
    rho = bell_phi_plus()

    a = unit_vector(1.0, 2.0, 3.0)
    b = unit_vector(2.0, -1.0, 1.0)

    tensor = correlation_tensor(rho)

    expected = float(a @ tensor @ b)
    actual = correlation(rho, a, b)

    assert actual == pytest.approx(expected, abs=TOL)


def test_correlation_tensor_reconstructs_all_axis_correlations():
    rho = bell_phi_plus()
    tensor = correlation_tensor(rho)

    axes = np.eye(3)

    for i in range(3):
        for j in range(3):
            actual = correlation(
                rho,
                axes[i],
                axes[j],
            )

            assert actual == pytest.approx(
                tensor[i, j],
                abs=TOL,
            )
