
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
    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("Direction vector must be finite and nonzero.")

    return vector / norm


# ---------------------------------------------------------------------
# 2. Validation des matrices de densité
# ---------------------------------------------------------------------

def test_valid_bell_density_matrix_is_accepted():
    rho = bell_phi_plus()

    validated = validate_two_qubit_density_matrix(rho)

    assert validated.shape == (4, 4)
    assert np.allclose(validated, rho, atol=TOL)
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

    assert validated[0, 1] == pytest.approx(
        5e-13,
        abs=TOL,
    )
    assert validated[1, 0] == pytest.approx(
        5e-13,
        abs=TOL,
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
    assert correlation(
        bell_phi_plus(),
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ) == pytest.approx(1.0)


def test_phi_plus_correlates_identical_x_directions():
    assert correlation(
        bell_phi_plus(),
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ) == pytest.approx(1.0)


def test_phi_plus_correlates_opposite_y_directions():
    assert correlation(
        bell_phi_plus(),
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ) == pytest.approx(-1.0)


def test_phi_plus_has_zero_cross_correlation_xz():
    assert correlation(
        bell_phi_plus(),
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ) == pytest.approx(0.0, abs=TOL)


def test_phi_minus_has_expected_z_correlation():
    assert correlation(
        bell_phi_minus(),
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ) == pytest.approx(1.0)


def test_psi_plus_has_expected_z_anticorrelation():
    assert correlation(
        bell_psi_plus(),
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ) == pytest.approx(-1.0)


def test_psi_minus_is_singlet_state():
    rho = bell_psi_minus()

    directions = (
        unit_vector(1.0, 0.0, 0.0),
        unit_vector(0.0, 1.0, 0.0),
        unit_vector(0.0, 0.0, 1.0),
        unit_vector(1.0, 2.0, 3.0),
    )

    for direction in directions:
        assert correlation(
            rho,
            direction,
            direction,
        ) == pytest.approx(-1.0, abs=TOL)


def test_product_state_z_correlation_is_one():
    assert correlation(
        product_state_00(),
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ) == pytest.approx(1.0)


def test_product_state_x_correlation_is_zero():
    assert correlation(
        product_state_00(),
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ) == pytest.approx(0.0, abs=TOL)


def test_maximally_mixed_state_has_zero_correlations():
    rho = maximally_mixed_state()

    directions = (
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    )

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

                assert -1.0 - TOL <= value <= 1.0 + TOL


# ---------------------------------------------------------------------
# 6. Tenseur de corrélation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("state_factory", "expected"),
    [
        (bell_phi_plus, np.diag([1.0, -1.0, 1.0])),
        (bell_phi_minus, np.diag([-1.0, 1.0, 1.0])),
        (bell_psi_plus, np.diag([1.0, 1.0, -1.0])),
        (bell_psi_minus, -np.eye(3)),
        (product_state_00, np.diag([0.0, 0.0, 1.0])),
        (maximally_mixed_state, np.zeros((3, 3))),
    ],
)
def test_correlation_tensor_for_reference_states(
    state_factory,
    expected,
):
    actual = correlation_tensor(state_factory())

    assert actual.shape == (3, 3)
    assert np.allclose(actual, expected, atol=TOL)
    assert np.all(np.isfinite(actual))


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
    result = chsh_value(
        bell_phi_plus(),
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
    ("state_factory", "expected_maximum"),
    [
        (bell_phi_plus, TSIRELSON),
        (bell_phi_minus, TSIRELSON),
        (bell_psi_plus, TSIRELSON),
        (bell_psi_minus, TSIRELSON),
        (product_state_00, 2.0),
        (maximally_mixed_state, 0.0),
    ],
)
def test_horodecki_maximum_for_reference_states(
    state_factory,
    expected_maximum,
):
    actual = maximal_chsh_value(state_factory())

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


# ---------------------------------------------------------------------
# 9. Cohérence du critère de Horodecki
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "state_factory",
    [
        bell_phi_plus,
        bell_phi_minus,
        bell_psi_plus,
        bell_psi_minus,
        product_state_00,
        maximally_mixed_state,
    ],
)
def test_horodecki_formula_matches_correlation_tensor(state_factory):
    tensor = correlation_tensor(state_factory())

    eigenvalues = np.linalg.eigvalsh(
        tensor.T @ tensor
    )

    expected = 2.0 * np.sqrt(
        np.sum(np.sort(eigenvalues)[-2:])
    )

    assert maximal_chsh_value(state_factory()) == pytest.approx(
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

    Le paramètre physique p appartient à [0, 1].
    """
    if not np.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("Werner parameter p must belong to [0, 1].")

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
    assert maximal_chsh_value(
        werner_state(p)
    ) == pytest.approx(expected, abs=TOL)


def test_werner_state_chsh_violation_threshold():
    threshold = 1.0 / np.sqrt(2.0)

    below = werner_state(threshold - 1e-5)
    above = werner_state(threshold + 1e-5)

    assert maximal_chsh_value(below) <= 2.0 + TOL
    assert maximal_chsh_value(above) > 2.0


@pytest.mark.parametrize(
    "p",
    [-0.1, 1.1, np.nan, np.inf],
)
def test_invalid_werner_parameter_is_rejected(p):
    with pytest.raises(ValueError):
        werner_state(p)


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
    direction = np.array([1.0 + 1e-12, 0.0, 0.0])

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
    direction = np.array([1.0 + 1e-6, 0.0, 0.0])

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
# 13. Transformations locales du tenseur de corrélation
# ---------------------------------------------------------------------

def test_local_pauli_x_transformation_changes_tensor_signs():
    """
    Une conjugaison locale par sigma_x transforme les composantes
    de Pauli selon :

        X -> X
        Y -> -Y
        Z -> -Z

    Pour le tenseur de corrélation, cela correspond à une
    multiplication à gauche par diag(1, -1, -1).
    """

    rho = bell_phi_plus()
    sigma_x = PAULI_X
    identity = np.eye(2, dtype=np.complex128)

    unitary = np.kron(sigma_x, identity)
    transformed = unitary @ rho @ unitary.conj().T

    original_tensor = correlation_tensor(rho)
    transformed_tensor = correlation_tensor(transformed)

    rotation = np.diag([1.0, -1.0, -1.0])
    expected = rotation @ original_tensor

    assert np.allclose(
        transformed_tensor,
        expected,
        atol=TOL,
    )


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
