
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests analytiques de l'information mutuelle quantique.

Module testé :
    src/kno/quantum/mutual_information.py

Conventions :
    - Ordre tensoriel A ⊗ B.
    - subsystem="A" : trace A, conserve B.
    - subsystem="B" : trace B, conserve A.
    - Entropie en bits par défaut.

Ces tests vérifient les identités analytiques, les invariances,
les cas limites et les validations numériques.

Aucune exécution n'est présumée.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.kno.quantum.mutual_information import (
    BipartiteDimensions,
    MutualInformationError,
    partial_trace,
    quantum_mutual_information,
    validate_density_matrix,
    von_neumann_entropy,
)


ATOL = 1e-10


def pure_density(vector: np.ndarray) -> np.ndarray:
    """Construit une matrice densité à partir d'un vecteur normalisé."""
    vector = np.asarray(vector, dtype=np.complex128)
    return np.outer(vector, vector.conj())


def bell_phi_plus() -> np.ndarray:
    """État de Bell |Φ+> = (|00> + |11>) / √2."""
    vector = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return pure_density(vector)


def bell_psi_plus() -> np.ndarray:
    """État de Bell |Ψ+> = (|01> + |10>) / √2."""
    vector = np.array(
        [0.0, 1.0, 1.0, 0.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return pure_density(vector)


def classical_correlated_state() -> np.ndarray:
    """Mélange classique équiprobable de |00> et |11>."""
    rho = np.zeros((4, 4), dtype=np.complex128)
    rho[0, 0] = 0.5
    rho[3, 3] = 0.5
    return rho


def test_product_pure_state_has_zero_mutual_information():
    dims = BipartiteDimensions(2, 2)

    vector = np.array(
        [0.0, 1.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    rho = pure_density(vector)

    result = quantum_mutual_information(rho, dims)

    assert result == pytest.approx(0.0, abs=ATOL)


def test_product_mixed_state_has_zero_mutual_information():
    dims = BipartiteDimensions(2, 2)

    rho_a = np.diag([0.7, 0.3]).astype(np.complex128)
    rho_b = np.diag([0.4, 0.6]).astype(np.complex128)

    rho_ab = np.kron(rho_a, rho_b)

    result = quantum_mutual_information(rho_ab, dims)

    assert result == pytest.approx(0.0, abs=ATOL)


def test_bell_phi_plus_has_two_bits_of_mutual_information():
    dims = BipartiteDimensions(2, 2)

    result = quantum_mutual_information(
        bell_phi_plus(),
        dims,
    )

    assert result == pytest.approx(2.0, abs=ATOL)


def test_bell_psi_plus_has_two_bits_of_mutual_information():
    dims = BipartiteDimensions(2, 2)

    result = quantum_mutual_information(
        bell_psi_plus(),
        dims,
    )

    assert result == pytest.approx(2.0, abs=ATOL)


def test_classical_correlations_have_one_bit_of_mutual_information():
    dims = BipartiteDimensions(2, 2)

    result = quantum_mutual_information(
        classical_correlated_state(),
        dims,
    )

    assert result == pytest.approx(1.0, abs=ATOL)


def test_maximally_mixed_product_state_has_zero_mutual_information():
    dims = BipartiteDimensions(2, 2)

    rho = np.eye(4, dtype=np.complex128) / 4.0

    result = quantum_mutual_information(rho, dims)

    assert result == pytest.approx(0.0, abs=ATOL)


def test_bell_partial_traces_are_maximally_mixed():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    expected = np.eye(2, dtype=np.complex128) / 2.0

    rho_a = partial_trace(
        rho,
        dims,
        subsystem="B",
    )

    rho_b = partial_trace(
        rho,
        dims,
        subsystem="A",
    )

    assert np.allclose(rho_a, expected, atol=ATOL)
    assert np.allclose(rho_b, expected, atol=ATOL)


def test_partial_trace_preserves_unit_trace():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    rho_a = partial_trace(
        rho,
        dims,
        subsystem="B",
    )

    rho_b = partial_trace(
        rho,
        dims,
        subsystem="A",
    )

    assert np.trace(rho_a) == pytest.approx(1.0, abs=ATOL)
    assert np.trace(rho_b) == pytest.approx(1.0, abs=ATOL)


def test_partial_trace_preserves_hermiticity():
    dims = BipartiteDimensions(2, 2)

    rho = classical_correlated_state()

    for subsystem in ("A", "B"):
        reduced = partial_trace(
            rho,
            dims,
            subsystem=subsystem,
        )

        assert np.allclose(
            reduced,
            reduced.conj().T,
            atol=ATOL,
        )


def test_entropy_of_pure_state_is_zero():
    rho = pure_density(
        np.array([1.0, 0.0], dtype=np.complex128)
    )

    assert von_neumann_entropy(rho) == pytest.approx(
        0.0,
        abs=ATOL,
    )


def test_entropy_of_maximally_mixed_qubit_is_one_bit():
    rho = np.eye(2, dtype=np.complex128) / 2.0

    assert von_neumann_entropy(rho) == pytest.approx(
        1.0,
        abs=ATOL,
    )


def test_entropy_of_maximally_mixed_qutrit_is_log2_three():
    rho = np.eye(3, dtype=np.complex128) / 3.0

    assert von_neumann_entropy(rho) == pytest.approx(
        np.log2(3.0),
        abs=ATOL,
    )


def test_entropy_changes_with_logarithm_base():
    rho = np.eye(2, dtype=np.complex128) / 2.0

    entropy_bits = von_neumann_entropy(rho, base=2.0)
    entropy_nats = von_neumann_entropy(rho, base=np.e)

    assert entropy_bits == pytest.approx(1.0, abs=ATOL)
    assert entropy_nats == pytest.approx(np.log(2.0), abs=ATOL)


def test_mutual_information_changes_with_logarithm_base():
    dims = BipartiteDimensions(2, 2)
    rho = classical_correlated_state()

    result_bits = quantum_mutual_information(
        rho,
        dims,
        base=2.0,
    )

    result_nats = quantum_mutual_information(
        rho,
        dims,
        base=np.e,
    )

    assert result_bits == pytest.approx(1.0, abs=ATOL)
    assert result_nats == pytest.approx(np.log(2.0), abs=ATOL)


def test_local_unitary_on_subsystem_a_preserves_mutual_information():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    hadamard = np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    unitary = np.kron(hadamard, np.eye(2))

    transformed = unitary @ rho @ unitary.conj().T

    original_information = quantum_mutual_information(rho, dims)
    transformed_information = quantum_mutual_information(
        transformed,
        dims,
    )

    assert transformed_information == pytest.approx(
        original_information,
        abs=ATOL,
    )


def test_local_unitary_on_subsystem_b_preserves_mutual_information():
    dims = BipartiteDimensions(2, 2)
    rho = classical_correlated_state()

    hadamard = np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    unitary = np.kron(np.eye(2), hadamard)

    transformed = unitary @ rho @ unitary.conj().T

    original_information = quantum_mutual_information(rho, dims)
    transformed_information = quantum_mutual_information(
        transformed,
        dims,
    )

    assert transformed_information == pytest.approx(
        original_information,
        abs=ATOL,
    )


def test_subsystem_exchange_preserves_mutual_information():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    swap = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.complex128,
    )

    exchanged = swap @ rho @ swap.conj().T

    assert quantum_mutual_information(
        exchanged,
        dims,
    ) == pytest.approx(
        quantum_mutual_information(rho, dims),
        abs=ATOL,
    )


def test_mutual_information_is_nonnegative_for_valid_examples():
    dims = BipartiteDimensions(2, 2)

    states = [
        bell_phi_plus(),
        bell_psi_plus(),
        classical_correlated_state(),
        np.eye(4, dtype=np.complex128) / 4.0,
    ]

    for rho in states:
        result = quantum_mutual_information(rho, dims)
        assert result >= 0.0


def test_non_equal_subsystem_dimensions():
    dims = BipartiteDimensions(2, 3)

    vector = np.zeros(6, dtype=np.complex128)
    vector[0] = 1.0

    rho = pure_density(vector)

    result = quantum_mutual_information(rho, dims)

    assert result == pytest.approx(0.0, abs=ATOL)


def test_entangled_state_with_unequal_dimensions():
    dims = BipartiteDimensions(2, 3)

    vector = np.zeros(6, dtype=np.complex128)
    vector[0] = 1.0 / np.sqrt(2.0)
    vector[4] = 1.0 / np.sqrt(2.0)

    rho = pure_density(vector)

    # État pur bipartite avec deux coefficients de Schmidt égaux.
    result = quantum_mutual_information(rho, dims)

    assert result == pytest.approx(2.0, abs=ATOL)


@pytest.mark.parametrize(
    "dimensions",
    [
        (0, 2),
        (2, 0),
        (-1, 2),
        (2, -1),
        (True, 2),
        (2, False),
        (2.0, 2),
    ],
)
def test_invalid_subsystem_dimensions_are_rejected(dimensions):
    with pytest.raises(MutualInformationError):
        BipartiteDimensions(*dimensions)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.eye(3, dtype=np.complex128),
        np.array([[np.nan]], dtype=np.complex128),
        np.array([[np.inf]], dtype=np.complex128),
        np.array([1.0, 0.0]),
    ],
)
def test_invalid_density_matrices_are_rejected(matrix):
    with pytest.raises(MutualInformationError):
        validate_density_matrix(matrix)


def test_non_hermitian_density_matrix_is_rejected():
    rho = np.array(
        [
            [0.5, 0.1j],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    with pytest.raises(MutualInformationError):
        validate_density_matrix(rho)


def test_non_unit_trace_density_matrix_is_rejected():
    rho = np.eye(2, dtype=np.complex128) / 3.0

    with pytest.raises(MutualInformationError):
        validate_density_matrix(rho)


def test_non_positive_density_matrix_is_rejected():
    rho = np.diag([1.2, -0.2]).astype(np.complex128)

    with pytest.raises(MutualInformationError):
        validate_density_matrix(rho)


def test_incompatible_bipartite_dimensions_are_rejected():
    rho = bell_phi_plus()

    with pytest.raises(MutualInformationError):
        quantum_mutual_information(
            rho,
            BipartiteDimensions(2, 3),
        )


def test_invalid_partial_trace_subsystem_is_rejected():
    dims = BipartiteDimensions(2, 2)

    with pytest.raises(MutualInformationError):
        partial_trace(
            bell_phi_plus(),
            dims,
            subsystem="C",
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1e-10,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_tolerance_is_rejected(tolerance):
    with pytest.raises(MutualInformationError):
        quantum_mutual_information(
            bell_phi_plus(),
            BipartiteDimensions(2, 2),
            tolerance=tolerance,
        )


@pytest.mark.parametrize(
    "base",
    [
        0.0,
        -1.0,
        1.0,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_entropy_base_is_rejected(base):
    rho = np.eye(2, dtype=np.complex128) / 2.0

    with pytest.raises(MutualInformationError):
        von_neumann_entropy(rho, base=base)


def test_input_density_matrix_is_not_modified():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    original = rho.copy()

    quantum_mutual_information(rho, dims)

    assert np.array_equal(rho, original)


def test_partial_trace_does_not_modify_input():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    original = rho.copy()

    partial_trace(
        rho,
        dims,
        subsystem="A",
    )

    assert np.array_equal(rho, original)


def test_reduced_density_matrices_are_positive_semidefinite():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    for subsystem in ("A", "B"):
        reduced = partial_trace(
            rho,
            dims,
            subsystem=subsystem,
        )

        eigenvalues = np.linalg.eigvalsh(reduced)

        assert np.min(eigenvalues) >= -ATOL


def test_classical_and_quantum_correlations_are_distinguished_by_known_states():
    dims = BipartiteDimensions(2, 2)

    classical_information = quantum_mutual_information(
        classical_correlated_state(),
        dims,
    )

    quantum_information = quantum_mutual_information(
        bell_phi_plus(),
        dims,
    )

    assert classical_information == pytest.approx(1.0, abs=ATOL)
    assert quantum_information == pytest.approx(2.0, abs=ATOL)


def test_mutual_information_of_pure_bipartite_state_is_twice_reduced_entropy():
    dims = BipartiteDimensions(2, 2)
    rho = bell_phi_plus()

    rho_a = partial_trace(
        rho,
        dims,
        subsystem="B",
    )

    rho_b = partial_trace(
        rho,
        dims,
        subsystem="A",
    )

    information = quantum_mutual_information(rho, dims)

    expected = (
        von_neumann_entropy(rho_a)
        + von_neumann_entropy(rho_b)
    )

    assert information == pytest.approx(expected, abs=ATOL)


def test_mutual_information_is_symmetric_for_unequal_dimensions():
    dims = BipartiteDimensions(2, 3)

    vector = np.zeros(6, dtype=np.complex128)
    vector[0] = 1.0 / np.sqrt(2.0)
    vector[4] = 1.0 / np.sqrt(2.0)

    rho = pure_density(vector)

    information = quantum_mutual_information(rho, dims)

    swap_permutation = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
        ],
        dtype=np.complex128,
    )

    exchanged = swap_permutation @ rho @ swap_permutation.conj().T

    exchanged_information = quantum_mutual_information(
        exchanged,
        BipartiteDimensions(3, 2),
    )

    assert exchanged_information == pytest.approx(
        information,
        abs=ATOL,
    )
