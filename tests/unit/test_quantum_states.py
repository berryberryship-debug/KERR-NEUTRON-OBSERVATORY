
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests unitaires de src/kno/quantum/entangled_state.py

Périmètre :
    - dimensions des espaces de Hilbert ;
    - validation des matrices de densité ;
    - encapsulation des états bipartites ;
    - traces partielles et matrices réduites ;
    - pureté et entropie de von Neumann ;
    - coefficients de Schmidt ;
    - entropie d'intrication ;
    - états produits ;
    - états de Bell ;
    - construction des matrices de densité ;
    - conservation des faibles contributions numériques.

Convention tensorielle :
    A ⊗ B

Les entropies sont exprimées en bits.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kno.quantum.entangled_state import (
    BipartiteDimensions,
    BipartiteState,
    QuantumStateError,
    bell_state_ket,
    density_matrix_from_ket,
    partial_trace,
    product_state_ket,
    pure_state_entanglement_entropy,
    purity,
    reduced_density_matrix,
    schmidt_coefficients,
    validate_density_matrix,
    von_neumann_entropy,
)


# ---------------------------------------------------------------------
# Fixtures et états de référence
# ---------------------------------------------------------------------

@pytest.fixture
def dimensions() -> BipartiteDimensions:
    return BipartiteDimensions(2, 2)


@pytest.fixture
def bell_ket() -> np.ndarray:
    ket, _ = bell_state_ket("phi_plus")
    return ket


@pytest.fixture
def bell_density() -> np.ndarray:
    ket, dims = bell_state_ket("phi_plus")
    return np.outer(ket, ket.conj())


@pytest.fixture
def product_ket() -> np.ndarray:
    ket, _ = product_state_ket(
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    )
    return ket


# ---------------------------------------------------------------------
# BipartiteDimensions
# ---------------------------------------------------------------------

def test_bipartite_dimensions_properties() -> None:
    dims = BipartiteDimensions(2, 3)

    assert dims.dim_a == 2
    assert dims.dim_b == 3
    assert dims.total_dimension == 6
    assert dims.shape == (6, 6)


def test_bipartite_dimensions_accept_numpy_integers() -> None:
    dims = BipartiteDimensions(
        np.int64(2),
        np.int64(3),
    )

    assert dims.total_dimension == 6


@pytest.mark.parametrize(
    ("dim_a", "dim_b"),
    [
        (0, 2),
        (2, 0),
        (-1, 2),
        (2, -1),
    ],
)
def test_bipartite_dimensions_reject_non_positive_dimensions(
    dim_a: int,
    dim_b: int,
) -> None:
    with pytest.raises(ValueError):
        BipartiteDimensions(dim_a, dim_b)


@pytest.mark.parametrize(
    ("dim_a", "dim_b"),
    [
        (2.0, 2),
        (2, 2.0),
        ("2", 2),
        (2, "2"),
        (True, 2),
        (2, False),
    ],
)
def test_bipartite_dimensions_reject_non_integer_dimensions(
    dim_a: object,
    dim_b: object,
) -> None:
    with pytest.raises(TypeError):
        BipartiteDimensions(dim_a, dim_b)


def test_bipartite_dimensions_are_immutable(
    dimensions: BipartiteDimensions,
) -> None:
    with pytest.raises(AttributeError):
        dimensions.dim_a = 4


# ---------------------------------------------------------------------
# Validation des dimensions bipartites
# ---------------------------------------------------------------------

def test_validate_density_matrix_accepts_dimensions_object(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    result = validate_density_matrix(
        bell_density,
        dimensions,
    )

    np.testing.assert_allclose(result, bell_density)


def test_validate_density_matrix_accepts_dimension_tuple(
    bell_density: np.ndarray,
) -> None:
    result = validate_density_matrix(
        bell_density,
        (2, 2),
    )

    np.testing.assert_allclose(result, bell_density)


def test_validate_density_matrix_rejects_wrong_dimension_shape(
    bell_density: np.ndarray,
) -> None:
    with pytest.raises(QuantumStateError, match="does not match"):
        validate_density_matrix(
            bell_density,
            (2, 3),
        )


def test_validate_density_matrix_rejects_invalid_dimension_container(
    bell_density: np.ndarray,
) -> None:
    with pytest.raises(TypeError):
        validate_density_matrix(
            bell_density,
            [2, 2],
        )


# ---------------------------------------------------------------------
# Validation des matrices de densité
# ---------------------------------------------------------------------

def test_valid_pure_density_matrix_is_accepted(
    bell_density: np.ndarray,
) -> None:
    result = validate_density_matrix(bell_density)

    assert result.shape == (4, 4)
    np.testing.assert_allclose(result, bell_density)


def test_valid_mixed_density_matrix_is_accepted() -> None:
    rho = np.diag(
        [0.5, 0.5]
    ).astype(np.complex128)

    result = validate_density_matrix(rho)

    np.testing.assert_allclose(result, rho)


@pytest.mark.parametrize(
    "invalid_matrix",
    [
        np.array([1.0, 0.0]),
        np.ones((2, 3)),
        np.ones((2, 2, 2)),
        np.array(1.0),
    ],
)
def test_density_matrix_must_be_square_and_two_dimensional(
    invalid_matrix: np.ndarray,
) -> None:
    with pytest.raises(QuantumStateError):
        validate_density_matrix(invalid_matrix)


def test_non_hermitian_density_matrix_is_rejected() -> None:
    rho = np.array(
        [
            [0.5, 0.2],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError, match="not Hermitian"):
        validate_density_matrix(rho)


def test_density_matrix_with_non_unit_trace_is_rejected() -> None:
    rho = np.diag(
        [0.4, 0.4]
    ).astype(np.complex128)

    with pytest.raises(QuantumStateError, match="unit trace"):
        validate_density_matrix(rho)


def test_density_matrix_with_complex_trace_is_rejected() -> None:
    rho = np.diag(
        [
            0.5 + 0.1j,
            0.5 - 0.1j,
        ]
    ).astype(np.complex128)

    with pytest.raises(QuantumStateError):
        validate_density_matrix(rho)


def test_density_matrix_with_negative_eigenvalue_is_rejected() -> None:
    rho = np.diag(
        [1.1, -0.1]
    ).astype(np.complex128)

    with pytest.raises(
        QuantumStateError,
        match="positive semidefinite",
    ):
        validate_density_matrix(rho)


def test_small_negative_roundoff_eigenvalue_is_accepted() -> None:
    tolerance = 1e-10

    rho = np.diag(
        [
            1.0 + 5e-12,
            -5e-12,
        ]
    ).astype(np.complex128)

    result = validate_density_matrix(
        rho,
        tolerance=tolerance,
    )

    assert result.shape == (2, 2)


def test_small_hermiticity_deviation_within_tolerance_is_accepted() -> None:
    rho = np.array(
        [
            [0.5, 1e-12],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    result = validate_density_matrix(
        rho,
        tolerance=1e-10,
    )

    np.testing.assert_allclose(
        result,
        result.conj().T,
        atol=1e-15,
    )


def test_validation_returns_defensive_copy(
    bell_density: np.ndarray,
) -> None:
    result = validate_density_matrix(bell_density)

    result[0, 0] = 0.0

    assert not np.isclose(bell_density[0, 0], 0.0)


def test_validation_rejects_non_finite_values() -> None:
    rho = np.array(
        [
            [np.nan, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError, match="non-finite"):
        validate_density_matrix(rho)


# ---------------------------------------------------------------------
# Tolérances numériques
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1.0,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_tolerance_is_rejected(
    tolerance: float,
) -> None:
    rho = np.eye(2, dtype=np.complex128) / 2.0

    with pytest.raises(ValueError):
        validate_density_matrix(
            rho,
            tolerance=tolerance,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        True,
        False,
        "1e-10",
        None,
    ],
)
def test_non_numeric_tolerance_type_is_rejected(
    tolerance: object,
) -> None:
    rho = np.eye(2, dtype=np.complex128) / 2.0

    with pytest.raises(TypeError):
        validate_density_matrix(
            rho,
            tolerance=tolerance,
        )


# ---------------------------------------------------------------------
# BipartiteState
# ---------------------------------------------------------------------

def test_bipartite_state_construction(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(
        bell_density,
        dimensions,
    )

    assert state.dimension == 4
    assert state.dimensions == dimensions
    assert state.tolerance == pytest.approx(1e-10)


def test_bipartite_state_accepts_dimension_tuple(
    bell_density: np.ndarray,
) -> None:
    state = BipartiteState(
        bell_density,
        (2, 2),
    )

    assert state.dimension == 4


def test_bipartite_state_rejects_invalid_density_matrix() -> None:
    rho = np.eye(4, dtype=np.complex128)

    with pytest.raises(QuantumStateError):
        BipartiteState(rho, (2, 2))


def test_bipartite_state_is_immutable(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(bell_density, dimensions)

    with pytest.raises(AttributeError):
        state.tolerance = 1e-5


def test_density_matrix_property_returns_defensive_copy(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(bell_density, dimensions)

    exposed = state.density_matrix
    exposed[0, 0] = 0.0

    np.testing.assert_allclose(
        state.density_matrix,
        bell_density,
    )


def test_density_matrix_property_returns_writable_copy(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(bell_density, dimensions)

    exposed = state.density_matrix

    assert exposed.flags.writeable


def test_bipartite_state_purity_property(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(bell_density, dimensions)

    assert state.purity == pytest.approx(1.0)


def test_bipartite_state_entropy_property(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(bell_density, dimensions)

    assert state.entropy == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------
# Traces partielles
# ---------------------------------------------------------------------

def test_partial_trace_over_A_of_bell_state(
    bell_density: np.ndarray,
) -> None:
    result = partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="A",
    )

    expected = np.eye(2, dtype=np.complex128) / 2.0

    np.testing.assert_allclose(result, expected)


def test_partial_trace_over_B_of_bell_state(
    bell_density: np.ndarray,
) -> None:
    result = partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="B",
    )

    expected = np.eye(2, dtype=np.complex128) / 2.0

    np.testing.assert_allclose(result, expected)


def test_partial_trace_preserves_unit_trace(
    bell_density: np.ndarray,
) -> None:
    rho_a = partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="B",
    )

    rho_b = partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="A",
    )

    assert np.trace(rho_a) == pytest.approx(1.0)
    assert np.trace(rho_b) == pytest.approx(1.0)


def test_partial_trace_preserves_hermiticity(
    bell_density: np.ndarray,
) -> None:
    for subsystem in ("A", "B"):
        result = partial_trace(
            bell_density,
            (2, 2),
            subsystem_to_trace=subsystem,
        )

        np.testing.assert_allclose(
            result,
            result.conj().T,
        )


def test_partial_trace_of_product_state(
    product_ket: np.ndarray,
) -> None:
    rho = np.outer(product_ket, product_ket.conj())

    rho_a = partial_trace(
        rho,
        (2, 2),
        subsystem_to_trace="B",
    )

    rho_b = partial_trace(
        rho,
        (2, 2),
        subsystem_to_trace="A",
    )

    expected_a = np.diag([1.0, 0.0])
    expected_b = np.diag([0.0, 1.0])

    np.testing.assert_allclose(rho_a, expected_a)
    np.testing.assert_allclose(rho_b, expected_b)


def test_partial_trace_with_unequal_subsystem_dimensions() -> None:
    ket_a = np.array([1.0, 0.0])
    ket_b = np.array([0.0, 0.0, 1.0])

    ket, dims = product_state_ket(ket_a, ket_b)
    rho = np.outer(ket, ket.conj())

    rho_a = partial_trace(
        rho,
        dims,
        subsystem_to_trace="B",
    )

    rho_b = partial_trace(
        rho,
        dims,
        subsystem_to_trace="A",
    )

    np.testing.assert_allclose(
        rho_a,
        np.diag([1.0, 0.0]),
    )

    np.testing.assert_allclose(
        rho_b,
        np.diag([0.0, 0.0, 1.0]),
    )


def test_partial_trace_rejects_invalid_matrix_shape() -> None:
    rho = np.eye(3, dtype=np.complex128) / 3.0

    with pytest.raises(QuantumStateError, match="does not match"):
        partial_trace(
            rho,
            (2, 2),
            subsystem_to_trace="A",
        )


@pytest.mark.parametrize(
    "subsystem",
    [
        "C",
        "",
        None,
        1,
    ],
)
def test_partial_trace_rejects_invalid_subsystem(
    subsystem: object,
) -> None:
    rho = np.eye(4, dtype=np.complex128) / 4.0

    with pytest.raises(ValueError):
        partial_trace(
            rho,
            (2, 2),
            subsystem_to_trace=subsystem,
        )


def test_partial_trace_rejects_non_finite_matrix() -> None:
    rho = np.eye(4, dtype=np.complex128) / 4.0
    rho[0, 0] = np.inf

    with pytest.raises(QuantumStateError):
        partial_trace(
            rho,
            (2, 2),
            subsystem_to_trace="A",
        )


# ---------------------------------------------------------------------
# Matrices réduites
# ---------------------------------------------------------------------

def test_reduced_density_matrix_retains_A(
    bell_density: np.ndarray,
) -> None:
    result = reduced_density_matrix(
        bell_density,
        (2, 2),
        subsystem="A",
    )

    np.testing.assert_allclose(
        result,
        np.eye(2) / 2.0,
    )


def test_reduced_density_matrix_retains_B(
    bell_density: np.ndarray,
) -> None:
    result = reduced_density_matrix(
        bell_density,
        (2, 2),
        subsystem="B",
    )

    np.testing.assert_allclose(
        result,
        np.eye(2) / 2.0,
    )


def test_reduced_density_matrix_rejects_invalid_subsystem(
    bell_density: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        reduced_density_matrix(
            bell_density,
            (2, 2),
            subsystem="C",
        )


def test_reduced_state_method_of_bipartite_state(
    bell_density: np.ndarray,
    dimensions: BipartiteDimensions,
) -> None:
    state = BipartiteState(
        bell_density,
        dimensions,
    )

    rho_a = state.reduced_state("A")
    rho_b = state.reduced_state("B")

    np.testing.assert_allclose(
        rho_a,
        np.eye(2) / 2.0,
    )

    np.testing.assert_allclose(
        rho_b,
        np.eye(2) / 2.0,
    )


# ---------------------------------------------------------------------
# Pureté
# ---------------------------------------------------------------------

def test_purity_of_pure_state(
    bell_density: np.ndarray,
) -> None:
    assert purity(bell_density) == pytest.approx(1.0)


def test_purity_of_maximally_mixed_qubit() -> None:
    rho = np.eye(2, dtype=np.complex128) / 2.0

    assert purity(rho) == pytest.approx(0.5)


def test_purity_of_maximally_mixed_two_qubit_state() -> None:
    rho = np.eye(4, dtype=np.complex128) / 4.0

    assert purity(rho) == pytest.approx(0.25)


def test_purity_of_pure_product_state(
    product_ket: np.ndarray,
) -> None:
    rho = np.outer(product_ket, product_ket.conj())

    assert purity(rho) == pytest.approx(1.0)


def test_purity_rejects_non_square_matrix() -> None:
    with pytest.raises(QuantumStateError):
        purity(np.ones((2, 3)))


def test_purity_rejects_non_finite_matrix() -> None:
    rho = np.eye(2, dtype=np.complex128)
    rho[0, 0] = np.nan

    with pytest.raises(QuantumStateError):
        purity(rho)


def test_purity_uses_hermitian_part() -> None:
    rho = np.array(
        [
            [0.5, 0.2],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    hermitian = 0.5 * (rho + rho.conj().T)
    expected = float(np.trace(hermitian @ hermitian).real)

    assert purity(rho) == pytest.approx(expected)


# ---------------------------------------------------------------------
# Entropie de von Neumann
# ---------------------------------------------------------------------

def test_entropy_of_pure_state_is_zero(
    bell_density: np.ndarray,
) -> None:
    assert von_neumann_entropy(bell_density) == pytest.approx(
        0.0,
        abs=1e-12,
    )


def test_entropy_of_maximally_mixed_qubit_is_one_bit() -> None:
    rho = np.eye(2, dtype=np.complex128) / 2.0

    assert von_neumann_entropy(rho) == pytest.approx(1.0)


def test_entropy_of_maximally_mixed_four_dimensional_state() -> None:
    rho = np.eye(4, dtype=np.complex128) / 4.0

    assert von_neumann_entropy(rho) == pytest.approx(2.0)


def test_entropy_of_classical_binary_mixture() -> None:
    rho = np.diag(
        [0.25, 0.75]
    ).astype(np.complex128)

    expected = -(
        0.25 * math.log2(0.25)
        + 0.75 * math.log2(0.75)
    )

    assert von_neumann_entropy(rho) == pytest.approx(expected)


def test_entropy_rejects_non_hermitian_matrix() -> None:
    rho = np.array(
        [
            [0.5, 0.2],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError, match="not Hermitian"):
        von_neumann_entropy(rho)


def test_entropy_rejects_significantly_negative_eigenvalue() -> None:
    rho = np.diag(
        [1.1, -0.1]
    ).astype(np.complex128)

    with pytest.raises(QuantumStateError):
        von_neumann_entropy(rho)


def test_entropy_accepts_small_negative_roundoff() -> None:
    rho = np.diag(
        [1.0 + 5e-12, -5e-12]
    ).astype(np.complex128)

    result = von_neumann_entropy(
        rho,
        tolerance=1e-10,
    )

    assert result == pytest.approx(0.0, abs=1e-12)


def test_entropy_retains_small_positive_eigenvalues() -> None:
    epsilon = 1e-12

    rho = np.diag(
        [1.0 - epsilon, epsilon]
    ).astype(np.complex128)

    result = von_neumann_entropy(rho)

    expected = -(
        (1.0 - epsilon) * math.log2(1.0 - epsilon)
        + epsilon * math.log2(epsilon)
    )

    assert result > 0.0
    assert result == pytest.approx(expected, rel=1e-10)


def test_entropy_rejects_non_finite_matrix() -> None:
    rho = np.eye(2, dtype=np.complex128)
    rho[0, 0] = np.inf

    with pytest.raises(QuantumStateError):
        von_neumann_entropy(rho)


# ---------------------------------------------------------------------
# Validation des vecteurs d'état purs
# ---------------------------------------------------------------------

def test_pure_state_vector_must_be_one_dimensional() -> None:
    vector = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError):
        schmidt_coefficients(vector, (2, 2))


def test_pure_state_vector_must_have_correct_length() -> None:
    vector = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError, match="expected"):
        schmidt_coefficients(vector, (2, 2))


def test_pure_state_vector_must_be_normalized() -> None:
    vector = np.array(
        [2.0, 0.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError, match="normalized"):
        schmidt_coefficients(vector, (2, 2))


def test_pure_state_vector_rejects_non_finite_values() -> None:
    vector = np.array(
        [np.inf, 0.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    with pytest.raises(QuantumStateError):
        schmidt_coefficients(vector, (2, 2))


# ---------------------------------------------------------------------
# Coefficients de Schmidt
# ---------------------------------------------------------------------

def test_product_state_has_one_nonzero_schmidt_coefficient(
    product_ket: np.ndarray,
) -> None:
    coefficients = schmidt_coefficients(
        product_ket,
        (2, 2),
    )

    np.testing.assert_allclose(
        coefficients,
        [1.0, 0.0],
        atol=1e-14,
    )


def test_bell_state_has_equal_schmidt_coefficients(
    bell_ket: np.ndarray,
) -> None:
    coefficients = schmidt_coefficients(
        bell_ket,
        (2, 2),
    )

    expected = np.array(
        [1.0 / np.sqrt(2.0)] * 2
    )

    np.testing.assert_allclose(
        coefficients,
        expected,
    )


def test_schmidt_coefficients_are_descending(
    bell_ket: np.ndarray,
) -> None:
    coefficients = schmidt_coefficients(
        bell_ket,
        (2, 2),
    )

    assert np.all(np.diff(coefficients) <= 0.0)


def test_schmidt_coefficients_are_normalized(
    bell_ket: np.ndarray,
) -> None:
    coefficients = schmidt_coefficients(
        bell_ket,
        (2, 2),
    )

    assert np.sum(coefficients**2) == pytest.approx(1.0)


def test_schmidt_coefficients_preserve_weak_entanglement() -> None:
    epsilon = 1e-8

    ket = np.array(
        [
            np.sqrt(1.0 - epsilon**2),
            0.0,
            0.0,
            epsilon,
        ],
        dtype=np.complex128,
    )

    coefficients = schmidt_coefficients(
        ket,
        (2, 2),
    )

    assert coefficients[-1] > 0.0
    assert coefficients[-1] == pytest.approx(
        epsilon,
        rel=1e-8,
    )


def test_schmidt_coefficients_for_unequal_dimensions() -> None:
    ket = np.zeros(6, dtype=np.complex128)

    ket[0] = 1.0 / np.sqrt(2.0)
    ket[4] = 1.0 / np.sqrt(2.0)

    coefficients = schmidt_coefficients(
        ket,
        (2, 3),
    )

    np.testing.assert_allclose(
        coefficients,
        [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)],
    )


# ---------------------------------------------------------------------
# Entropie d'intrication des états purs
# ---------------------------------------------------------------------

def test_product_state_entanglement_entropy_is_zero(
    product_ket: np.ndarray,
) -> None:
    result = pure_state_entanglement_entropy(
        product_ket,
        (2, 2),
    )

    assert result == pytest.approx(0.0, abs=1e-12)


def test_bell_state_entanglement_entropy_is_one_bit(
    bell_ket: np.ndarray,
) -> None:
    result = pure_state_entanglement_entropy(
        bell_ket,
        (2, 2),
    )

    assert result == pytest.approx(1.0)


def test_entanglement_entropy_for_non_maximal_state() -> None:
    probability = 0.8

    ket = np.array(
        [
            np.sqrt(probability),
            0.0,
            0.0,
            np.sqrt(1.0 - probability),
        ],
        dtype=np.complex128,
    )

    expected = -(
        probability * math.log2(probability)
        + (1.0 - probability) * math.log2(1.0 - probability)
    )

    result = pure_state_entanglement_entropy(
        ket,
        (2, 2),
    )

    assert result == pytest.approx(expected)


def test_entanglement_entropy_preserves_weak_entanglement() -> None:
    epsilon = 1e-8

    ket = np.array(
        [
            np.sqrt(1.0 - epsilon**2),
            0.0,
            0.0,
            epsilon,
        ],
        dtype=np.complex128,
    )

    result = pure_state_entanglement_entropy(
        ket,
        (2, 2),
    )

    assert result > 0.0


# ---------------------------------------------------------------------
# États produits
# ---------------------------------------------------------------------

def test_product_state_ket_construction() -> None:
    state_a = np.array([1.0, 0.0])
    state_b = np.array([0.0, 1.0])

    ket, dims = product_state_ket(state_a, state_b)

    expected = np.array(
        [0.0, 1.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    np.testing.assert_allclose(ket, expected)

    assert dims == BipartiteDimensions(2, 2)


def test_product_state_ket_uses_tensor_order_A_then_B() -> None:
    state_a = np.array([0.0, 1.0])
    state_b = np.array([1.0, 0.0])

    ket, dims = product_state_ket(state_a, state_b)

    expected = np.array(
        [0.0, 0.0, 1.0, 0.0],
        dtype=np.complex128,
    )

    assert dims == BipartiteDimensions(2, 2)
    np.testing.assert_allclose(ket, expected)


def test_product_state_ket_supports_unequal_dimensions() -> None:
    state_a = np.array([1.0, 0.0])
    state_b = np.array([0.0, 0.0, 1.0])

    ket, dims = product_state_ket(state_a, state_b)

    assert dims == BipartiteDimensions(2, 3)
    assert ket.shape == (6,)

    expected = np.zeros(6, dtype=np.complex128)
    expected[2] = 1.0

    np.testing.assert_allclose(ket, expected)


def test_product_state_ket_normalizes_small_accepted_deviation() -> None:
    state_a = np.array([1.0 + 1e-12, 0.0])
    state_b = np.array([0.0, 1.0])

    ket, _ = product_state_ket(
        state_a,
        state_b,
        tolerance=1e-10,
    )

    assert np.linalg.norm(ket) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "state",
    [
        np.array([[1.0, 0.0]]),
        np.array([[1.0], [0.0]]),
    ],
)
def test_product_state_rejects_non_vector_subsystem_state(
    state: np.ndarray,
) -> None:
    with pytest.raises(QuantumStateError):
        product_state_ket(
            state,
            np.array([1.0, 0.0]),
        )


def test_product_state_rejects_non_normalized_first_subsystem() -> None:
    with pytest.raises(QuantumStateError, match="state_a"):
        product_state_ket(
            np.array([2.0, 0.0]),
            np.array([1.0, 0.0]),
        )


def test_product_state_rejects_non_normalized_second_subsystem() -> None:
    with pytest.raises(QuantumStateError, match="state_b"):
        product_state_ket(
            np.array([1.0, 0.0]),
            np.array([2.0, 0.0]),
        )


def test_product_state_rejects_non_finite_values() -> None:
    with pytest.raises(QuantumStateError):
        product_state_ket(
            np.array([np.nan, 0.0]),
            np.array([1.0, 0.0]),
        )


# ---------------------------------------------------------------------
# États de Bell
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "label",
    [
        "phi_plus",
        "phi_minus",
        "psi_plus",
        "psi_minus",
    ],
)
def test_bell_state_is_normalized(
    label: str,
) -> None:
    ket, dims = bell_state_ket(label)

    assert dims == BipartiteDimensions(2, 2)
    assert np.linalg.norm(ket) == pytest.approx(1.0)


def test_phi_plus_state() -> None:
    ket, _ = bell_state_ket("phi_plus")

    expected = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    np.testing.assert_allclose(ket, expected)


def test_phi_minus_state() -> None:
    ket, _ = bell_state_ket("phi_minus")

    expected = np.array(
        [1.0, 0.0, 0.0, -1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    np.testing.assert_allclose(ket, expected)


def test_psi_plus_state() -> None:
    ket, _ = bell_state_ket("psi_plus")

    expected = np.array(
        [0.0, 1.0, 1.0, 0.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    np.testing.assert_allclose(ket, expected)


def test_psi_minus_state() -> None:
    ket, _ = bell_state_ket("psi_minus")

    expected = np.array(
        [0.0, 1.0, -1.0, 0.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    np.testing.assert_allclose(ket, expected)


def test_invalid_bell_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="label"):
        bell_state_ket("invalid")


def test_bell_states_are_mutually_orthogonal() -> None:
    labels = (
        "phi_plus",
        "phi_minus",
        "psi_plus",
        "psi_minus",
    )

    states = [
        bell_state_ket(label)[0]
        for label in labels
    ]

    for i, state_i in enumerate(states):
        for j, state_j in enumerate(states):
            overlap = np.vdot(state_i, state_j)

            if i == j:
                assert overlap == pytest.approx(1.0)
            else:
                assert overlap == pytest.approx(0.0)


def test_bell_states_have_maximal_entanglement() -> None:
    labels = (
        "phi_plus",
        "phi_minus",
        "psi_plus",
        "psi_minus",
    )

    for label in labels:
        ket, dims = bell_state_ket(label)

        entropy = pure_state_entanglement_entropy(
            ket,
            dims,
        )

        assert entropy == pytest.approx(1.0)


# ---------------------------------------------------------------------
# Construction des matrices de densité
# ---------------------------------------------------------------------

def test_density_matrix_from_ket_returns_bipartite_state(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    assert isinstance(state, BipartiteState)


def test_density_matrix_from_ket_has_rank_one(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    eigenvalues = np.linalg.eigvalsh(state.density_matrix)

    assert np.count_nonzero(eigenvalues > 1e-12) == 1


def test_density_matrix_from_ket_has_unit_trace(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    assert np.trace(state.density_matrix) == pytest.approx(1.0)


def test_density_matrix_from_ket_has_unit_purity(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    assert state.purity == pytest.approx(1.0)


def test_density_matrix_from_ket_matches_outer_product(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    expected = np.outer(
        bell_ket,
        bell_ket.conj(),
    )

    np.testing.assert_allclose(
        state.density_matrix,
        expected,
    )


def test_density_matrix_from_ket_rejects_wrong_vector_length() -> None:
    with pytest.raises(QuantumStateError):
        density_matrix_from_ket(
            np.array([1.0, 0.0]),
            (2, 2),
        )


def test_density_matrix_from_ket_rejects_non_normalized_vector() -> None:
    with pytest.raises(QuantumStateError):
        density_matrix_from_ket(
            np.array([2.0, 0.0, 0.0, 0.0]),
            (2, 2),
        )


# ---------------------------------------------------------------------
# Relations physiques et cohérence globale
# ---------------------------------------------------------------------

def test_pure_bipartite_state_has_equal_subsystem_entropies(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    entropy_a = von_neumann_entropy(
        state.reduced_state("A")
    )

    entropy_b = von_neumann_entropy(
        state.reduced_state("B")
    )

    assert entropy_a == pytest.approx(entropy_b)


def test_bell_global_entropy_differs_from_reduced_entropy(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    global_entropy = state.entropy

    reduced_entropy = von_neumann_entropy(
        state.reduced_state("A")
    )

    assert global_entropy == pytest.approx(0.0, abs=1e-12)
    assert reduced_entropy == pytest.approx(1.0)


def test_product_state_has_zero_reduced_entropies(
    product_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        product_ket,
        (2, 2),
    )

    entropy_a = von_neumann_entropy(
        state.reduced_state("A")
    )

    entropy_b = von_neumann_entropy(
        state.reduced_state("B")
    )

    assert entropy_a == pytest.approx(0.0, abs=1e-12)
    assert entropy_b == pytest.approx(0.0, abs=1e-12)


def test_global_and_reduced_purities_for_bell_state(
    bell_ket: np.ndarray,
) -> None:
    state = density_matrix_from_ket(
        bell_ket,
        (2, 2),
    )

    assert state.purity == pytest.approx(1.0)

    assert purity(
        state.reduced_state("A")
    ) == pytest.approx(0.5)

    assert purity(
        state.reduced_state("B")
    ) == pytest.approx(0.5)


def test_partial_trace_is_consistent_with_reduced_density_matrix(
    bell_density: np.ndarray,
) -> None:
    traced = partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="B",
    )

    reduced = reduced_density_matrix(
        bell_density,
        (2, 2),
        subsystem="A",
    )

    np.testing.assert_allclose(traced, reduced)


# ---------------------------------------------------------------------
# Tests de robustesse et d'exécution
# ---------------------------------------------------------------------

def test_input_density_matrix_is_not_modified(
    bell_density: np.ndarray,
) -> None:
    original = bell_density.copy()

    validate_density_matrix(bell_density)

    np.testing.assert_array_equal(
        bell_density,
        original,
    )


def test_input_state_vector_is_not_modified(
    bell_ket: np.ndarray,
) -> None:
    original = bell_ket.copy()

    schmidt_coefficients(
        bell_ket,
        (2, 2),
    )

    np.testing.assert_array_equal(
        bell_ket,
        original,
    )


def test_partial_trace_does_not_modify_input(
    bell_density: np.ndarray,
) -> None:
    original = bell_density.copy()

    partial_trace(
        bell_density,
        (2, 2),
        subsystem_to_trace="A",
    )

    np.testing.assert_array_equal(
        bell_density,
        original,
    )


def test_self_test_function() -> None:
    from kno.quantum.entangled_state import _run_self_tests

    _run_self_tests()
