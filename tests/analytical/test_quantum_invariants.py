
# -*- coding: utf-8 -*-

"""
Tests analytiques des invariants de négativité quantique.

Module testé :
    src/kno/quantum/logarithmic_negativity.py

Conventions :
    - ordre tensoriel A ⊗ B ;
    - transposition partielle sur A ou B ;
    - norme de trace ;
    - logarithme en base 2 par défaut.

Périmètre :
    - validation des matrices de densité ;
    - transposition partielle ;
    - hermiticité et spectre ;
    - négativité ;
    - négativité logarithmique ;
    - critère PPT ;
    - états produits, mélangés et intriqués ;
    - cas 2 x 2 et 2 x 3 ;
    - tolérances numériques.

Ces tests ne prétendent pas établir la séparabilité
d'un état PPT dans les dimensions supérieures à 2 x 3.
"""

import numpy as np
import pytest

from kno.quantum.logarithmic_negativity import (
    LogarithmicNegativityError,
    is_ppt,
    logarithmic_negativity,
    minimum_partial_transpose_eigenvalue,
    negativity,
    partial_transpose,
    trace_norm,
    validate_bipartite_density_matrix,
    validate_density_matrix,
)


TOL = 1e-10


# ---------------------------------------------------------------------
# 1. États quantiques de référence
# ---------------------------------------------------------------------

def product_state_00():
    """État produit |00><00|."""
    ket = np.array(
        [1.0, 0.0, 0.0, 0.0],
        dtype=np.complex128,
    )
    return np.outer(ket, ket.conj())


def bell_state_phi_plus():
    """État de Bell |Phi+>."""
    ket = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    return np.outer(ket, ket.conj())


def maximally_mixed_two_qubits():
    """État maximalement mixte I/4."""
    return np.eye(4, dtype=np.complex128) / 4.0


def isotropic_two_qubit_state(p):
    """
    Mélange :
        rho = p |Phi+><Phi+| + (1-p) I/4

    Pour p > 1/3, l'état est NPT.
    Pour p <= 1/3, il est PPT.
    """
    return (
        p * bell_state_phi_plus()
        + (1.0 - p) * maximally_mixed_two_qubits()
    )


# ---------------------------------------------------------------------
# 2. Validation des matrices de densité
# ---------------------------------------------------------------------

def test_valid_density_matrix_is_accepted():
    rho = product_state_00()

    validated = validate_density_matrix(rho)

    assert validated.shape == (4, 4)
    assert np.allclose(validated, rho)
    assert np.trace(validated) == pytest.approx(1.0)


def test_density_matrix_validation_returns_copy():
    rho = product_state_00()

    validated = validate_density_matrix(rho)
    validated[0, 0] = 0.0

    assert rho[0, 0] == pytest.approx(1.0)


def test_nearly_hermitian_matrix_is_symmetrized():
    rho = product_state_00()
    rho[0, 1] = 1e-12

    validated = validate_density_matrix(
        rho,
        tolerance=1e-10,
    )

    assert np.allclose(
        validated,
        validated.conj().T,
        atol=1e-14,
    )


def test_non_hermitian_matrix_is_rejected():
    rho = product_state_00()
    rho[0, 1] = 0.1

    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(rho)


def test_non_normalized_matrix_is_rejected():
    rho = np.eye(4, dtype=np.complex128)

    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(rho)


def test_non_positive_matrix_is_rejected():
    rho = np.diag(
        [1.1, -0.1, 0.0, 0.0]
    ).astype(np.complex128)

    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(rho)


@pytest.mark.parametrize(
    "rho",
    [
        np.array([1.0, 0.0]),
        np.ones((2, 3)),
        np.empty((0, 0)),
        np.array([[1.0, np.nan], [0.0, 0.0]]),
        np.array([[1.0, np.inf], [0.0, 0.0]]),
    ],
)
def test_invalid_density_matrix_inputs_are_rejected(rho):
    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(rho)


@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1e-10,
        np.nan,
        np.inf,
        "invalid",
    ],
)
def test_invalid_density_matrix_tolerance_is_rejected(tolerance):
    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(
            product_state_00(),
            tolerance=tolerance,
        )


def test_bipartite_density_matrix_accepts_matching_dimensions():
    rho = product_state_00()

    validated = validate_bipartite_density_matrix(
        rho,
        (2, 2),
    )

    assert validated.shape == (4, 4)


@pytest.mark.parametrize(
    "dimensions",
    [
        (2, 3),
        (4, 1),
        (1, 4),
    ],
)
def test_bipartite_validation_rejects_incompatible_dimensions(
    dimensions,
):
    with pytest.raises(LogarithmicNegativityError):
        validate_bipartite_density_matrix(
            product_state_00(),
            dimensions,
        )


@pytest.mark.parametrize(
    "dimensions",
    [
        [2, 2],
        (2,),
        (2, 2, 1),
        (0, 2),
        (2, 0),
        (-1, 2),
        (2.0, 2),
        (True, 2),
    ],
)
def test_invalid_bipartite_dimensions_are_rejected(dimensions):
    with pytest.raises(LogarithmicNegativityError):
        validate_bipartite_density_matrix(
            product_state_00(),
            dimensions,
        )


# ---------------------------------------------------------------------
# 3. Transposition partielle
# ---------------------------------------------------------------------

def test_partial_transpose_preserves_trace():
    rho = bell_state_phi_plus()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert np.trace(rho_pt) == pytest.approx(1.0)


def test_partial_transpose_preserves_hermiticity():
    rho = bell_state_phi_plus()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert np.allclose(
        rho_pt,
        rho_pt.conj().T,
        atol=TOL,
    )


def test_partial_transpose_is_an_involution_on_subsystem_a():
    rho = bell_state_phi_plus()

    first = partial_transpose(
        rho,
        (2, 2),
        subsystem="A",
    )

    second = partial_transpose(
        first,
        (2, 2),
        subsystem="A",
    )

    assert np.allclose(second, rho, atol=TOL)


def test_partial_transpose_is_an_involution_on_subsystem_b():
    rho = bell_state_phi_plus()

    first = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    second = partial_transpose(
        first,
        (2, 2),
        subsystem="B",
    )

    assert np.allclose(second, rho, atol=TOL)


def test_partial_transpose_a_and_b_are_full_transposes_of_each_other():
    rho = bell_state_phi_plus()

    rho_pt_a = partial_transpose(
        rho,
        (2, 2),
        subsystem="A",
    )

    rho_pt_b = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert np.allclose(
        rho_pt_a,
        rho_pt_b.T,
        atol=TOL,
    )


def test_partial_transpose_returns_independent_array():
    rho = bell_state_phi_plus()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    rho_pt[0, 0] = 0.0

    assert not np.array_equal(rho_pt, rho)


@pytest.mark.parametrize(
    "subsystem",
    ["C", "AB", "", "a", "b", None],
)
def test_invalid_subsystem_is_rejected(subsystem):
    with pytest.raises(LogarithmicNegativityError):
        partial_transpose(
            bell_state_phi_plus(),
            (2, 2),
            subsystem=subsystem,
        )


def test_partial_transpose_preserves_product_state():
    rho = product_state_00()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert np.allclose(rho_pt, rho, atol=TOL)


def test_partial_transpose_of_maximally_mixed_state_is_unchanged():
    rho = maximally_mixed_two_qubits()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert np.allclose(rho_pt, rho, atol=TOL)


# ---------------------------------------------------------------------
# 4. Norme de trace
# ---------------------------------------------------------------------

def test_trace_norm_of_identity():
    identity = np.eye(3, dtype=np.complex128)

    assert trace_norm(identity) == pytest.approx(3.0)


def test_trace_norm_of_rank_one_projector():
    rho = product_state_00()

    assert trace_norm(rho) == pytest.approx(1.0)


def test_trace_norm_is_nonnegative():
    matrix = np.array(
        [
            [1.0, 2.0j],
            [-2.0j, 3.0],
        ],
        dtype=np.complex128,
    )

    assert trace_norm(matrix) >= 0.0


def test_trace_norm_is_invariant_under_adjoint():
    matrix = np.array(
        [
            [1.0 + 2.0j, 3.0],
            [0.5j, -2.0 + 1.0j],
        ],
        dtype=np.complex128,
    )

    assert trace_norm(matrix) == pytest.approx(
        trace_norm(matrix.conj().T)
    )


def test_trace_norm_is_homogeneous():
    matrix = np.array(
        [
            [1.0, 2.0j],
            [0.0, 3.0],
        ],
        dtype=np.complex128,
    )

    factor = 2.5

    assert trace_norm(factor * matrix) == pytest.approx(
        abs(factor) * trace_norm(matrix)
    )


@pytest.mark.parametrize(
    "matrix",
    [
        np.ones(3),
        np.ones((2, 3)),
        np.empty((0, 0)),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
    ],
)
def test_trace_norm_rejects_invalid_matrices(matrix):
    with pytest.raises(LogarithmicNegativityError):
        trace_norm(matrix)


# ---------------------------------------------------------------------
# 5. Négativité des états de référence
# ---------------------------------------------------------------------

def test_product_state_has_zero_negativity():
    assert negativity(
        product_state_00(),
        (2, 2),
    ) == pytest.approx(0.0, abs=TOL)


def test_product_state_has_zero_logarithmic_negativity():
    assert logarithmic_negativity(
        product_state_00(),
        (2, 2),
    ) == pytest.approx(0.0, abs=TOL)


def test_product_state_is_ppt():
    assert is_ppt(
        product_state_00(),
        (2, 2),
    )


def test_bell_state_has_negativity_one_half():
    assert negativity(
        bell_state_phi_plus(),
        (2, 2),
    ) == pytest.approx(0.5, abs=TOL)


def test_bell_state_has_logarithmic_negativity_one_bit():
    assert logarithmic_negativity(
        bell_state_phi_plus(),
        (2, 2),
    ) == pytest.approx(1.0, abs=TOL)


def test_bell_state_is_not_ppt():
    assert not is_ppt(
        bell_state_phi_plus(),
        (2, 2),
    )


def test_bell_state_has_negative_partial_transpose_eigenvalue():
    minimum = minimum_partial_transpose_eigenvalue(
        bell_state_phi_plus(),
        (2, 2),
    )

    assert minimum == pytest.approx(-0.5, abs=TOL)


def test_maximally_mixed_state_has_zero_negativity():
    rho = maximally_mixed_two_qubits()

    assert negativity(rho, (2, 2)) == pytest.approx(0.0, abs=TOL)
    assert logarithmic_negativity(rho, (2, 2)) == pytest.approx(
        0.0,
        abs=TOL,
    )
    assert is_ppt(rho, (2, 2))


# ---------------------------------------------------------------------
# 6. Équivalence des transpositions partielles A et B
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "rho",
    [
        product_state_00(),
        bell_state_phi_plus(),
        maximally_mixed_two_qubits(),
        isotropic_two_qubit_state(0.7),
    ],
)
def test_negativity_is_independent_of_transposed_subsystem(rho):
    neg_a = negativity(
        rho,
        (2, 2),
        subsystem="A",
    )

    neg_b = negativity(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert neg_a == pytest.approx(neg_b, abs=TOL)


@pytest.mark.parametrize(
    "rho",
    [
        product_state_00(),
        bell_state_phi_plus(),
        maximally_mixed_two_qubits(),
        isotropic_two_qubit_state(0.7),
    ],
)
def test_logarithmic_negativity_is_independent_of_transposed_subsystem(
    rho,
):
    value_a = logarithmic_negativity(
        rho,
        (2, 2),
        subsystem="A",
    )

    value_b = logarithmic_negativity(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert value_a == pytest.approx(value_b, abs=TOL)


# ---------------------------------------------------------------------
# 7. Relation entre négativité et négativité logarithmique
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "rho",
    [
        product_state_00(),
        bell_state_phi_plus(),
        isotropic_two_qubit_state(0.7),
        isotropic_two_qubit_state(0.4),
    ],
)
def test_logarithmic_negativity_matches_trace_norm_definition(rho):
    neg = negativity(rho, (2, 2))

    expected = np.log2(1.0 + 2.0 * neg)

    actual = logarithmic_negativity(
        rho,
        (2, 2),
    )

    assert actual == pytest.approx(expected, abs=TOL)


def test_logarithmic_negativity_changes_with_logarithm_base():
    rho = bell_state_phi_plus()

    base_two = logarithmic_negativity(
        rho,
        (2, 2),
        logarithm_base=2.0,
    )

    base_ten = logarithmic_negativity(
        rho,
        (2, 2),
        logarithm_base=10.0,
    )

    assert base_two == pytest.approx(1.0, abs=TOL)
    assert base_ten == pytest.approx(np.log10(2.0), abs=TOL)


@pytest.mark.parametrize(
    "base",
    [
        0.0,
        -1.0,
        1.0,
        np.nan,
        np.inf,
    ],
)
def test_invalid_logarithm_base_is_rejected(base):
    with pytest.raises(LogarithmicNegativityError):
        logarithmic_negativity(
            bell_state_phi_plus(),
            (2, 2),
            logarithm_base=base,
        )


# ---------------------------------------------------------------------
# 8. Famille d'états isotropes : seuil PPT
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("p", "expected_ppt"),
    [
        (0.0, True),
        (0.2, True),
        (1.0 / 3.0, True),
        (0.4, False),
        (0.7, False),
        (1.0, False),
    ],
)
def test_isotropic_state_ppt_threshold(p, expected_ppt):
    rho = isotropic_two_qubit_state(p)

    assert is_ppt(
        rho,
        (2, 2),
        tolerance=1e-9,
    ) is expected_ppt


@pytest.mark.parametrize(
    "p",
    [
        0.4,
        0.5,
        0.7,
        1.0,
    ],
)
def test_isotropic_state_negativity_formula(p):
    rho = isotropic_two_qubit_state(p)

    expected = max(0.0, (3.0 * p - 1.0) / 4.0)

    assert negativity(
        rho,
        (2, 2),
    ) == pytest.approx(expected, abs=TOL)


def test_isotropic_state_has_zero_negativity_at_ppt_boundary():
    rho = isotropic_two_qubit_state(1.0 / 3.0)

    assert negativity(
        rho,
        (2, 2),
        tolerance=1e-9,
    ) == pytest.approx(0.0, abs=1e-9)


def test_isotropic_state_has_positive_negativity_above_ppt_boundary():
    rho = isotropic_two_qubit_state(0.5)

    assert negativity(rho, (2, 2)) > 0.0
    assert not is_ppt(rho, (2, 2))


# ---------------------------------------------------------------------
# 9. Valeur propre minimale de la transposition partielle
# ---------------------------------------------------------------------

def test_product_state_minimum_partial_transpose_eigenvalue():
    minimum = minimum_partial_transpose_eigenvalue(
        product_state_00(),
        (2, 2),
    )

    assert minimum == pytest.approx(0.0, abs=TOL)


def test_bell_state_minimum_partial_transpose_eigenvalue():
    minimum = minimum_partial_transpose_eigenvalue(
        bell_state_phi_plus(),
        (2, 2),
    )

    assert minimum == pytest.approx(-0.5, abs=TOL)


def test_minimum_partial_transpose_eigenvalue_is_finite():
    minimum = minimum_partial_transpose_eigenvalue(
        maximally_mixed_two_qubits(),
        (2, 2),
    )

    assert np.isfinite(minimum)


# ---------------------------------------------------------------------
# 10. Système bipartite 2 x 3
# ---------------------------------------------------------------------

def test_product_state_in_two_by_three_system_is_ppt():
    ket_a = np.array(
        [1.0, 0.0],
        dtype=np.complex128,
    )

    ket_b = np.array(
        [0.0, 0.0, 1.0],
        dtype=np.complex128,
    )

    ket = np.kron(ket_a, ket_b)
    rho = np.outer(ket, ket.conj())

    assert is_ppt(rho, (2, 3))
    assert negativity(rho, (2, 3)) == pytest.approx(0.0, abs=TOL)


def test_maximally_mixed_two_by_three_state_is_ppt():
    rho = np.eye(6, dtype=np.complex128) / 6.0

    assert is_ppt(rho, (2, 3))
    assert negativity(rho, (2, 3)) == pytest.approx(0.0, abs=TOL)


def test_two_by_three_partial_transpose_preserves_trace():
    rho = np.eye(6, dtype=np.complex128) / 6.0

    rho_pt = partial_transpose(
        rho,
        (2, 3),
        subsystem="B",
    )

    assert np.trace(rho_pt) == pytest.approx(1.0)


# ---------------------------------------------------------------------
# 11. Cohérence du critère PPT
# ---------------------------------------------------------------------

def test_ppt_state_has_no_significant_negative_pt_eigenvalue():
    rho = maximally_mixed_two_qubits()

    minimum = minimum_partial_transpose_eigenvalue(
        rho,
        (2, 2),
    )

    assert minimum >= -TOL
    assert is_ppt(rho, (2, 2))


def test_npt_state_has_negative_pt_eigenvalue():
    rho = bell_state_phi_plus()

    minimum = minimum_partial_transpose_eigenvalue(
        rho,
        (2, 2),
    )

    assert minimum < -TOL
    assert not is_ppt(rho, (2, 2))


def test_ppt_and_zero_negativity_are_consistent_for_reference_states():
    states = [
        product_state_00(),
        maximally_mixed_two_qubits(),
        isotropic_two_qubit_state(0.2),
        isotropic_two_qubit_state(1.0 / 3.0),
    ]

    for rho in states:
        assert is_ppt(rho, (2, 2), tolerance=1e-9)
        assert negativity(
            rho,
            (2, 2),
            tolerance=1e-9,
        ) == pytest.approx(0.0, abs=1e-9)


def test_npt_and_positive_negativity_are_consistent_for_bell_state():
    rho = bell_state_phi_plus()

    assert not is_ppt(rho, (2, 2))
    assert negativity(rho, (2, 2)) > 0.0
    assert logarithmic_negativity(rho, (2, 2)) > 0.0


# ---------------------------------------------------------------------
# 12. Tolérance et robustesse numérique
# ---------------------------------------------------------------------

def test_small_negative_eigenvalue_within_validation_tolerance_is_accepted():
    rho = np.diag(
        [1.0 + 5e-11, -5e-11, 0.0, 0.0]
    ).astype(np.complex128)

    validated = validate_density_matrix(
        rho,
        tolerance=1e-10,
    )

    assert np.allclose(
        validated,
        validated.conj().T,
        atol=TOL,
    )


def test_negative_eigenvalue_outside_validation_tolerance_is_rejected():
    rho = np.diag(
        [1.0 + 1e-6, -1e-6, 0.0, 0.0]
    ).astype(np.complex128)

    with pytest.raises(LogarithmicNegativityError):
        validate_density_matrix(
            rho,
            tolerance=1e-10,
        )


def test_ppt_classification_respects_tolerance():
    rho = isotropic_two_qubit_state(1.0 / 3.0 + 1e-11)

    assert is_ppt(
        rho,
        (2, 2),
        tolerance=1e-9,
    )


def test_npt_classification_detects_violation_beyond_tolerance():
    rho = isotropic_two_qubit_state(0.5)

    assert not is_ppt(
        rho,
        (2, 2),
        tolerance=1e-10,
    )


# ---------------------------------------------------------------------
# 13. Tests de cohérence globale
# ---------------------------------------------------------------------

def test_partial_transpose_preserves_total_eigenvalue_sum():
    rho = bell_state_phi_plus()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    original_sum = np.trace(rho)
    transposed_sum = np.trace(rho_pt)

    assert transposed_sum == pytest.approx(original_sum)


def test_partial_transpose_does_not_change_matrix_dimension():
    rho = bell_state_phi_plus()

    rho_pt = partial_transpose(
        rho,
        (2, 2),
        subsystem="B",
    )

    assert rho_pt.shape == rho.shape


def test_bell_state_trace_norm_of_partial_transpose_is_two():
    rho_pt = partial_transpose(
        bell_state_phi_plus(),
        (2, 2),
        subsystem="B",
    )

    assert trace_norm(rho_pt) == pytest.approx(2.0, abs=TOL)


def test_bell_state_partial_transpose_spectrum():
    rho_pt = partial_transpose(
        bell_state_phi_plus(),
        (2, 2),
        subsystem="B",
    )

    eigenvalues = np.linalg.eigvalsh(rho_pt)

    expected = np.array(
        [-0.5, 0.5, 0.5, 0.5],
    )

    assert np.allclose(
        np.sort(eigenvalues),
        expected,
        atol=TOL,
    )
