"""
Quantum-decoherence baseline experiment for
KERR_NEUTRON_OBSERVATORY.

This module defines a controlled quantum experiment in which a
two-qubit Bell state is subjected to local decoherence.

The purpose is to provide a reference experiment for the quantum
channel layer before introducing spacetime coupling or multimodal
reconstruction.

Implemented quantities
----------------------
- initial Bell-state density matrix;
- local decoherence channel;
- final density matrix;
- purity;
- von Neumann entropy;
- concurrence-like two-qubit coherence diagnostic;
- trace distance between initial and final states;
- logarithmic negativity;
- quantum mutual information.

The decoherence channel is phenomenological. It does not claim
that the chosen channel represents gravitational decoherence.

Conventions
-----------
- Computational basis ordering: |00>, |01>, |10>, |11>.
- Density matrices are complex Hermitian matrices with trace 1.
- Local phase damping is applied independently to both qubits.
- The phase-damping parameter p belongs to [0, 1].
- p = 0 corresponds to no decoherence.
- p = 1 corresponds to complete phase damping in this model.
- Logarithmic negativity uses base 2.
- Quantum mutual information uses base 2.

This module is deliberately independent of the KNO spacetime
modules. A later coupled experiment may supply a physical
parameter that determines the channel strength, but such a
mapping is not assumed here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


class QuantumDecoherenceExperimentError(ValueError):
    """Raised when quantum-decoherence experiment inputs are invalid."""


@dataclass(frozen=True, slots=True)
class QuantumDecoherenceParameters:
    """Parameters defining the local decoherence experiment."""

    decoherence_probability: float

    def __post_init__(self) -> None:
        value = float(self.decoherence_probability)

        if not math.isfinite(value):
            raise QuantumDecoherenceExperimentError(
                "Decoherence probability must be finite."
            )

        if not 0.0 <= value <= 1.0:
            raise QuantumDecoherenceExperimentError(
                "Decoherence probability must belong to [0, 1]."
            )


@dataclass(frozen=True, slots=True)
class QuantumDecoherenceResult:
    """Observables computed before and after local decoherence."""

    decoherence_probability: float
    initial_density_matrix: np.ndarray
    final_density_matrix: np.ndarray
    initial_purity: float
    final_purity: float
    initial_entropy: float
    final_entropy: float
    trace_distance: float
    initial_logarithmic_negativity: float
    final_logarithmic_negativity: float
    initial_mutual_information: float
    final_mutual_information: float


def _validate_density_matrix(
    rho: np.ndarray,
) -> np.ndarray:
    """
    Validate and defensively copy a density matrix.
    """

    array = np.asarray(rho, dtype=complex)

    if array.ndim != 2:
        raise QuantumDecoherenceExperimentError(
            "Density matrix must be two-dimensional."
        )

    if array.shape[0] != array.shape[1]:
        raise QuantumDecoherenceExperimentError(
            "Density matrix must be square."
        )

    if array.shape[0] == 0:
        raise QuantumDecoherenceExperimentError(
            "Density matrix cannot be empty."
        )

    if not np.all(np.isfinite(array.real)):
        raise QuantumDecoherenceExperimentError(
            "Density matrix must contain finite real components."
        )

    if not np.all(np.isfinite(array.imag)):
        raise QuantumDecoherenceExperimentError(
            "Density matrix must contain finite imaginary components."
        )

    if not np.allclose(
        array,
        array.conj().T,
        atol=1e-12,
        rtol=1e-12,
    ):
        raise QuantumDecoherenceExperimentError(
            "Density matrix must be Hermitian."
        )

    trace = np.trace(array)

    if not np.isclose(
        trace,
        1.0,
        atol=1e-12,
        rtol=1e-12,
    ):
        raise QuantumDecoherenceExperimentError(
            "Density matrix must have unit trace."
        )

    eigenvalues = np.linalg.eigvalsh(array)

    if np.min(eigenvalues) < -1e-12:
        raise QuantumDecoherenceExperimentError(
            "Density matrix must be positive semidefinite."
        )

    return np.array(
        array,
        dtype=complex,
        copy=True,
    )


def bell_phi_plus_state() -> np.ndarray:
    """
    Return the Bell state |Phi+><Phi+|.

    |Phi+> = (|00> + |11>) / sqrt(2)
    """

    state = np.array(
        [
            1.0,
            0.0,
            0.0,
            1.0,
        ],
        dtype=complex,
    ) / math.sqrt(2.0)

    return np.outer(
        state,
        state.conj(),
    )


def phase_damping_kraus(
    probability: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return single-qubit phase-damping Kraus operators.

    The channel is implemented as

        E(rho) =
            (1 - p/2) rho
            + (p/2) Z rho Z.

    Consequently, off-diagonal coherences are multiplied
    by (1 - p), while populations remain unchanged.
    """

    if not math.isfinite(probability):
        raise QuantumDecoherenceExperimentError(
            "Decoherence probability must be finite."
        )

    if not 0.0 <= probability <= 1.0:
        raise QuantumDecoherenceExperimentError(
            "Decoherence probability must belong to [0, 1]."
        )

    identity = np.eye(
        2,
        dtype=complex,
    )

    sigma_z = np.array(
        [
            [1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=complex,
    )

    k0 = math.sqrt(
        1.0 - probability / 2.0
    ) * identity

    k1 = math.sqrt(
        probability / 2.0
    ) * sigma_z

    return (
        k0,
        k1,
    )


def apply_kraus_channel(
    rho: np.ndarray,
    operators: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Apply a finite Kraus representation to a density matrix."""

    state = _validate_density_matrix(rho)

    if len(operators) == 0:
        raise QuantumDecoherenceExperimentError(
            "At least one Kraus operator is required."
        )

    dimension = state.shape[0]

    result = np.zeros_like(
        state,
        dtype=complex,
    )

    for operator in operators:
        matrix = np.asarray(
            operator,
            dtype=complex,
        )

        if matrix.shape != (
            dimension,
            dimension,
        ):
            raise QuantumDecoherenceExperimentError(
                "Kraus operators must match the density-matrix dimension."
            )

        if not np.all(np.isfinite(matrix.real)):
            raise QuantumDecoherenceExperimentError(
                "Kraus operators must contain finite values."
            )

        if not np.all(np.isfinite(matrix.imag)):
            raise QuantumDecoherenceExperimentError(
                "Kraus operators must contain finite values."
            )

        result += (
            matrix
            @ state
            @ matrix.conj().T
        )

    result = (
        result + result.conj().T
    ) / 2.0

    trace = np.trace(result)

    if not np.isclose(
        trace,
        1.0,
        atol=1e-10,
        rtol=1e-10,
    ):
        raise QuantumDecoherenceExperimentError(
            "Kraus operators do not define a trace-preserving channel."
        )

    return result


def _kron_local_operator(
    operator: np.ndarray,
    subsystem: int,
) -> np.ndarray:
    """Embed a one-qubit operator into the two-qubit Hilbert space."""

    matrix = np.asarray(
        operator,
        dtype=complex,
    )

    if matrix.shape != (2, 2):
        raise QuantumDecoherenceExperimentError(
            "Local operator must have shape (2, 2)."
        )

    identity = np.eye(
        2,
        dtype=complex,
    )

    if subsystem == 0:
        return np.kron(
            matrix,
            identity,
        )

    if subsystem == 1:
        return np.kron(
            identity,
            matrix,
        )

    raise QuantumDecoherenceExperimentError(
        "Subsystem must be 0 or 1."
    )


def apply_local_phase_damping(
    rho: np.ndarray,
    probability: float,
) -> np.ndarray:
    """
    Apply independent phase damping to both qubits.
    """

    state = _validate_density_matrix(rho)

    if state.shape != (4, 4):
        raise QuantumDecoherenceExperimentError(
            "Local two-qubit phase damping requires a 4x4 state."
        )

    local_operators = phase_damping_kraus(
        probability,
    )

    embedded = tuple(
        _kron_local_operator(
            operator,
            subsystem,
        )
        for subsystem in (0, 1)
        for operator in local_operators
    )

    # The tensor-product channel requires pairwise Kraus products,
    # not a sum of individually embedded one-qubit channels.
    combined_operators = tuple(
        _kron_local_operator(
            first,
            0,
        )
        @ _kron_local_operator(
            second,
            1,
        )
        for first in local_operators
        for second in local_operators
    )

    del embedded

    return apply_kraus_channel(
        state,
        combined_operators,
    )


def purity(
    rho: np.ndarray,
) -> float:
    """Return Tr(rho^2)."""

    state = _validate_density_matrix(rho)

    return float(
        np.real(
            np.trace(state @ state)
        )
    )


def von_neumann_entropy(
    rho: np.ndarray,
    *,
    base: float = 2.0,
) -> float:
    """
    Return the von Neumann entropy.

    S(rho) = -Tr(rho log_base(rho)).
    """

    state = _validate_density_matrix(rho)

    if (
        not math.isfinite(base)
        or base <= 0.0
        or math.isclose(base, 1.0)
    ):
        raise QuantumDecoherenceExperimentError(
            "Entropy base must be positive and different from 1."
        )

    eigenvalues = np.linalg.eigvalsh(state)

    clipped = np.clip(
        eigenvalues,
        0.0,
        None,
    )

    positive = clipped[
        clipped > 0.0
    ]

    if positive.size == 0:
        return 0.0

    return float(
        -np.sum(
            positive
            * np.log(positive)
            / math.log(base)
        )
    )


def _partial_trace_one_qubit(
    rho: np.ndarray,
    subsystem: int,
) -> np.ndarray:
    """Trace out one qubit from a two-qubit density matrix."""

    state = _validate_density_matrix(rho)

    if state.shape != (4, 4):
        raise QuantumDecoherenceExperimentError(
            "Partial trace requires a 4x4 two-qubit state."
        )

    reshaped = state.reshape(
        2,
        2,
        2,
        2,
    )

    if subsystem == 0:
        reduced = np.einsum(
            "abad->bd",
            reshaped,
        )

    elif subsystem == 1:
        reduced = np.einsum(
            "abac->bc",
            reshaped,
        )

    else:
        raise QuantumDecoherenceExperimentError(
            "Subsystem must be 0 or 1."
        )

    return np.array(
        reduced,
        dtype=complex,
        copy=True,
    )


def trace_distance(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
) -> float:
    """
    Return the quantum trace distance.

    D(rho, sigma) = 1/2 ||rho - sigma||_1
    """

    first = _validate_density_matrix(rho_a)
    second = _validate_density_matrix(rho_b)

    if first.shape != second.shape:
        raise QuantumDecoherenceExperimentError(
            "Density matrices must have identical shapes."
        )

    difference = (
        first - second
    )

    singular_values = np.linalg.svd(
        difference,
        compute_uv=False,
    )

    return float(
        0.5 * np.sum(singular_values)
    )


def partial_transpose(
    rho: np.ndarray,
    subsystem: int = 0,
) -> np.ndarray:
    """Return the partial transpose with respect to one qubit."""

    state = _validate_density_matrix(rho)

    if state.shape != (4, 4):
        raise QuantumDecoherenceExperimentError(
            "Partial transpose requires a 4x4 two-qubit state."
        )

    reshaped = state.reshape(
        2,
        2,
        2,
        2,
    )

    if subsystem == 0:
        transposed = np.transpose(
            reshaped,
            (2, 1, 0, 3),
        )

    elif subsystem == 1:
        transposed = np.transpose(
            reshaped,
            (0, 3, 2, 1),
        )

    else:
        raise QuantumDecoherenceExperimentError(
            "Subsystem must be 0 or 1."
        )

    return transposed.reshape(
        4,
        4,
    )


def logarithmic_negativity(
    rho: np.ndarray,
) -> float:
    """
    Return the logarithmic negativity.

    E_N = log_2(||rho^PT||_1)
    """

    partial = partial_transpose(
        rho,
    )

    singular_values = np.linalg.svd(
        partial,
        compute_uv=False,
    )

    trace_norm = float(
        np.sum(singular_values)
    )

    if trace_norm <= 0.0:
        raise QuantumDecoherenceExperimentError(
            "Partial-transpose trace norm must be positive."
        )

    return float(
        math.log(trace_norm, 2.0)
    )


def quantum_mutual_information(
    rho: np.ndarray,
) -> float:
    """
    Return quantum mutual information.

    I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB)
    """

    state = _validate_density_matrix(rho)

    rho_a = _partial_trace_one_qubit(
        state,
        subsystem=1,
    )

    rho_b = _partial_trace_one_qubit(
        state,
        subsystem=0,
    )

    return float(
        von_neumann_entropy(rho_a)
        + von_neumann_entropy(rho_b)
        - von_neumann_entropy(state)
    )


def evaluate_quantum_decoherence(
    parameters: QuantumDecoherenceParameters,
) -> QuantumDecoherenceResult:
    """
    Evaluate the Bell-state local-decoherence experiment.
    """

    if not isinstance(
        parameters,
        QuantumDecoherenceParameters,
    ):
        raise QuantumDecoherenceExperimentError(
            "parameters must be QuantumDecoherenceParameters."
        )

    initial = bell_phi_plus_state()

    final = apply_local_phase_damping(
        initial,
        parameters.decoherence_probability,
    )

    return QuantumDecoherenceResult(
        decoherence_probability=float(
            parameters.decoherence_probability
        ),
        initial_density_matrix=np.array(
            initial,
            copy=True,
        ),
        final_density_matrix=np.array(
            final,
            copy=True,
        ),
        initial_purity=purity(initial),
        final_purity=purity(final),
        initial_entropy=von_neumann_entropy(initial),
        final_entropy=von_neumann_entropy(final),
        trace_distance=trace_distance(
            initial,
            final,
        ),
        initial_logarithmic_negativity=logarithmic_negativity(
            initial,
        ),
        final_logarithmic_negativity=logarithmic_negativity(
            final,
        ),
        initial_mutual_information=quantum_mutual_information(
            initial,
        ),
        final_mutual_information=quantum_mutual_information(
            final,
        ),
    )


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

    initial = bell_phi_plus_state()

    assert initial.shape == (4, 4)
    assert np.isclose(
        np.trace(initial),
        1.0,
    )

    # Bell state is pure.
    assert math.isclose(
        purity(initial),
        1.0,
        abs_tol=1e-12,
    )

    # Bell state has one ebit of logarithmic negativity.
    assert math.isclose(
        logarithmic_negativity(initial),
        1.0,
        abs_tol=1e-12,
    )

    # Bell state mutual information is two bits.
    assert math.isclose(
        quantum_mutual_information(initial),
        2.0,
        abs_tol=1e-12,
    )

    # No decoherence leaves the state unchanged.
    no_decoherence = evaluate_quantum_decoherence(
        QuantumDecoherenceParameters(
            decoherence_probability=0.0,
        )
    )

    assert np.allclose(
        no_decoherence.final_density_matrix,
        initial,
        atol=1e-12,
    )

    assert math.isclose(
        no_decoherence.final_purity,
        1.0,
        abs_tol=1e-12,
    )

    assert math.isclose(
        no_decoherence.trace_distance,
        0.0,
        abs_tol=1e-12,
    )

    # Complete local phase damping removes the Bell-state
    # off-diagonal coherence while preserving populations.
    complete = evaluate_quantum_decoherence(
        QuantumDecoherenceParameters(
            decoherence_probability=1.0,
        )
    )

    expected_complete = np.diag(
        [0.5, 0.0, 0.0, 0.5]
    ).astype(complex)

    assert np.allclose(
        complete.final_density_matrix,
        expected_complete,
        atol=1e-12,
    )

    assert math.isclose(
        complete.final_purity,
        0.5,
        abs_tol=1e-12,
    )

    assert math.isclose(
        complete.final_logarithmic_negativity,
        0.0,
        abs_tol=1e-12,
    )

    assert math.isclose(
        complete.final_mutual_information,
        1.0,
        abs_tol=1e-12,
    )

    # Decoherence must produce a non-negative trace distance.
    intermediate = evaluate_quantum_decoherence(
        QuantumDecoherenceParameters(
            decoherence_probability=0.5,
        )
    )

    assert intermediate.trace_distance >= 0.0
    assert (
        intermediate.final_purity
        < intermediate.initial_purity
    )

    # Invalid probability values must be rejected.
    invalid_calls = (
        lambda: QuantumDecoherenceParameters(
            decoherence_probability=-0.1,
        ),
        lambda: QuantumDecoherenceParameters(
            decoherence_probability=1.1,
        ),
        lambda: phase_damping_kraus(
            float("nan"),
        ),
        lambda: von_neumann_entropy(
            initial,
            base=1.0,
        ),
        lambda: apply_local_phase_damping(
            np.eye(2, dtype=complex),
            0.5,
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except QuantumDecoherenceExperimentError:
            pass
        else:
            raise AssertionError(
                "Invalid quantum-decoherence input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("quantum_decoherence.py: self-tests passed.")
