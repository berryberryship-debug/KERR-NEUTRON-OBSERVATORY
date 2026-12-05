
"""
Quantum channels for bipartite photon states.

This module implements idealized finite-dimensional quantum channels
using Kraus operators. It separates mathematical channel operations
from their physical implementation.

Implemented
-----------
- Kraus-operator validation;
- completely positive trace-preserving (CPTP) channels;
- general channel application;
- unitary channels;
- qubit depolarizing channels;
- qubit dephasing channels;
- qubit amplitude-damping channels;
- local channels acting on subsystem A or B of A ⊗ B.

Not implemented
---------------
- gravitationally induced decoherence;
- propagation through curved spacetime;
- detector noise;
- experimental calibration;
- communication-capacity optimization.

Conventions
-----------
- Density matrices use the computational basis.
- Bipartite tensor ordering is A ⊗ B.
- Channels act as

      E(rho) = sum_k K_k rho K_k†

- Trace preservation requires

      sum_k K_k† K_k = I

- Depolarizing parameter p uses

      E(rho) = (1-p) rho + p I/d

- Dephasing parameter p uses

      E(rho) = (1-p) rho + p Z rho Z

Numerical policy
----------------
Tolerance controls numerical validation. Small positive eigenvalues
are retained. Small negative eigenvalues within tolerance are accepted
as numerical round-off.

All implemented channels are trace-preserving.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt


Array = npt.NDArray[np.complex128]
Subsystem = Literal["A", "B"]


class QuantumChannelError(ValueError):
    """Raised when a quantum channel or its input is mathematically invalid."""


def _as_complex_matrix(
    value: npt.ArrayLike,
    *,
    name: str,
) -> Array:
    """Return a finite complex matrix copy."""
    try:
        matrix = np.asarray(value, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QuantumChannelError(
            f"{name} cannot be converted to a complex matrix."
        ) from exc

    if matrix.ndim != 2:
        raise QuantumChannelError(
            f"{name} must be a two-dimensional matrix."
        )

    if not np.all(np.isfinite(matrix)):
        raise QuantumChannelError(
            f"{name} contains non-finite values."
        )

    return np.array(matrix, dtype=np.complex128, copy=True)


def _immutable_complex_matrix(matrix: Array) -> Array:
    """Return a complex matrix backed by an immutable bytes buffer.

    Unlike setflags(write=False) on an owning ndarray, the returned
    array cannot have write access re-enabled with setflags(write=True).
    """
    contiguous = np.ascontiguousarray(
        matrix,
        dtype=np.complex128,
    )
    immutable_buffer = contiguous.tobytes(order="C")

    return np.frombuffer(
        immutable_buffer,
        dtype=np.complex128,
    ).reshape(contiguous.shape)


def _validate_tolerance(tolerance: float) -> float:
    """Validate a positive finite real numerical tolerance."""
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, Real)
    ):
        raise QuantumChannelError(
            "Tolerance must be a positive finite real number."
        )

    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QuantumChannelError(
            "Tolerance must be a positive finite real number."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise QuantumChannelError(
            "Tolerance must be positive and finite."
        )

    return value


def _validate_probability(
    probability: float,
    *,
    name: str = "probability",
) -> float:
    """Validate a probability in the closed interval [0, 1]."""
    if (
        isinstance(probability, (bool, np.bool_))
        or not isinstance(probability, Real)
    ):
        raise QuantumChannelError(
            f"{name} must be a real scalar."
        )

    try:
        value = float(probability)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QuantumChannelError(
            f"{name} must be a real scalar."
        ) from exc

    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise QuantumChannelError(
            f"{name} must be finite and lie in [0, 1]."
        )

    return value


def _validate_subsystem(subsystem: str) -> Subsystem:
    """Validate and return a local subsystem identifier."""
    if not isinstance(subsystem, str) or subsystem not in ("A", "B"):
        raise QuantumChannelError(
            "Subsystem must be 'A' or 'B'."
        )

    return subsystem


def _validate_density_matrix(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float,
) -> Array:
    """Validate Hermiticity, unit trace and positive semidefiniteness."""
    tol = _validate_tolerance(tolerance)

    rho = _as_complex_matrix(
        density_matrix,
        name="density_matrix",
    )

    if rho.shape[0] != rho.shape[1]:
        raise QuantumChannelError(
            "Density matrix must be square."
        )

    if rho.shape[0] < 1:
        raise QuantumChannelError(
            "Density matrix cannot be empty."
        )

    hermiticity_error = float(
        np.linalg.norm(rho - rho.conj().T, ord="fro")
    )

    if not np.isfinite(hermiticity_error) or hermiticity_error > tol:
        raise QuantumChannelError(
            "Density matrix is not Hermitian: "
            f"error={hermiticity_error:.3e}."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if (
        abs(float(trace.imag)) > tol
        or abs(float(trace.real) - 1.0) > tol
    ):
        raise QuantumChannelError(
            f"Density matrix must have unit trace; found {trace}."
        )

    try:
        eigenvalues = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise QuantumChannelError(
            "Density matrix eigendecomposition failed."
        ) from exc

    minimum_eigenvalue = float(eigenvalues.min())

    if minimum_eigenvalue < -tol:
        raise QuantumChannelError(
            "Density matrix is not positive semidefinite: "
            f"minimum eigenvalue={minimum_eigenvalue:.3e}."
        )

    return np.array(rho, dtype=np.complex128, copy=True)


def _validate_kraus_operators(
    kraus_operators: Sequence[npt.ArrayLike],
    *,
    tolerance: float,
) -> tuple[Array, ...]:
    """Validate a square trace-preserving Kraus representation."""
    tol = _validate_tolerance(tolerance)

    try:
        operators_input = tuple(kraus_operators)
    except (TypeError, ValueError) as exc:
        raise QuantumChannelError(
            "kraus_operators must be a non-empty sequence."
        ) from exc

    if not operators_input:
        raise QuantumChannelError(
            "At least one Kraus operator is required."
        )

    operators = tuple(
        _as_complex_matrix(
            operator,
            name=f"Kraus operator {index}",
        )
        for index, operator in enumerate(operators_input)
    )

    dimension = operators[0].shape[0]

    if dimension < 1 or operators[0].shape[1] != dimension:
        raise QuantumChannelError(
            "Kraus operators must be non-empty square matrices."
        )

    for index, operator in enumerate(operators):
        if operator.shape != (dimension, dimension):
            raise QuantumChannelError(
                f"Kraus operator {index} has shape {operator.shape}; "
                f"expected {(dimension, dimension)}."
            )

    completeness = np.zeros(
        (dimension, dimension),
        dtype=np.complex128,
    )

    for operator in operators:
        completeness += operator.conj().T @ operator

    if not np.all(np.isfinite(completeness)):
        raise QuantumChannelError(
            "Kraus completeness operator contains non-finite values."
        )

    identity = np.eye(
        dimension,
        dtype=np.complex128,
    )

    completeness_error = float(
        np.linalg.norm(completeness - identity, ord="fro")
    )

    if not np.isfinite(completeness_error) or completeness_error > tol:
        raise QuantumChannelError(
            "Kraus operators are not trace-preserving: "
            f"completeness error={completeness_error:.3e}."
        )

    return operators


def _is_unitary(
    matrix: Array,
    *,
    tolerance: float,
) -> bool:
    """Return whether a square matrix is unitary within tolerance."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = np.linalg.norm(
        matrix.conj().T @ matrix - identity,
        ord="fro",
    )

    return bool(np.isfinite(error) and error <= tolerance)


@dataclass(frozen=True, slots=True, init=False)
class QuantumChannel:
    """Validated finite-dimensional CPTP quantum channel.

    Internal Kraus operators and public defensive copies are backed
    by immutable bytes buffers.
    """

    dimension: int
    tolerance: float
    _kraus_operators: tuple[Array, ...]

    def __init__(
        self,
        kraus_operators: Sequence[npt.ArrayLike],
        tolerance: float = 1e-10,
    ) -> None:
        tol = _validate_tolerance(tolerance)

        operators = _validate_kraus_operators(
            kraus_operators,
            tolerance=tol,
        )

        frozen_operators = tuple(
            _immutable_complex_matrix(operator)
            for operator in operators
        )

        object.__setattr__(
            self,
            "dimension",
            operators[0].shape[0],
        )
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(
            self,
            "_kraus_operators",
            frozen_operators,
        )

    @property
    def kraus_operators(self) -> tuple[Array, ...]:
        """Return independent immutable copies of the Kraus operators."""
        return tuple(
            _immutable_complex_matrix(operator)
            for operator in self._kraus_operators
        )

    def apply(self, density_matrix: npt.ArrayLike) -> Array:
        """Apply this channel to a validated density matrix."""
        return apply_kraus_channel(
            density_matrix,
            self._kraus_operators,
            tolerance=self.tolerance,
        )


def apply_kraus_channel(
    density_matrix: npt.ArrayLike,
    kraus_operators: Sequence[npt.ArrayLike],
    tolerance: float = 1e-10,
) -> Array:
    """Apply a trace-preserving Kraus channel to a density matrix."""
    tol = _validate_tolerance(tolerance)

    rho = _validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    operators = _validate_kraus_operators(
        kraus_operators,
        tolerance=tol,
    )

    if rho.shape != operators[0].shape:
        raise QuantumChannelError(
            f"Density matrix shape {rho.shape} is incompatible with "
            f"Kraus dimension {operators[0].shape}."
        )

    result = np.zeros_like(rho)

    for operator in operators:
        result += operator @ rho @ operator.conj().T

    return _validate_density_matrix(
        result,
        tolerance=max(tol, 100.0 * np.finfo(float).eps),
    )


def unitary_channel(
    density_matrix: npt.ArrayLike,
    unitary: npt.ArrayLike,
    tolerance: float = 1e-10,
) -> Array:
    """Apply the unitary channel rho -> U rho U†."""
    tol = _validate_tolerance(tolerance)

    matrix = _as_complex_matrix(
        unitary,
        name="unitary",
    )

    if matrix.shape[0] != matrix.shape[1]:
        raise QuantumChannelError(
            "Unitary operator must be square."
        )

    if not _is_unitary(matrix, tolerance=tol):
        raise QuantumChannelError(
            "The supplied operator is not unitary."
        )

    return apply_kraus_channel(
        density_matrix,
        [matrix],
        tolerance=tol,
    )


def depolarizing_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    tolerance: float = 1e-10,
) -> Array:
    """Apply the qubit depolarizing channel.

    Definition:

        E(rho) = (1-p) rho + p I/2

    The input must be a 2x2 density matrix.
    """
    p = _validate_probability(
        probability,
        name="depolarizing probability",
    )
    tol = _validate_tolerance(tolerance)

    rho = _validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    if rho.shape != (2, 2):
        raise QuantumChannelError(
            "Depolarizing channel currently requires a qubit state."
        )

    identity = np.eye(2, dtype=np.complex128)

    pauli_x = np.array(
        [[0, 1], [1, 0]],
        dtype=np.complex128,
    )

    pauli_y = np.array(
        [[0, -1j], [1j, 0]],
        dtype=np.complex128,
    )

    pauli_z = np.array(
        [[1, 0], [0, -1]],
        dtype=np.complex128,
    )

    kraus = [
        np.sqrt(1.0 - 3.0 * p / 4.0) * identity,
        np.sqrt(p / 4.0) * pauli_x,
        np.sqrt(p / 4.0) * pauli_y,
        np.sqrt(p / 4.0) * pauli_z,
    ]

    return apply_kraus_channel(
        rho,
        kraus,
        tolerance=tol,
    )


def dephasing_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    tolerance: float = 1e-10,
) -> Array:
    """Apply a qubit phase-flip dephasing channel.

    Definition:

        E(rho) = (1-p) rho + p Z rho Z

    The off-diagonal elements are multiplied by (1-2p).
    """
    p = _validate_probability(
        probability,
        name="dephasing probability",
    )
    tol = _validate_tolerance(tolerance)

    rho = _validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    if rho.shape != (2, 2):
        raise QuantumChannelError(
            "Dephasing channel currently requires a qubit state."
        )

    identity = np.eye(2, dtype=np.complex128)

    sigma_z = np.array(
        [[1, 0], [0, -1]],
        dtype=np.complex128,
    )

    kraus = [
        np.sqrt(1.0 - p) * identity,
        np.sqrt(p) * sigma_z,
    ]

    return apply_kraus_channel(
        rho,
        kraus,
        tolerance=tol,
    )


def amplitude_damping_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    tolerance: float = 1e-10,
) -> Array:
    """Apply the standard zero-temperature qubit amplitude-damping channel.

    The computational basis convention is:

        |0> = ground state
        |1> = excited state

    The parameter gamma is the probability of decay from |1> to |0>.
    """
    gamma = _validate_probability(
        probability,
        name="amplitude-damping probability",
    )
    tol = _validate_tolerance(tolerance)

    rho = _validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    if rho.shape != (2, 2):
        raise QuantumChannelError(
            "Amplitude damping currently requires a qubit state."
        )

    k0 = np.array(
        [
            [1.0, 0.0],
            [0.0, np.sqrt(1.0 - gamma)],
        ],
        dtype=np.complex128,
    )

    k1 = np.array(
        [
            [0.0, np.sqrt(gamma)],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    return apply_kraus_channel(
        rho,
        [k0, k1],
        tolerance=tol,
    )


def apply_local_channel(
    density_matrix: npt.ArrayLike,
    kraus_operators: Sequence[npt.ArrayLike],
    subsystem: Subsystem,
    tolerance: float = 1e-10,
) -> Array:
    """Apply a local qubit channel to subsystem A or B of A ⊗ B.

    The joint input is a 4x4 density matrix.

    For subsystem A:

        K_local = K ⊗ I

    For subsystem B:

        K_local = I ⊗ K
    """
    tol = _validate_tolerance(tolerance)
    subsystem = _validate_subsystem(subsystem)

    rho = _validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    if rho.shape != (4, 4):
        raise QuantumChannelError(
            "Local photon channels require a 4x4 bipartite density matrix."
        )

    local_operators = _validate_kraus_operators(
        kraus_operators,
        tolerance=tol,
    )

    if local_operators[0].shape != (2, 2):
        raise QuantumChannelError(
            "Local photon Kraus operators must be 2x2 matrices."
        )

    identity = np.eye(2, dtype=np.complex128)

    if subsystem == "A":
        joint_operators = [
            np.kron(operator, identity)
            for operator in local_operators
        ]
    else:
        joint_operators = [
            np.kron(identity, operator)
            for operator in local_operators
        ]

    return apply_kraus_channel(
        rho,
        joint_operators,
        tolerance=tol,
    )


def apply_local_depolarizing_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    subsystem: Subsystem,
    tolerance: float = 1e-10,
) -> Array:
    """Apply the qubit depolarizing channel locally to A or B."""
    p = _validate_probability(
        probability,
        name="depolarizing probability",
    )

    identity = np.eye(2, dtype=np.complex128)

    pauli_x = np.array(
        [[0, 1], [1, 0]],
        dtype=np.complex128,
    )

    pauli_y = np.array(
        [[0, -1j], [1j, 0]],
        dtype=np.complex128,
    )

    pauli_z = np.array(
        [[1, 0], [0, -1]],
        dtype=np.complex128,
    )

    kraus = [
        np.sqrt(1.0 - 3.0 * p / 4.0) * identity,
        np.sqrt(p / 4.0) * pauli_x,
        np.sqrt(p / 4.0) * pauli_y,
        np.sqrt(p / 4.0) * pauli_z,
    ]

    return apply_local_channel(
        density_matrix,
        kraus,
        subsystem=subsystem,
        tolerance=tolerance,
    )


def apply_local_dephasing_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    subsystem: Subsystem,
    tolerance: float = 1e-10,
) -> Array:
    """Apply the qubit phase-flip channel locally to A or B."""
    p = _validate_probability(
        probability,
        name="dephasing probability",
    )

    identity = np.eye(2, dtype=np.complex128)

    sigma_z = np.array(
        [[1, 0], [0, -1]],
        dtype=np.complex128,
    )

    kraus = [
        np.sqrt(1.0 - p) * identity,
        np.sqrt(p) * sigma_z,
    ]

    return apply_local_channel(
        density_matrix,
        kraus,
        subsystem=subsystem,
        tolerance=tolerance,
    )


def apply_local_amplitude_damping_channel(
    density_matrix: npt.ArrayLike,
    probability: float,
    subsystem: Subsystem,
    tolerance: float = 1e-10,
) -> Array:
    """Apply zero-temperature amplitude damping locally to A or B."""
    gamma = _validate_probability(
        probability,
        name="amplitude-damping probability",
    )

    k0 = np.array(
        [
            [1.0, 0.0],
            [0.0, np.sqrt(1.0 - gamma)],
        ],
        dtype=np.complex128,
    )

    k1 = np.array(
        [
            [0.0, np.sqrt(gamma)],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    return apply_local_channel(
        density_matrix,
        [k0, k1],
        subsystem=subsystem,
        tolerance=tolerance,
    )


def _run_self_tests() -> None:
    """Run deterministic mathematical consistency tests."""
    from numpy.testing import assert_allclose

    tolerance = 1e-10

    rho_0 = np.array(
        [[1, 0], [0, 0]],
        dtype=np.complex128,
    )

    rho_1 = np.array(
        [[0, 0], [0, 1]],
        dtype=np.complex128,
    )

    identity = np.eye(2, dtype=np.complex128)

    # Identity channel.
    assert_allclose(
        unitary_channel(rho_0, identity),
        rho_0,
        atol=tolerance,
    )

    # Depolarizing channel endpoints.
    assert_allclose(
        depolarizing_channel(rho_0, 0.0),
        rho_0,
        atol=tolerance,
    )

    assert_allclose(
        depolarizing_channel(rho_0, 1.0),
        0.5 * identity,
        atol=tolerance,
    )

    # Dephasing removes coherence at p=0.5.
    plus = np.array(
        [1.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    rho_plus = np.outer(plus, plus.conj())

    assert_allclose(
        dephasing_channel(rho_plus, 0.5),
        0.5 * identity,
        atol=tolerance,
    )

    # Complete amplitude damping maps |1> to |0>.
    assert_allclose(
        amplitude_damping_channel(rho_1, 1.0),
        rho_0,
        atol=tolerance,
    )

    # General Kraus channel.
    channel = QuantumChannel([identity])

    assert channel.dimension == 2

    assert_allclose(
        channel.apply(rho_1),
        rho_1,
        atol=tolerance,
    )

    # Immutable Kraus storage and defensive copies.
    exposed = channel.kraus_operators[0]

    assert not exposed.flags.writeable

    try:
        exposed.setflags(write=True)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Kraus operator write protection can be disabled."
        )

    try:
        exposed[0, 0] = 9
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Kraus operator mutation was accepted."
        )

    assert channel.kraus_operators[0][0, 0] == 1

    second_exposed = channel.kraus_operators[0]

    assert not np.shares_memory(exposed, second_exposed)

    # Bell state |Phi+>.
    bell = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    rho_bell = np.outer(bell, bell.conj())

    # Local phase flip on A transforms Phi+ into Phi-.
    phi_minus = np.array(
        [1.0, 0.0, 0.0, -1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    expected_phi_minus = np.outer(
        phi_minus,
        phi_minus.conj(),
    )

    assert_allclose(
        apply_local_dephasing_channel(
            rho_bell,
            probability=1.0,
            subsystem="A",
        ),
        expected_phi_minus,
        atol=tolerance,
    )

    # Complete depolarization on A gives I/2 tensor rho_B.
    rho_b = 0.5 * identity

    expected_local_depolarized = np.kron(
        0.5 * identity,
        rho_b,
    )

    assert_allclose(
        apply_local_depolarizing_channel(
            rho_bell,
            probability=1.0,
            subsystem="A",
        ),
        expected_local_depolarized,
        atol=tolerance,
    )

    # Local amplitude damping on A maps |11> to |01>.
    ket_11 = np.array(
        [0.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    )

    rho_11 = np.outer(ket_11, ket_11.conj())

    ket_01 = np.array(
        [0.0, 1.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    expected_01 = np.outer(ket_01, ket_01.conj())

    assert_allclose(
        apply_local_amplitude_damping_channel(
            rho_11,
            probability=1.0,
            subsystem="A",
        ),
        expected_01,
        atol=tolerance,
    )

    # Local amplitude damping on B maps |11> to |10>.
    ket_10 = np.array(
        [0.0, 0.0, 1.0, 0.0],
        dtype=np.complex128,
    )

    expected_10 = np.outer(ket_10, ket_10.conj())

    assert_allclose(
        apply_local_amplitude_damping_channel(
            rho_11,
            probability=1.0,
            subsystem="B",
        ),
        expected_10,
        atol=tolerance,
    )

    # Trace and Hermiticity after local channels.
    for subsystem in ("A", "B"):
        output = apply_local_dephasing_channel(
            rho_bell,
            probability=0.37,
            subsystem=subsystem,
        )

        assert_allclose(
            np.trace(output),
            1.0,
            atol=tolerance,
        )

        assert_allclose(
            output,
            output.conj().T,
            atol=tolerance,
        )

        assert np.min(np.linalg.eigvalsh(output)) >= -tolerance

    # Reject invalid Kraus completeness.
    try:
        QuantumChannel([2.0 * identity])
    except QuantumChannelError:
        pass
    else:
        raise AssertionError(
            "Non-trace-preserving Kraus operators were accepted."
        )

    # Reject invalid density matrix.
    try:
        apply_kraus_channel(
            np.eye(2, dtype=np.complex128),
            [identity],
        )
    except QuantumChannelError:
        pass
    else:
        raise AssertionError(
            "A non-unit-trace density matrix was accepted."
        )

    # Reject non-unitary operator.
    try:
        unitary_channel(rho_0, np.diag([1.0, 2.0]))
    except QuantumChannelError:
        pass
    else:
        raise AssertionError(
            "A non-unitary operator was accepted."
        )

    # Reject boolean probability and tolerance.
    for invalid_probability in (True, np.bool_(False)):
        try:
            _validate_probability(invalid_probability)
        except QuantumChannelError:
            pass
        else:
            raise AssertionError(
                "A boolean probability was accepted."
            )

    try:
        _validate_tolerance(np.bool_(True))
    except QuantumChannelError:
        pass
    else:
        raise AssertionError(
            "A boolean tolerance was accepted."
        )

    # Reject invalid subsystem.
    try:
        apply_local_channel(
            np.eye(4, dtype=np.complex128) / 4.0,
            [np.eye(2, dtype=np.complex128)],
            subsystem="C",  # type: ignore[arg-type]
        )
    except QuantumChannelError:
        pass
    else:
        raise AssertionError(
            "An invalid subsystem was accepted."
        )

    print("quantum_channels.py: all self-tests passed.")


if __name__ == "__main__":
    _run_self_tests()
