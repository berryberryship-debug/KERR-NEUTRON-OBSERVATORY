"""
Quantum channels for bipartite photon states.

This module provides idealized quantum-channel operations on density
matrices. It separates the mathematical action of a channel from any
specific physical implementation.

Scope
-----
Implemented:
- validation of quantum channels through Kraus operators;
- trace-preserving checks;
- application of Kraus channels;
- unitary channels;
- depolarizing channels;
- dephasing channels;
- amplitude-damping channels;
- partial-channel application to one subsystem of A ⊗ B.

Not implemented:
- gravitationally induced decoherence;
- propagation through a curved spacetime;
- detector noise;
- experimental calibration;
- communication-capacity optimization.

Conventions
-----------
- Density matrices use the computational basis.
- Bipartite ordering is A ⊗ B.
- Channels act as

      E(rho) = sum_k K_k rho K_k†

  with the trace-preserving condition

      sum_k K_k† K_k = I.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.complex128]
Subsystem = Literal["A", "B"]


class QuantumChannelError(ValueError):
    """Raised when a quantum channel is mathematically invalid."""


def _as_complex_matrix(
    value: npt.ArrayLike,
    *,
    name: str,
) -> Array:
    """Return a finite complex matrix copy."""
    matrix = np.asarray(value, dtype=np.complex128)

    if matrix.ndim != 2:
        raise QuantumChannelError(f"{name} must be a two-dimensional matrix.")

    if not np.all(np.isfinite(matrix)):
        raise QuantumChannelError(f"{name} contains non-finite values.")

    return np.array(matrix, dtype=np.complex128, copy=True)


def _validate_tolerance(tolerance: float) -> float:
    """Validate a positive finite numerical tolerance."""
    if isinstance(tolerance, bool) or not np.isscalar(tolerance):
        raise TypeError("tolerance must be a positive finite real number.")

    tolerance = float(tolerance)

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite.")

    return tolerance


def _validate_density_matrix(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float,
) -> Array:
    """Validate Hermiticity, trace and positivity of a density matrix."""
    tolerance = _validate_tolerance(tolerance)

    rho = _as_complex_matrix(
        density_matrix,
        name="density_matrix",
    )

    if rho.shape[0] != rho.shape[1]:
        raise QuantumChannelError("Density matrix must be square.")

    hermiticity_error = float(
        np.linalg.norm(rho - rho.conj().T, ord="fro")
    )

    if hermiticity_error > tolerance:
        raise QuantumChannelError(
            "Density matrix is not Hermitian: "
            f"error={hermiticity_error:.3e}."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if (
        abs(trace.imag) > tolerance
        or abs(trace.real - 1.0) > tolerance
    ):
        raise QuantumChannelError(
            f"Density matrix must have unit trace; found {trace}."
        )

    eigenvalues = np.linalg.eigvalsh(rho)

    if float(eigenvalues.min()) < -tolerance:
        raise QuantumChannelError(
            "Density matrix is not positive semidefinite: "
            f"minimum eigenvalue={eigenvalues.min():.3e}."
        )

    return np.array(rho, dtype=np.complex128, copy=True)


def _validate_kraus_operators(
    kraus_operators: Sequence[npt.ArrayLike],
    *,
    tolerance: float,
) -> tuple[Array, ...]:
    """Validate dimensions and trace preservation of Kraus operators."""
    tolerance = _validate_tolerance(tolerance)

    if len(kraus_operators) == 0:
        raise QuantumChannelError(
            "At least one Kraus operator is required."
        )

    operators = tuple(
        _as_complex_matrix(operator, name=f"Kraus operator {index}")
        for index, operator in enumerate(kraus_operators)
    )

    dimension = operators[0].shape[0]

    if operators[0].shape[1] != dimension:
        raise QuantumChannelError(
            "Kraus operators must be square for this channel representation."
        )

    for index, operator in enumerate(operators):
        if operator.shape != (dimension, dimension):
            raise QuantumChannelError(
                f"Kraus operator {index} has shape {operator.shape}; "
                f"expected {(dimension, dimension)}."
            )

    completeness = sum(
        operator.conj().T @ operator
        for operator in operators
    )

    identity = np.eye(dimension, dtype=np.complex128)

    completeness_error = float(
        np.linalg.norm(completeness - identity, ord="fro")
    )

    if completeness_error > tolerance:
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
    identity = np.eye(matrix.shape[0], dtype=np.complex128)

    error = np.linalg.norm(
        matrix.conj().T @ matrix - identity,
        ord="fro",
   
