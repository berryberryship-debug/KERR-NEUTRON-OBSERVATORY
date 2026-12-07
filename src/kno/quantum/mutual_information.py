
"""
Quantum mutual information for finite-dimensional bipartite systems.

The module computes the quantum mutual information

    I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB)

where S is the von Neumann entropy.

Conventions
-----------
- Bipartite tensor ordering: A tensor B.
- Density matrices use the computational basis.
- Entropies are expressed in bits by default.
- No assumption is made about physical channel implementation.

Scope
-----
This module provides mathematical state analysis only. It does not model
gravitational interactions, curved-spacetime propagation, measurement
back-action, or communication capacity.

The validation and partial-trace routines are deliberately self-contained.
Their eventual consolidation with other quantum modules belongs to the
integration audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
import numpy.typing as npt


ComplexArray = npt.NDArray[np.complex128]
Subsystem = Literal["A", "B"]


class MutualInformationError(ValueError):
    """Raised when a quantum state or subsystem specification is invalid."""


@dataclass(frozen=True, slots=True)
class BipartiteDimensions:
    """Dimensions of the two subsystems."""

    d_a: int
    d_b: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.d_a, (bool, np.bool_))
            or isinstance(self.d_b, (bool, np.bool_))
            or not isinstance(self.d_a, (int, np.integer))
            or not isinstance(self.d_b, (int, np.integer))
            or self.d_a < 1
            or self.d_b < 1
        ):
            raise MutualInformationError(
                "Subsystem dimensions must be positive integers."
            )

    @property
    def total(self) -> int:
        return int(self.d_a * self.d_b)


def _validate_tolerance(tolerance: float) -> float:
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance, Real
    ):
        raise MutualInformationError(
            "Tolerance must be a real scalar."
        )

    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MutualInformationError(
            "Tolerance must be a finite real scalar."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise MutualInformationError(
            "Tolerance must be finite and strictly positive."
        )

    return value


def _validate_log_base(base: float) -> tuple[float, float]:
    """Return a validated logarithm base and its natural logarithm."""

    if isinstance(base, (bool, np.bool_)) or not isinstance(base, Real):
        raise MutualInformationError(
            "Logarithm base must be a real scalar."
        )

    try:
        value = float(base)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MutualInformationError(
            "Logarithm base must be finite, positive, and different from 1."
        ) from exc

    if not np.isfinite(value) or value <= 0.0 or value == 1.0:
        raise MutualInformationError(
            "Logarithm base must be finite, positive, and different from 1."
        )

    # log1p improves accuracy when the base is close to 1.
    if abs(value - 1.0) < 0.5:
        log_base = float(np.log1p(value - 1.0))
    else:
        log_base = float(np.log(value))

    if not np.isfinite(log_base) or log_base == 0.0:
        raise MutualInformationError(
            "Logarithm base cannot be represented reliably."
        )

    return value, log_base


def _as_complex_matrix(
    matrix: npt.ArrayLike,
    *,
    name: str,
) -> ComplexArray:
    try:
        result = np.asarray(matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MutualInformationError(
            f"{name} must be convertible to a complex matrix."
        ) from exc

    if result.ndim != 2 or result.shape[0] != result.shape[1]:
        raise MutualInformationError(
            f"{name} must be a square two-dimensional matrix."
        )

    if result.shape[0] == 0:
        raise MutualInformationError(
            f"{name} must not be empty."
        )

    if not np.all(np.isfinite(result)):
        raise MutualInformationError(
            f"{name} contains non-finite values."
        )

    return np.array(result, dtype=np.complex128, copy=True)


def validate_density_matrix(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> ComplexArray:
    """
    Validate and return a defensive copy of a density matrix.

    The matrix must be Hermitian, positive semidefinite within tolerance,
    and have unit trace.
    """

    tol = _validate_tolerance(tolerance)

    rho = _as_complex_matrix(
        density_matrix,
        name="Density matrix",
    )

    if not np.allclose(
        rho,
        rho.conj().T,
        atol=tol,
        rtol=0.0,
    ):
        raise MutualInformationError(
            "Density matrix must be Hermitian."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if abs(float(trace.imag)) > tol or not np.isclose(
        float(trace.real),
        1.0,
        atol=tol,
        rtol=0.0,
    ):
        raise MutualInformationError(
            "Density matrix must have unit trace."
        )

    eigenvalues = np.linalg.eigvalsh(rho)

    if float(np.min(eigenvalues)) < -tol:
        raise MutualInformationError(
            "Density matrix must be positive semidefinite."
        )

    return rho


def _validate_bipartite_state(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions,
    *,
    tolerance: float,
) -> ComplexArray:
    if not isinstance(dimensions, BipartiteDimensions):
        raise MutualInformationError(
            "Dimensions must be a BipartiteDimensions instance."
        )

    rho = validate_density_matrix(
        density_matrix,
        tolerance=tolerance,
    )

    if rho.shape != (dimensions.total, dimensions.total):
        raise MutualInformationError(
            "Density matrix shape is incompatible with subsystem dimensions: "
            f"expected {(dimensions.total, dimensions.total)}, "
            f"received {rho.shape}."
        )

    return rho


def partial_trace(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions,
    *,
    subsystem: Subsystem,
    tolerance: float = 1e-10,
) -> ComplexArray:
    """
    Trace out one subsystem and return the reduced density matrix.

    subsystem="A" traces out A and returns rho_B.
    subsystem="B" traces out B and returns rho_A.
    """

    if subsystem not in ("A", "B"):
        raise MutualInformationError(
            "Subsystem must be 'A' or 'B'."
        )

    tol = _validate_tolerance(tolerance)

    rho = _validate_bipartite_state(
        density_matrix,
        dimensions,
        tolerance=tol,
    )

    d_a = int(dimensions.d_a)
    d_b = int(dimensions.d_b)

    tensor = rho.reshape(d_a, d_b, d_a, d_b)

    if subsystem == "A":
        reduced = np.trace(tensor, axis1=0, axis2=2)
    else:
        reduced = np.trace(tensor, axis1=1, axis2=3)

    reduced = 0.5 * (reduced + reduced.conj().T)

    return np.asarray(reduced, dtype=np.complex128)


def von_neumann_entropy(
    density_matrix: npt.ArrayLike,
    *,
    base: float = 2.0,
    tolerance: float = 1e-10,
) -> float:
    """
    Compute the von Neumann entropy S(rho) = -Tr(rho log_base(rho)).

    Eigenvalues that are slightly negative within numerical tolerance are
    clipped to zero. All strictly positive eigenvalues are retained.
    """

    tol = _validate_tolerance(tolerance)
    _, log_base = _validate_log_base(base)

    rho = validate_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    positive = eigenvalues[eigenvalues > 0.0]

    if positive.size == 0:
        raise MutualInformationError(
            "Density matrix has no positive eigenvalues."
        )

    entropy = -np.sum(
        positive * np.log(positive) / log_base
    )

    result = float(entropy)

    if not np.isfinite(result):
        raise MutualInformationError(
            "Von Neumann entropy is not finite."
        )

    return result


def quantum_mutual_information(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions,
    *,
    base: float = 2.0,
    tolerance: float = 1e-10,
) -> float:
    """
    Compute the quantum mutual information I(A:B).

    I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB)

    The result quantifies total correlations, including quantum and
    classical correlations. It is not, by itself, a measure of
    entanglement.
    """

    tol = _validate_tolerance(tolerance)
    _validate_log_base(base)

    rho_ab = _validate_bipartite_state(
        density_matrix,
        dimensions,
        tolerance=tol,
    )

    rho_a = partial_trace(
        rho_ab,
        dimensions,
        subsystem="B",
        tolerance=tol,
    )

    rho_b = partial_trace(
        rho_ab,
        dimensions,
        subsystem="A",
        tolerance=tol,
    )

    entropy_a = von_neumann_entropy(
        rho_a,
        base=base,
        tolerance=tol,
    )

    entropy_b = von_neumann_entropy(
        rho_b,
        base=base,
        tolerance=tol,
    )

    entropy_ab = von_neumann_entropy(
        rho_ab,
        base=base,
        tolerance=tol,
    )

    result = entropy_a + entropy_b - entropy_ab

    # The mutual information of a valid bipartite state is non-negative.
    # Only a small scale-aware round-off residual is clipped.
    numerical_scale = max(
        1.0,
        abs(entropy_a),
        abs(entropy_b),
        abs(entropy_ab),
    )
    roundoff_limit = (
        100.0 * np.finfo(np.float64).eps * numerical_scale
    )

    if result < 0.0 and abs(result) <= roundoff_limit:
        result = 0.0

    if not np.isfinite(result):
        raise MutualInformationError(
            "Computed mutual information is not finite."
        )

    if result < 0.0:
        raise MutualInformationError(
            "Computed mutual information is negative beyond expected "
            "floating-point round-off. Check the state and numerical "
            "precision."
        )

    return float(result)


def _run_self_tests() -> None:
    """Run basic analytical consistency tests."""

    dims = BipartiteDimensions(2, 2)

    zero = np.array([1.0, 0.0], dtype=np.complex128)
    one = np.array([0.0, 1.0], dtype=np.complex128)

    # Product pure state: I(A:B) = 0.
    product = np.kron(zero, one)
    rho_product = np.outer(product, product.conj())

    assert np.isclose(
        quantum_mutual_information(rho_product, dims),
        0.0,
        atol=1e-10,
    )

    # Bell state: I(A:B) = 2 bits.
    bell = (np.kron(zero, zero) + np.kron(one, one)) / np.sqrt(2.0)
    rho_bell = np.outer(bell, bell.conj())

    assert np.isclose(
        quantum_mutual_information(rho_bell, dims),
        2.0,
        atol=1e-10,
    )

    # Maximally mixed product state: I(A:B) = 0.
    maximally_mixed = np.eye(4, dtype=np.complex128) / 4.0

    assert np.isclose(
        quantum_mutual_information(maximally_mixed, dims),
        0.0,
        atol=1e-10,
    )

    # Classical correlation: I(A:B) = 1 bit.
    rho_classical = np.zeros((4, 4), dtype=np.complex128)
    rho_classical[0, 0] = 0.5
    rho_classical[3, 3] = 0.5

    assert np.isclose(
        quantum_mutual_information(rho_classical, dims),
        1.0,
        atol=1e-10,
    )

    # Partial trace of the Bell state gives I/2 for either subsystem.
    expected_reduced = np.eye(2, dtype=np.complex128) / 2.0

    rho_a = partial_trace(
        rho_bell,
        dims,
        subsystem="B",
    )

    rho_b = partial_trace(
        rho_bell,
        dims,
        subsystem="A",
    )

    assert np.allclose(rho_a, expected_reduced, atol=1e-10)
    assert np.allclose(rho_b, expected_reduced, atol=1e-10)

    # A local unitary must preserve total mutual information.
    hadamard = np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    local_unitary = np.kron(hadamard, np.eye(2))
    rho_transformed = (
        local_unitary @ rho_bell @ local_unitary.conj().T
    )

    assert np.isclose(
        quantum_mutual_information(rho_transformed, dims),
        2.0,
        atol=1e-10,
    )

    # Invalid subsystem must be rejected.
    try:
        partial_trace(
            rho_bell,
            dims,
            subsystem="C",  # type: ignore[arg-type]
        )
    except MutualInformationError:
        pass
    else:
        raise AssertionError("Invalid subsystem was not rejected.")

    # Incompatible dimensions must be rejected.
    try:
        quantum_mutual_information(
            rho_bell,
            BipartiteDimensions(2, 3),
        )
    except MutualInformationError:
        pass
    else:
        raise AssertionError("Incompatible dimensions were not rejected.")


if __name__ == "__main__":
    _run_self_tests()
    print("mutual_information.py: self-tests passed.")
