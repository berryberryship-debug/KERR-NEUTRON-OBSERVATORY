
"""Bipartite quantum states and entanglement utilities.

Conventions
-----------
- Tensor-product ordering: subsystem A ⊗ subsystem B.
- Density matrices use the basis |a> ⊗ |b>.
- Entropies are expressed in bits (logarithm base 2).
- ``partial_trace(..., subsystem_to_trace="A")`` traces out A.
- ``reduced_density_matrix(..., subsystem="A")`` retains A.

Numerical policy
----------------
The tolerance is used to accept floating-point deviations in Hermiticity,
trace and positivity. It is not used as a spectral cutoff: small positive
eigenvalues and Schmidt coefficients are retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt


Array = npt.NDArray[np.complex128]
Subsystem = Literal["A", "B"]


class QuantumStateError(ValueError):
    """Raised when a quantum state violates the required physical conditions."""


def _as_complex_array(value: npt.ArrayLike, *, name: str) -> Array:
    array = np.asarray(value, dtype=np.complex128)
    if not np.all(np.isfinite(array)):
        raise QuantumStateError(f"{name} contains non-finite values.")
    return np.array(array, dtype=np.complex128, copy=True)


def _validate_tolerance(tolerance: float) -> float:
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
    ):
        raise TypeError("tolerance must be a positive finite real number.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite.")
    return tolerance


@dataclass(frozen=True, slots=True)
class BipartiteDimensions:
    """Hilbert-space dimensions for a bipartite system A ⊗ B."""

    dim_a: int
    dim_b: int

    def __post_init__(self) -> None:
        for name, value in (("dim_a", self.dim_a), ("dim_b", self.dim_b)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be greater than or equal to 1.")

    @property
    def total_dimension(self) -> int:
        return self.dim_a * self.dim_b

    @property
    def shape(self) -> tuple[int, int]:
        return (self.total_dimension, self.total_dimension)


def _coerce_dimensions(
    dimensions: BipartiteDimensions | tuple[int, int],
) -> BipartiteDimensions:
    if isinstance(dimensions, BipartiteDimensions):
        return dimensions
    if (
        isinstance(dimensions, tuple)
        and len(dimensions) == 2
    ):
        return BipartiteDimensions(dimensions[0], dimensions[1])
    raise TypeError(
        "dimensions must be BipartiteDimensions or a (dim_a, dim_b) tuple."
    )


def validate_density_matrix(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int] | None = None,
    tolerance: float = 1e-10,
) -> Array:
    """Validate and return a defensive copy of a density matrix.

    Conditions:
    - square matrix;
    - optional dimension agreement;
    - Hermiticity within tolerance;
    - unit trace within tolerance;
    - positive semidefinite within tolerance.

    Small negative eigenvalues within tolerance are accepted as numerical
    round-off. The returned matrix is symmetrized only after Hermiticity
    has been checked.
    """
    tolerance = _validate_tolerance(tolerance)
    rho = _as_complex_array(density_matrix, name="density_matrix")

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise QuantumStateError("Density matrix must be a square 2D array.")

    if dimensions is not None:
        dims = _coerce_dimensions(dimensions)
        if rho.shape != dims.shape:
            raise QuantumStateError(
                f"Matrix shape {rho.shape} does not match "
                f"bipartite dimensions {dims.shape}."
            )

    hermiticity_error = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    if hermiticity_error > tolerance:
        raise QuantumStateError(
            f"Density matrix is not Hermitian: error={hermiticity_error:.3e}."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)
    if abs(trace.imag) > tolerance or abs(trace.real - 1.0) > tolerance:
        raise QuantumStateError(
            f"Density matrix must have unit trace; found trace={trace}."
        )

    eigenvalues = np.linalg.eigvalsh(rho)
    minimum_eigenvalue = float(eigenvalues.min())
    if minimum_eigenvalue < -tolerance:
        raise QuantumStateError(
            "Density matrix is not positive semidefinite: "
            f"minimum eigenvalue={minimum_eigenvalue:.3e}."
        )

    return np.array(rho, dtype=np.complex128, copy=True)


@dataclass(frozen=True, slots=True, init=False)
class BipartiteState:
    """Validated bipartite density operator.

    The internal matrix is not exposed directly. The ``density_matrix``
    property returns a new copy, preventing callers from mutating the
    validated state through a NumPy array reference.
    """

    dimensions: BipartiteDimensions
    tolerance: float
    _density_matrix: Array

    def __init__(
        self,
        density_matrix: npt.ArrayLike,
        dimensions: BipartiteDimensions | tuple[int, int],
        tolerance: float = 1e-10,
    ) -> None:
        dims = _coerce_dimensions(dimensions)
        tol = _validate_tolerance(tolerance)
        rho = validate_density_matrix(density_matrix, dims, tol)

        # Store a private, read-only copy. The public property returns a
        # defensive copy, so callers never receive this internal array.
        rho.setflags(write=False)

        object.__setattr__(self, "dimensions", dims)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "_density_matrix", rho)

    @property
    def density_matrix(self) -> Array:
        """Return a defensive copy of the density matrix."""
        return np.array(self._density_matrix, copy=True)

    @property
    def dimension(self) -> int:
        return self.dimensions.total_dimension

    @property
    def purity(self) -> float:
        return purity(self._density_matrix)

    @property
    def entropy(self) -> float:
        return von_neumann_entropy(self._density_matrix, self.tolerance)

    def reduced_state(self, subsystem: Subsystem) -> Array:
        """Return the reduced density matrix of subsystem A or B."""
        return reduced_density_matrix(
            self._density_matrix,
            self.dimensions,
            subsystem=subsystem,
        )


def partial_trace(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    subsystem_to_trace: Subsystem,
) -> Array:
    """Trace out subsystem A or B from a bipartite density matrix."""
    dims = _coerce_dimensions(dimensions)
    rho = _as_complex_array(density_matrix, name="density_matrix")

    if rho.shape != dims.shape:
        raise QuantumStateError(
            f"Matrix shape {rho.shape} does not match dimensions {dims.shape}."
        )

    if subsystem_to_trace not in ("A", "B"):
        raise ValueError("subsystem_to_trace must be 'A' or 'B'.")

    tensor = rho.reshape(
        dims.dim_a, dims.dim_b, dims.dim_a, dims.dim_b
    )

    if subsystem_to_trace == "A":
        # rho_B[b, d] = sum_a rho[a, b, a, d]
        reduced = np.einsum("abad->bd", tensor, optimize=True)
    else:
        # rho_A[a, c] = sum_b rho[a, b, c, b]
        reduced = np.einsum("abcb->ac", tensor, optimize=True)

    return np.asarray(reduced, dtype=np.complex128)


def reduced_density_matrix(
    density_matrix: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    subsystem: Subsystem,
) -> Array:
    """Return the reduced density matrix for the retained subsystem."""
    if subsystem not in ("A", "B"):
        raise ValueError("subsystem must be 'A' or 'B'.")

    subsystem_to_trace: Subsystem = "B" if subsystem == "A" else "A"
    return partial_trace(
        density_matrix,
        dimensions,
        subsystem_to_trace=subsystem_to_trace,
    )


def purity(density_matrix: npt.ArrayLike) -> float:
    """Return Tr(rho²), using the Hermitian part to limit round-off noise."""
    rho = _as_complex_array(density_matrix, name="density_matrix")
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise QuantumStateError("Density matrix must be square.")

    hermitian = 0.5 * (rho + rho.conj().T)
    value = np.trace(hermitian @ hermitian)
    return float(np.real_if_close(value).real)


def _validated_spectrum(
    density_matrix: npt.ArrayLike,
    tolerance: float,
) -> npt.NDArray[np.float64]:
    """Return nonnegative eigenvalues after rejecting significant negatives."""
    tolerance = _validate_tolerance(tolerance)
    rho = _as_complex_array(density_matrix, name="density_matrix")

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise QuantumStateError("Density matrix must be square.")

    hermiticity_error = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    if hermiticity_error > tolerance:
        raise QuantumStateError(
            f"Matrix is not Hermitian: error={hermiticity_error:.3e}."
        )

    hermitian = 0.5 * (rho + rho.conj().T)
    eigenvalues = np.linalg.eigvalsh(hermitian)

    if float(eigenvalues.min()) < -tolerance:
        raise QuantumStateError(
            "Matrix has a significantly negative eigenvalue."
        )

    # Clip only negative round-off. Do not discard small positive values.
    return np.maximum(eigenvalues, 0.0)


def von_neumann_entropy(
    density_matrix: npt.ArrayLike,
    tolerance: float = 1e-10,
) -> float:
    """Return S(rho) = -Tr(rho log2 rho), in bits.

    Every positive eigenvalue is included, however small. Zero eigenvalues
    contribute zero by continuity.
    """
    eigenvalues = _validated_spectrum(density_matrix, tolerance)
    total = float(np.sum(eigenvalues))

    if not np.isfinite(total) or total <= 0.0:
        return 0.0

    probabilities = eigenvalues / total
    positive = probabilities[probabilities > 0.0]

    return float(-np.sum(positive * np.log2(positive)))


def _validated_pure_state(
    state_vector: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    tolerance: float,
) -> tuple[npt.NDArray[np.complex128], BipartiteDimensions]:
    dims = _coerce_dimensions(dimensions)
    tolerance = _validate_tolerance(tolerance)
    vector = _as_complex_array(state_vector, name="state_vector")

    if vector.ndim != 1:
        raise QuantumStateError("State vector must be one-dimensional.")

    if vector.size != dims.total_dimension:
        raise QuantumStateError(
            f"State vector has length {vector.size}; expected "
            f"{dims.total_dimension}."
        )

    norm_squared = float(np.vdot(vector, vector).real)
    if abs(norm_squared - 1.0) > tolerance:
        raise QuantumStateError(
            f"State vector must be normalized; norm²={norm_squared:.16g}."
        )

    # Normalize only the residual floating-point deviation accepted above.
    vector = vector / np.sqrt(norm_squared)
    return vector, dims


def schmidt_coefficients(
    state_vector: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    tolerance: float = 1e-10,
) -> npt.NDArray[np.float64]:
    """Return Schmidt coefficients in descending order.

    Singular values are retained without a tolerance-based cutoff. This
    preserves weak but numerically represented entanglement.
    """
    vector, dims = _validated_pure_state(
        state_vector, dimensions, tolerance
    )
    coefficient_matrix = vector.reshape(dims.dim_a, dims.dim_b)
    singular_values = np.linalg.svd(
        coefficient_matrix, compute_uv=False
    )

    # SVD singular values are nonnegative. Normalize residual numerical drift.
    norm = float(np.linalg.norm(singular_values))
    if norm == 0.0:
        raise QuantumStateError("State vector has zero Schmidt norm.")

    coefficients = singular_values / norm
    return np.asarray(coefficients, dtype=np.float64)


def pure_state_entanglement_entropy(
    state_vector: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    tolerance: float = 1e-10,
) -> float:
    """Return the entanglement entropy of a pure bipartite state, in bits."""
    coefficients = schmidt_coefficients(
        state_vector, dimensions, tolerance
    )
    probabilities = coefficients**2
    positive = probabilities[probabilities > 0.0]
    return float(-np.sum(positive * np.log2(positive)))


def product_state_ket(
    state_a: npt.ArrayLike,
    state_b: npt.ArrayLike,
    tolerance: float = 1e-10,
) -> tuple[Array, BipartiteDimensions]:
    """Construct the normalized product ket |a> ⊗ |b>."""
    tolerance = _validate_tolerance(tolerance)
    a = _as_complex_array(state_a, name="state_a")
    b = _as_complex_array(state_b, name="state_b")

    if a.ndim != 1 or b.ndim != 1:
        raise QuantumStateError("Subsystem state vectors must be 1D.")

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))

    if abs(norm_a - 1.0) > tolerance:
        raise QuantumStateError("state_a must be normalized.")
    if abs(norm_b - 1.0) > tolerance:
        raise QuantumStateError("state_b must be normalized.")

    a = a / norm_a
    b = b / norm_b

    ket = np.kron(a, b).astype(np.complex128)
    return ket, BipartiteDimensions(a.size, b.size)


def bell_state_ket(
    label: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus",
) -> tuple[Array, BipartiteDimensions]:
    """Return one of the four normalized two-qubit Bell kets."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    states = {
        "phi_plus": np.array([1, 0, 0, 1], dtype=np.complex128) * inv_sqrt2,
        "phi_minus": np.array([1, 0, 0, -1], dtype=np.complex128) * inv_sqrt2,
        "psi_plus": np.array([0, 1, 1, 0], dtype=np.complex128) * inv_sqrt2,
        "psi_minus": np.array([0, 1, -1, 0], dtype=np.complex128) * inv_sqrt2,
    }

    if label not in states:
        raise ValueError(
            "label must be 'phi_plus', 'phi_minus', 'psi_plus' or 'psi_minus'."
        )

    return states[label], BipartiteDimensions(2, 2)


def density_matrix_from_ket(
    state_vector: npt.ArrayLike,
    dimensions: BipartiteDimensions | tuple[int, int],
    tolerance: float = 1e-10,
) -> BipartiteState:
    """Construct a validated pure-state density operator."""
    vector, dims = _validated_pure_state(
        state_vector, dimensions, tolerance
    )
    rho = np.outer(vector, vector.conj())
    return BipartiteState(rho, dims, tolerance)


def _run_self_tests() -> None:
    """Small deterministic checks; run with ``python entangled_state.py``."""
    dims = BipartiteDimensions(2, 2)

    # Product state |0> ⊗ |1>.
    product_ket, product_dims = product_state_ket(
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    )
    product = density_matrix_from_ket(product_ket, product_dims)

    assert np.isclose(product.purity, 1.0)
    assert np.isclose(product.entropy, 0.0)
    assert np.isclose(
        von_neumann_entropy(product.reduced_state("A")), 0.0
    )
    assert np.allclose(
        schmidt_coefficients(product_ket, product_dims),
        np.array([1.0, 0.0]),
    )

    # Bell state |Phi+>.
    bell_ket, bell_dims = bell_state_ket("phi_plus")
    bell = density_matrix_from_ket(bell_ket, bell_dims)

    assert np.isclose(bell.purity, 1.0)
    assert np.isclose(bell.entropy, 0.0)
    assert np.isclose(
        purity(bell.reduced_state("A")), 0.5
    )
    assert np.isclose(
        von_neumann_entropy(bell.reduced_state("A")), 1.0
    )
    assert np.allclose(
        schmidt_coefficients(bell_ket, bell_dims),
        np.array([1 / np.sqrt(2), 1 / np.sqrt(2)]),
    )
    assert np.isclose(
        pure_state_entanglement_entropy(bell_ket, bell_dims), 1.0
    )

    # Partial traces preserve unit trace.
    rho_a = partial_trace(
        bell.density_matrix, dims, subsystem_to_trace="B"
    )
    rho_b = partial_trace(
        bell.density_matrix, dims, subsystem_to_trace="A"
    )
    assert np.isclose(np.trace(rho_a), 1.0)
    assert np.isclose(np.trace(rho_b), 1.0)

    # Defensive-copy check: modifying the public copy must not alter state.
    exposed = bell.density_matrix
    exposed[0, 0] = 0.0
    assert not np.isclose(bell.density_matrix[0, 0], 0.0)

    # A very small positive Schmidt component must not be truncated.
    epsilon = 1e-8
    weak_ket = np.array(
        [np.sqrt(1.0 - epsilon**2), 0.0, 0.0, epsilon],
        dtype=np.complex128,
    )
    weak_coefficients = schmidt_coefficients(weak_ket, dims)
    assert weak_coefficients[-1] > 0.0
    assert np.isclose(weak_coefficients[-1], epsilon)

    # Reject non-unit trace.
    try:
        BipartiteState(np.eye(4, dtype=np.complex128), dims)
    except QuantumStateError:
        pass
    else:
        raise AssertionError("Non-unit-trace matrix was not rejected.")

    # Reject a matrix with a physically significant negative eigenvalue.
    invalid = np.diag([1.1, -0.1, 0.0, 0.0]).astype(np.complex128)
    try:
        validate_density_matrix(invalid, dims)
    except QuantumStateError:
        pass
    else:
        raise AssertionError("Non-positive matrix was not rejected.")

    print("entangled_state.py: all self-tests passed.")


if __name__ == "__main__":
    _run_self_tests()
