
"""
bell_correlations.py

Bell correlations and CHSH inequality for bipartite quantum states.

The module computes correlation functions for local projective measurements
on two-qubit states and evaluates the CHSH expression.

Conventions
-----------
- Bipartite tensor ordering: A tensor B.
- Measurement outcomes: -1 and +1.
- Measurement directions: unit vectors in R^3.
- Pauli matrices use the standard computational basis.

For measurement directions a and b:

    E(a,b) = Tr[rho (a.sigma tensor b.sigma)]

The CHSH expression is:

    S = E(a,b) + E(a,b') + E(a',b) - E(a',b')

The local-hidden-variable bound is |S| <= 2.
The quantum Tsirelson bound is |S| <= 2 sqrt(2).

Scope
-----
This module evaluates ideal two-qubit measurement correlations.
It does not model detector inefficiency, measurement loopholes,
spacetime-dependent measurement settings, or experimental noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import numpy.typing as npt


ComplexArray = npt.NDArray[np.complex128]
RealArray = npt.NDArray[np.float64]


class BellCorrelationError(ValueError):
    """Raised when a state or measurement configuration is invalid."""


PAULI_X: ComplexArray = np.array(
    [[0.0, 1.0], [1.0, 0.0]],
    dtype=np.complex128,
)

PAULI_Y: ComplexArray = np.array(
    [[0.0, -1.0j], [1.0j, 0.0]],
    dtype=np.complex128,
)

PAULI_Z: ComplexArray = np.array(
    [[1.0, 0.0], [0.0, -1.0]],
    dtype=np.complex128,
)

PAULI_MATRICES: tuple[ComplexArray, ...] = (
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
)


@dataclass(frozen=True, slots=True)
class CHSHResult:
    """Result of evaluating one CHSH measurement configuration."""

    correlations: tuple[float, float, float, float]
    signed_value: float
    absolute_value: float
    local_bound: float
    quantum_bound: float
    tolerance: float = 1e-10

    @property
    def violates_local_bound(self) -> bool:
        """
        Whether the evaluated configuration exceeds the local bound
        by more than the numerical tolerance.
        """
        return self.absolute_value > self.local_bound + self.tolerance


def _validate_tolerance(tolerance: float) -> float:
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance, Real
    ):
        raise BellCorrelationError(
            "Tolerance must be a real number."
        )

    value = float(tolerance)

    if not np.isfinite(value) or value <= 0.0:
        raise BellCorrelationError(
            "Tolerance must be finite and strictly positive."
        )

    return value


def validate_two_qubit_density_matrix(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> ComplexArray:
    """Validate and return a defensive copy of a two-qubit density matrix."""

    tol = _validate_tolerance(tolerance)

    try:
        rho = np.asarray(density_matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BellCorrelationError(
            "Density matrix must be convertible to a complex array."
        ) from exc

    if rho.shape != (4, 4):
        raise BellCorrelationError(
            "A two-qubit density matrix must have shape (4, 4)."
        )

    if not np.all(np.isfinite(rho)):
        raise BellCorrelationError(
            "Density matrix contains non-finite values."
        )

    rho = np.array(rho, dtype=np.complex128, copy=True)

    if not np.allclose(
        rho,
        rho.conj().T,
        atol=tol,
        rtol=0.0,
    ):
        raise BellCorrelationError(
            "Density matrix must be Hermitian."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if abs(trace.imag) > tol or not np.isclose(
        trace.real,
        1.0,
        atol=tol,
        rtol=0.0,
    ):
        raise BellCorrelationError(
            "Density matrix must have unit trace."
        )

    try:
        eigenvalues = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise BellCorrelationError(
            "Density matrix eigendecomposition failed."
        ) from exc

    if float(np.min(eigenvalues)) < -tol:
        raise BellCorrelationError(
            "Density matrix must be positive semidefinite."
        )

    return rho


def _validate_direction(
    direction: npt.ArrayLike,
    *,
    tolerance: float,
    name: str,
) -> RealArray:
    """Validate a real, finite, normalized three-dimensional direction."""

    tol = _validate_tolerance(tolerance)

    try:
        raw = np.asarray(direction)
    except (TypeError, ValueError) as exc:
        raise BellCorrelationError(
            f"{name} must be a real three-dimensional vector."
        ) from exc

    if raw.shape != (3,):
        raise BellCorrelationError(
            f"{name} must have shape (3,)."
        )

    if np.iscomplexobj(raw):
        raise BellCorrelationError(
            f"{name} must contain real values."
        )

    if np.issubdtype(raw.dtype, np.bool_):
        raise BellCorrelationError(
            f"{name} must not contain boolean values."
        )

    try:
        vector = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BellCorrelationError(
            f"{name} must contain real numerical values."
        ) from exc

    if not np.all(np.isfinite(vector)):
        raise BellCorrelationError(
            f"{name} contains non-finite values."
        )

    norm = float(np.linalg.norm(vector))

    if not np.isfinite(norm) or not np.isclose(
        norm,
        1.0,
        atol=tol,
        rtol=0.0,
    ):
        raise BellCorrelationError(
            f"{name} must be a unit vector; received norm {norm}."
        )

    return np.array(vector, dtype=np.float64, copy=True)


def measurement_observable(
    direction: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> ComplexArray:
    """
    Construct the qubit observable n.sigma.

    Its eigenvalues are -1 and +1 for a unit direction n.
    """

    vector = _validate_direction(
        direction,
        tolerance=tolerance,
        name="Measurement direction",
    )

    observable = (
        vector[0] * PAULI_X
        + vector[1] * PAULI_Y
        + vector[2] * PAULI_Z
    )

    return np.asarray(observable, dtype=np.complex128)


def correlation(
    density_matrix: npt.ArrayLike,
    direction_a: npt.ArrayLike,
    direction_b: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> float:
    """
    Compute E(a,b) = Tr[rho (a.sigma tensor b.sigma)].
    """

    tol = _validate_tolerance(tolerance)

    rho = validate_two_qubit_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    observable_a = measurement_observable(
        direction_a,
        tolerance=tol,
    )

    observable_b = measurement_observable(
        direction_b,
        tolerance=tol,
    )

    joint_observable = np.kron(observable_a, observable_b)

    value = np.trace(rho @ joint_observable)

    if abs(value.imag) > 100.0 * tol:
        raise BellCorrelationError(
            "Correlation has a non-negligible imaginary component."
        )

    result = float(value.real)

    if abs(result) > 1.0 + 100.0 * tol:
        raise BellCorrelationError(
            "Correlation lies outside the physical interval [-1, 1]."
        )

    return float(np.clip(result, -1.0, 1.0))


def chsh_value(
    density_matrix: npt.ArrayLike,
    direction_a: npt.ArrayLike,
    direction_a_prime: npt.ArrayLike,
    direction_b: npt.ArrayLike,
    direction_b_prime: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> CHSHResult:
    """
    Evaluate the CHSH expression for four measurement directions.

    S = E(a,b) + E(a,b') + E(a',b) - E(a',b').
    """

    tol = _validate_tolerance(tolerance)

    e_ab = correlation(
        density_matrix,
        direction_a,
        direction_b,
        tolerance=tol,
    )

    e_ab_prime = correlation(
        density_matrix,
        direction_a,
        direction_b_prime,
        tolerance=tol,
    )

    e_a_prime_b = correlation(
        density_matrix,
        direction_a_prime,
        direction_b,
        tolerance=tol,
    )

    e_a_prime_b_prime = correlation(
        density_matrix,
        direction_a_prime,
        direction_b_prime,
        tolerance=tol,
    )

    signed = (
        e_ab
        + e_ab_prime
        + e_a_prime_b
        - e_a_prime_b_prime
    )

    absolute = abs(signed)

    quantum_bound = 2.0 * np.sqrt(2.0)

    if absolute > quantum_bound + 100.0 * tol:
        raise BellCorrelationError(
            "Computed CHSH value exceeds the Tsirelson bound."
        )

    return CHSHResult(
        correlations=(
            e_ab,
            e_ab_prime,
            e_a_prime_b,
            e_a_prime_b_prime,
        ),
        signed_value=float(signed),
        absolute_value=float(absolute),
        local_bound=2.0,
        quantum_bound=float(quantum_bound),
        tolerance=tol,
    )


def correlation_tensor(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> RealArray:
    """
    Return the 3x3 correlation tensor:

        T_ij = Tr[rho (sigma_i tensor sigma_j)].
    """

    tol = _validate_tolerance(tolerance)

    rho = validate_two_qubit_density_matrix(
        density_matrix,
        tolerance=tol,
    )

    tensor = np.empty((3, 3), dtype=np.float64)

    for i, sigma_i in enumerate(PAULI_MATRICES):
        for j, sigma_j in enumerate(PAULI_MATRICES):
            value = np.trace(rho @ np.kron(sigma_i, sigma_j))

            if abs(value.imag) > 100.0 * tol:
                raise BellCorrelationError(
                    "Correlation tensor contains a non-negligible "
                    "imaginary component."
                )

            result = float(value.real)

            if abs(result) > 1.0 + 100.0 * tol:
                raise BellCorrelationError(
                    "Correlation tensor entry lies outside [-1, 1]."
                )

            tensor[i, j] = np.clip(result, -1.0, 1.0)

    return tensor


def maximal_chsh_value(
    density_matrix: npt.ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> float:
    """
    Compute the maximal absolute CHSH value over projective qubit
    measurements.

    Horodecki criterion:

        S_max = 2 sqrt(u_1 + u_2),

    where u_1 and u_2 are the two largest eigenvalues of T^T T.
    """

    tol = _validate_tolerance(tolerance)

    tensor = correlation_tensor(
        density_matrix,
        tolerance=tol,
    )

    matrix = tensor.T @ tensor
    matrix = 0.5 * (matrix + matrix.T)

    try:
        eigenvalues = np.linalg.eigvalsh(matrix)
    except np.linalg.LinAlgError as exc:
        raise BellCorrelationError(
            "Correlation tensor eigendecomposition failed."
        ) from exc

    scale = max(
        1.0,
        float(np.linalg.norm(matrix, ord="fro")),
    )

    if float(np.min(eigenvalues)) < -100.0 * tol * scale:
        raise BellCorrelationError(
            "T^T T has a significant negative eigenvalue."
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)
    largest = np.sort(eigenvalues)[-2:]

    result = 2.0 * np.sqrt(float(np.sum(largest)))

    quantum_bound = 2.0 * np.sqrt(2.0)

    if result > quantum_bound + 100.0 * tol:
        raise BellCorrelationError(
            "Computed maximal CHSH value exceeds the Tsirelson bound."
        )

    return float(min(result, quantum_bound))


def _run_self_tests() -> None:
    """Run analytical consistency tests."""

    zero = np.array([1.0, 0.0], dtype=np.complex128)
    one = np.array([0.0, 1.0], dtype=np.complex128)

    bell = (np.kron(zero, zero) + np.kron(one, one)) / np.sqrt(2.0)
    rho_bell = np.outer(bell, bell.conj())

    # Bell state correlations along identical axes are +1.
    z = np.array([0.0, 0.0, 1.0])
    x = np.array([1.0, 0.0, 0.0])

    assert np.isclose(
        correlation(rho_bell, z, z),
        1.0,
        atol=1e-10,
    )

    assert np.isclose(
        correlation(rho_bell, x, x),
        1.0,
        atol=1e-10,
    )

    # Standard CHSH-optimal directions for |Phi+>.
    a = np.array([0.0, 0.0, 1.0])
    a_prime = np.array([1.0, 0.0, 0.0])

    b = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    b_prime = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)

    result = chsh_value(
        rho_bell,
        a,
        a_prime,
        b,
        b_prime,
    )

    assert np.isclose(
        result.absolute_value,
        2.0 * np.sqrt(2.0),
        atol=1e-10,
    )

    assert result.violates_local_bound

    assert np.isclose(
        maximal_chsh_value(rho_bell),
        2.0 * np.sqrt(2.0),
        atol=1e-10,
    )

    # Product state |00>: maximal CHSH value is 2.
    product = np.kron(zero, zero)
    rho_product = np.outer(product, product.conj())

    assert np.isclose(
        maximal_chsh_value(rho_product),
        2.0,
        atol=1e-10,
    )

    # Maximally mixed state has a zero correlation tensor.
    rho_mixed = np.eye(4, dtype=np.complex128) / 4.0

    assert np.allclose(
        correlation_tensor(rho_mixed),
        np.zeros((3, 3)),
        atol=1e-10,
    )

    assert np.isclose(
        maximal_chsh_value(rho_mixed),
        0.0,
        atol=1e-10,
    )

    # Non-unit measurement directions must be rejected.
    try:
        correlation(rho_bell, [0.0, 0.0, 2.0], z)
    except BellCorrelationError:
        pass
    else:
        raise AssertionError(
            "Non-unit measurement direction was accepted."
        )

    # Complex measurement directions must be rejected.
    try:
        correlation(rho_bell, [1.0j, 0.0, 0.0], z)
    except BellCorrelationError:
        pass
    else:
        raise AssertionError(
            "Complex measurement direction was accepted."
        )

    # Invalid density matrix must be rejected.
    invalid = np.eye(4, dtype=np.complex128) / 3.0

    try:
        correlation(invalid, z, z)
    except BellCorrelationError:
        pass
    else:
        raise AssertionError(
            "Invalid density matrix was accepted."
        )

    # Boolean tolerance must be rejected.
    try:
        _validate_tolerance(True)
    except BellCorrelationError:
        pass
    else:
        raise AssertionError(
            "Boolean tolerance was accepted."
        )


if __name__ == "__main__":
    _run_self_tests()
    print("bell_correlations.py: self-tests passed.")
