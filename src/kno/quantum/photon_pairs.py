"""
Photon-pair states and basic observables.

This module provides deterministic constructors and basic validation for
two-photon states. It does not model propagation, decoherence, detector
response, gravitational interaction, or communication through an entangled
state.

Conventions
-----------
- Hilbert-space ordering: photon A ⊗ photon B.
- Computational polarization basis:
      |0> = horizontal polarization
      |1> = vertical polarization
- All state vectors are normalized.
- Density matrices are constructed as |psi><psi| for pure states.

Physical scope
--------------
The module represents idealized two-photon quantum states. It does not
claim that a generated state corresponds to a particular laboratory source.
Experimental source physics belongs in a separate model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.complex128]
BellLabel = Literal[
    "phi_plus",
    "phi_minus",
    "psi_plus",
    "psi_minus",
]


class PhotonPairError(ValueError):
    """Raised when a photon-pair state violates its physical constraints."""


def _as_complex_vector(
    state: npt.ArrayLike,
    *,
    name: str,
) -> Array:
    """Return a finite complex copy of a one-dimensional state vector."""
    vector = np.asarray(state, dtype=np.complex128)

    if vector.ndim != 1:
        raise PhotonPairError(f"{name} must be a one-dimensional vector.")

    if not np.all(np.isfinite(vector)):
        raise PhotonPairError(f"{name} contains non-finite values.")

    return np.array(vector, dtype=np.complex128, copy=True)


def _validate_tolerance(tolerance: float) -> float:
    """Validate a numerical tolerance."""
    if isinstance(tolerance, bool) or not np.isscalar(tolerance):
        raise TypeError("tolerance must be a positive finite real number.")

    tolerance = float(tolerance)

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite.")

    return tolerance


def _normalize(
    state: npt.ArrayLike,
    *,
    tolerance: float,
    name: str,
) -> Array:
    """Validate and normalize a nonzero state vector."""
    tolerance = _validate_tolerance(tolerance)
    vector = _as_complex_vector(state, name=name)

    norm = float(np.linalg.norm(vector))

    if norm <= tolerance:
        raise PhotonPairError(f"{name} has zero or numerically negligible norm.")

    return vector / norm


@dataclass(frozen=True, slots=True)
class PhotonPairDimensions:
    """Dimensions of a two-photon polarization Hilbert space."""

    photon_a: int = 2
    photon_b: int = 2

    def __post_init__(self) -> None:
        if self.photon_a != 2 or self.photon_b != 2:
            raise PhotonPairError(
                "This module currently models two-level polarization states."
            )

    @property
    def total_dimension(self) -> int:
        """Dimension of the joint Hilbert space."""
        return self.photon_a * self.photon_b


@dataclass(frozen=True, slots=True)
class PhotonPairState:
    """Validated pure state of two polarization qubits.

    The internal state vector is stored as a read-only NumPy array.
    The public property returns a defensive copy.
    """

    dimensions: PhotonPairDimensions
    _state_vector: Array

    def __init__(
        self,
        state_vector: npt.ArrayLike,
        dimensions: PhotonPairDimensions | None = None,
        tolerance: float = 1e-10,
    ) -> None:
        tolerance = _validate_tolerance(tolerance)

        dims = (
            PhotonPairDimensions()
            if dimensions is None
            else dimensions
        )

        vector = _normalize(
            state_vector,
            tolerance=tolerance,
            name="state_vector",
        )

        if vector.size != dims.total_dimension:
            raise PhotonPairError(
                f"State vector has length {vector.size}; "
                f"expected {dims.total_dimension}."
            )

        vector.setflags(write=False)

        object.__setattr__(self, "dimensions", dims)
        object.__setattr__(self, "_state_vector", vector)

    @property
    def state_vector(self) -> Array:
        """Return a defensive copy of the normalized state vector."""
        return np.array(self._state_vector, copy=True)

    @property
    def density_matrix(self) -> Array:
        """Return the pure-state density matrix |psi><psi|."""
        return np.outer(
            self._state_vector,
            self._state_vector.conj(),
        )

    @property
    def norm(self) -> float:
        """Return the state-vector norm."""
        return float(np.linalg.norm(self._state_vector))

    @property
    def purity(self) -> float:
        """Return the purity Tr(rho²) of the pair state."""
        rho = self.density_matrix
        return float(np.real(np.trace(rho @ rho)))

    def probability(
        self,
        basis_index: int,
    ) -> float:
        """Return the computational-basis probability for one basis state."""
        if (
            isinstance(basis_index, bool)
            or not isinstance(basis_index, (int, np.integer))
        ):
            raise TypeError("basis_index must be an integer.")

        if not 0 <= basis_index < self.dimensions.total_dimension:
            raise IndexError(
                f"basis_index must be in [0, {self.dimensions.total_dimension - 1}]."
            )

        return float(abs(self._state_vector[basis_index]) ** 2)

    def probabilities(self) -> npt.NDArray[np.float64]:
        """Return probabilities in the computational polarization basis."""
        return np.asarray(
            np.abs(self._state_vector) ** 2,
            dtype=np.float64,
        )


def computational_basis_state(
    photon_a: Literal[0, 1],
    photon_b: Literal[0, 1],
) -> PhotonPairState:
    """Construct |photon_a photon_b>."""
    if photon_a not in (0, 1) or photon_b not in (0, 1):
        raise ValueError("Each photon basis index must be 0 or 1.")

    index = 2 * photon_a + photon_b

    state = np.zeros(4, dtype=np.complex128)
    state[index] = 1.0

    return PhotonPairState(state)


def bell_state(
    label: BellLabel = "phi_plus",
) -> PhotonPairState:
    """Construct one of the four standard Bell states."""
    inverse_sqrt_two = 1.0 / np.sqrt(2.0)

    states: dict[str, Array] = {
        "phi_plus": np.array(
            [1.0, 0.0, 0.0, 1.0],
            dtype=np.complex128,
        ) * inverse_sqrt_two,

        "phi_minus": np.array(
            [1.0, 0.0, 0.0, -1.0],
            dtype=np.complex128,
        ) * inverse_sqrt_two,

        "psi_plus": np.array(
            [0.0, 1.0, 1.0, 0.0],
            dtype=np.complex128,
        ) * inverse_sqrt_two,

        "psi_minus": np.array(
            [0.0, 1.0, -1.0, 0.0],
            dtype=np.complex128,
        ) * inverse_sqrt_two,
    }

    if label not in states:
        raise ValueError(
            "label must be one of: "
            "'phi_plus', 'phi_minus', 'psi_plus', 'psi_minus'."
        )

    return PhotonPairState(states[label])


def product_state(
    photon_a: npt.ArrayLike,
    photon_b: npt.ArrayLike,
    tolerance: float = 1e-10,
) -> PhotonPairState:
    """Construct the product state |photon_a> ⊗ |photon_b>."""
    a = _normalize(
        photon_a,
        tolerance=tolerance,
        name="photon_a",
    )
    b = _normalize(
        photon_b,
        tolerance=tolerance,
        name="photon_b",
    )

    return PhotonPairState(np.kron(a, b), tolerance=tolerance)


def product_basis_state(
    photon_a: Literal[0, 1],
    photon_b: Literal[0, 1],
) -> PhotonPairState:
    """Construct a computational-basis product state."""
    return computational_basis_state(photon_a, photon_b)


def reduced_density_matrix(
    state: PhotonPairState,
    subsystem: Literal["A", "B"],
) -> Array:
    """Return the reduced density matrix of photon A or B."""
    rho = state.density_matrix.reshape(2, 2, 2, 2)

    if subsystem == "A":
        # rho_A[a,c] = sum_b rho[a,b,c,b]
        reduced = np.einsum("abcb->ac", rho, optimize=True)
    elif subsystem == "B":
        # rho_B[b,d] = sum_a rho[a,b,a,d]
        reduced = np.einsum("abad->bd", rho, optimize=True)
    else:
        raise ValueError("subsystem must be 'A' or 'B'.")

    return np.asarray(reduced, dtype=np.complex128)


def concurrence_pure_state(
    state: PhotonPairState,
) -> float:
    """Return Wootters concurrence for a pure two-qubit state.

    For a pure state represented in the computational basis,

        C = 2 |a00 a11 - a01 a10|.

    The result is clipped only against tiny numerical excursions outside
    [0, 1].
    """
    amplitudes = state.state_vector

    determinant = (
        amplitudes[0] * amplitudes[3]
        - amplitudes[1] * amplitudes[2]
    )

    concurrence = 2.0 * abs(determinant)

    if concurrence < 0.0 and concurrence > -1e-12:
        concurrence = 0.0

    if concurrence > 1.0 and concurrence < 1.0 + 1e-12:
        concurrence = 1.0

    if not 0.0 <= concurrence <= 1.0:
        raise PhotonPairError(
            f"Computed concurrence outside physical range: {concurrence}."
        )

    return float(concurrence)


def correlation_z(
    state: PhotonPairState,
) -> float:
    """Return <sigma_z ⊗ sigma_z> for the computational basis."""
    sigma_z = np.array(
        [[1.0, 0.0], [0.0, -1.0]],
        dtype=np.complex128,
    )

    operator = np.kron(sigma_z, sigma_z)
    psi = state.state_vector

    value = np.vdot(psi, operator @ psi)

    return float(np.real_if_close(value).real)


def correlation_x(
    state: PhotonPairState,
) -> float:
    """Return <sigma_x ⊗ sigma_x>."""
    sigma_x = np.array(
        [[0.0, 1.0], [1.0, 0.0]],
        dtype=np.complex128,
    )

    operator = np.kron(sigma_x, sigma_x)
    psi = state.state_vector

    value = np.vdot(psi, operator @ psi)

    return float(np.real_if_close(value).real)


def correlation_y(
    state: PhotonPairState,
) -> float:
    """Return <sigma_y ⊗ sigma_y>."""
    sigma_y = np.array(
        [[0.0, -1.0j], [1.0j, 0.0]],
        dtype=np.complex128,
    )

    operator = np.kron(sigma_y, sigma_y)
    psi = state.state_vector

    value = np.vdot(psi, operator @ psi)

    return float(np.real_if_close(value).real)


def _run_self_tests() -> None:
    """Run deterministic internal validation tests."""

    # Computational basis state |00>.
    state_00 = computational_basis_state(0, 0)

    assert np.isclose(state_00.norm, 1.0)
    assert np.isclose(state_00.purity, 1.0)
    assert np.allclose(
        state_00.probabilities(),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )

    # Product state |0> ⊗ |1> = |01>.
    product = product_basis_state(0, 1)

    assert np.allclose(
        product.state_vector,
        np.array([0.0, 1.0, 0.0, 0.0]),
    )
    assert np.isclose(concurrence_pure_state(product), 0.0)

    # Bell state |Phi+>.
    phi_plus = bell_state("phi_plus")

    assert np.isclose(phi_plus.norm, 1.0)
    assert np.isclose(phi_plus.purity, 1.0)
    assert np.allclose(
        phi_plus.probabilities(),
        np.array([0.5, 0.0, 0.0, 0.5]),
    )

    assert np.isclose(concurrence_pure_state(phi_plus), 1.0)

    rho_a = reduced_density_matrix(phi_plus, "A")
    rho_b = reduced_density_matrix(phi_plus, "B")

    expected_reduced = 0.5 * np.eye(2, dtype=np.complex128)

    assert np.allclose(rho_a, expected_reduced)
    assert np.allclose(rho_b, expected_reduced)

    # Bell correlations.
    assert np.isclose(correlation_x(phi_plus), 1.0)
    assert np.isclose(correlation_y(phi_plus), -1.0)
    assert np.isclose(correlation_z(phi_plus), 1.0)

    # |Psi-> has the expected singlet correlations.
    psi_minus = bell_state("psi_minus")

    assert np.isclose(concurrence_pure_state(psi_minus), 1.0)
    assert np.isclose(correlation_x(psi_minus), -1.0)
    assert np.isclose(correlation_y(psi_minus), -1.0)
    assert np.isclose(correlation_z(psi_minus), -1.0)

    # Defensive-copy check.
    exposed = phi_plus.state_vector
    exposed[0] = 0.0

    assert np.isclose(phi_plus.probability(0), 0.5)

    # Invalid zero state must be rejected.
    try:
        PhotonPairState(np.zeros(4, dtype=np.complex128))
    except PhotonPairError:
        pass
    else:
        raise AssertionError("Zero state was not rejected.")

    # Invalid dimension must be rejected.
    try:
        PhotonPairState(np.ones(3, dtype=np.complex128))
    except PhotonPairError:
        pass
    else:
        raise AssertionError("Invalid state dimension was not rejected.")

    print("photon_pairs.py: all self-tests passed.")


if __name__ == "__main__":
    _run_self_tests()
