
"""
photon_pairs.py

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
from numbers import Real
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
    try:
        vector = np.asarray(
            state,
            dtype=np.complex128,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhotonPairError(
            f"{name} must contain convertible numerical values."
        ) from exc

    if vector.ndim != 1:
        raise PhotonPairError(
            f"{name} must be a one-dimensional vector."
        )

    if vector.size == 0:
        raise PhotonPairError(
            f"{name} must not be empty."
        )

    if not np.all(np.isfinite(vector)):
        raise PhotonPairError(
            f"{name} contains non-finite values."
        )

    return np.array(
        vector,
        dtype=np.complex128,
        copy=True,
    )


def _validate_tolerance(tolerance: float) -> float:
    """Validate a strictly positive finite real tolerance."""
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance,
        Real,
    ):
        raise PhotonPairError(
            "tolerance must be a positive finite real number."
        )

    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhotonPairError(
            "tolerance must be convertible to a finite real number."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise PhotonPairError(
            "tolerance must be positive and finite."
        )

    return value


def _stable_normalize(
    vector: Array,
    *,
    name: str,
) -> Array:
    """
    Normalize a nonzero complex vector without forming its raw norm.

    Scaling by the largest component avoids unnecessary overflow and
    underflow when the input amplitudes have very different magnitudes.
    """
    scale = float(np.max(np.abs(vector)))

    if not np.isfinite(scale) or scale == 0.0:
        raise PhotonPairError(
            f"{name} must be a nonzero finite vector."
        )

    scaled = vector / scale
    scaled_norm = float(np.linalg.norm(scaled))

    if not np.isfinite(scaled_norm) or scaled_norm == 0.0:
        raise PhotonPairError(
            f"{name} could not be normalized numerically."
        )

    normalized = scaled / scaled_norm

    if not np.all(np.isfinite(normalized)):
        raise PhotonPairError(
            f"{name} normalization produced non-finite values."
        )

    return np.asarray(
        normalized,
        dtype=np.complex128,
    )


def _normalize(
    state: npt.ArrayLike,
    *,
    tolerance: float,
    name: str,
) -> Array:
    """
    Validate and normalize a nonzero state vector.

    The tolerance is validated for API consistency. It is not used as
    a lower bound on the vector norm: any representable nonzero finite
    vector can be normalized.
    """
    _validate_tolerance(tolerance)

    vector = _as_complex_vector(
        state,
        name=name,
    )

    return _stable_normalize(
        vector,
        name=name,
    )


def _validate_basis_index(
    value: int,
    *,
    name: str,
) -> int:
    """Validate a computational-basis index as an actual integer 0 or 1."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise PhotonPairError(
            f"{name} must be an integer equal to 0 or 1."
        )

    index = int(value)

    if index not in (0, 1):
        raise PhotonPairError(
            f"{name} must be 0 or 1."
        )

    return index


def _require_photon_pair_state(
    state: PhotonPairState,
) -> None:
    """Check that an observable receives a PhotonPairState instance."""
    if not isinstance(state, PhotonPairState):
        raise TypeError(
            "state must be a PhotonPairState instance."
        )


def _expectation_value(
    state: PhotonPairState,
    operator: Array,
    *,
    observable_name: str,
    tolerance: float = 1e-12,
) -> float:
    """Calculate a real expectation value with an imaginary-part check."""
    _require_photon_pair_state(state)

    psi = state.state_vector
    value = np.vdot(
        psi,
        operator @ psi,
    )

    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        raise PhotonPairError(
            f"{observable_name} produced a non-finite result."
        )

    if abs(value.imag) > tolerance:
        raise PhotonPairError(
            f"{observable_name} has a significant imaginary component: "
            f"{value.imag:.3e}."
        )

    return float(value.real)


@dataclass(frozen=True, slots=True)
class PhotonPairDimensions:
    """Dimensions of a two-photon polarization Hilbert space."""

    photon_a: int = 2
    photon_b: int = 2

    def __post_init__(self) -> None:
        for name, value in (
            ("photon_a", self.photon_a),
            ("photon_b", self.photon_b),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, np.integer),
            ):
                raise PhotonPairError(
                    f"{name} must be an integer."
                )

            if value != 2:
                raise PhotonPairError(
                    "This module currently models two-level "
                    "polarization states."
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

        if dimensions is None:
            dims = PhotonPairDimensions()
        elif isinstance(dimensions, PhotonPairDimensions):
            dims = dimensions
        else:
            raise PhotonPairError(
                "dimensions must be a PhotonPairDimensions instance."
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

        object.__setattr__(
            self,
            "dimensions",
            dims,
        )

        object.__setattr__(
            self,
            "_state_vector",
            vector,
        )

    @property
    def state_vector(self) -> Array:
        """Return a defensive copy of the normalized state vector."""
        return np.array(
            self._state_vector,
            copy=True,
        )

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
        return float(
            np.linalg.norm(self._state_vector)
        )

    @property
    def purity(self) -> float:
        """Return the purity Tr(rho²) of the pair state."""
        rho = self.density_matrix

        value = np.trace(
            rho @ rho
        )

        return float(value.real)

    def probability(
        self,
        basis_index: int,
    ) -> float:
        """Return the computational-basis probability for one basis state."""
        if isinstance(basis_index, (bool, np.bool_)) or not isinstance(
            basis_index,
            (int, np.integer),
        ):
            raise TypeError(
                "basis_index must be an integer."
            )

        index = int(basis_index)

        if not 0 <= index < self.dimensions.total_dimension:
            raise IndexError(
                f"basis_index must be in "
                f"[0, {self.dimensions.total_dimension - 1}]."
            )

        return float(
            abs(self._state_vector[index]) ** 2
        )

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
    index_a = _validate_basis_index(
        photon_a,
        name="photon_a",
    )

    index_b = _validate_basis_index(
        photon_b,
        name="photon_b",
    )

    index = 2 * index_a + index_b

    state = np.zeros(
        4,
        dtype=np.complex128,
    )

    state[index] = 1.0

    return PhotonPairState(state)


def bell_state(
    label: BellLabel = "phi_plus",
) -> PhotonPairState:
    """Construct one of the four standard Bell states."""
    if not isinstance(label, str):
        raise PhotonPairError(
            "Bell-state label must be a string."
        )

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
        raise PhotonPairError(
            "label must be one of: "
            "'phi_plus', 'phi_minus', 'psi_plus', 'psi_minus'."
        )

    return PhotonPairState(
        states[label]
    )


def product_state(
    photon_a: npt.ArrayLike,
    photon_b: npt.ArrayLike,
    tolerance: float = 1e-10,
) -> PhotonPairState:
    """Construct the product state |photon_a> ⊗ |photon_b>."""
    tolerance = _validate_tolerance(tolerance)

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

    if a.size != 2 or b.size != 2:
        raise PhotonPairError(
            "Each photon state vector must have dimension 2."
        )

    return PhotonPairState(
        np.kron(a, b),
        tolerance=tolerance,
    )


def product_basis_state(
    photon_a: Literal[0, 1],
    photon_b: Literal[0, 1],
) -> PhotonPairState:
    """Construct a computational-basis product state."""
    return computational_basis_state(
        photon_a,
        photon_b,
    )


def reduced_density_matrix(
    state: PhotonPairState,
    subsystem: Literal["A", "B"],
) -> Array:
    """Return the reduced density matrix of photon A or B."""
    _require_photon_pair_state(state)

    if subsystem not in ("A", "B"):
        raise PhotonPairError(
            "subsystem must be 'A' or 'B'."
        )

    rho = state.density_matrix.reshape(
        2,
        2,
        2,
        2,
    )

    if subsystem == "A":
        # rho_A[a,c] = sum_b rho[a,b,c,b]
        reduced = np.einsum(
            "abcb->ac",
            rho,
            optimize=True,
        )
    else:
        # rho_B[b,d] = sum_a rho[a,b,a,d]
        reduced = np.einsum(
            "abad->bd",
            rho,
            optimize=True,
        )

    return np.asarray(
        reduced,
        dtype=np.complex128,
    )


def concurrence_pure_state(
    state: PhotonPairState,
) -> float:
    """Return Wootters concurrence for a pure two-qubit state.

    For a pure state represented in the computational basis,

        C = 2 |a00 a11 - a01 a10|.

    The result is clipped only against tiny numerical excursions outside
    [0, 1].
    """
    _require_photon_pair_state(state)

    amplitudes = state.state_vector

    determinant = (
        amplitudes[0] * amplitudes[3]
        - amplitudes[1] * amplitudes[2]
    )

    concurrence = float(
        2.0 * abs(determinant)
    )

    numerical_tolerance = 1e-12

    if (
        concurrence < 0.0
        and concurrence >= -numerical_tolerance
    ):
        concurrence = 0.0

    if (
        concurrence > 1.0
        and concurrence <= 1.0 + numerical_tolerance
    ):
        concurrence = 1.0

    if not 0.0 <= concurrence <= 1.0:
        raise PhotonPairError(
            "Computed concurrence outside physical range: "
            f"{concurrence}."
        )

    return concurrence


def correlation_z(
    state: PhotonPairState,
) -> float:
    """Return <sigma_z ⊗ sigma_z> for the computational basis."""
    sigma_z = np.array(
        [
            [1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=np.complex128,
    )

    operator = np.kron(
        sigma_z,
        sigma_z,
    )

    return _expectation_value(
        state,
        operator,
        observable_name="correlation_z",
    )


def correlation_x(
    state: PhotonPairState,
) -> float:
    """Return <sigma_x ⊗ sigma_x>."""
    sigma_x = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.complex128,
    )

    operator = np.kron(
        sigma_x,
        sigma_x,
    )

    return _expectation_value(
        state,
        operator,
        observable_name="correlation_x",
    )


def correlation_y(
    state: PhotonPairState,
) -> float:
    """Return <sigma_y ⊗ sigma_y>."""
    sigma_y = np.array(
        [
            [0.0, -1.0j],
            [1.0j, 0.0],
        ],
        dtype=np.complex128,
    )

    operator = np.kron(
        sigma_y,
        sigma_y,
    )

    return _expectation_value(
        state,
        operator,
        observable_name="correlation_y",
    )


def _run_self_tests() -> None:
    """Run deterministic internal validation tests."""

    # Computational basis state |00>.
    state_00 = computational_basis_state(
        0,
        0,
    )

    assert np.isclose(state_00.norm, 1.0)
    assert np.isclose(state_00.purity, 1.0)

    assert np.allclose(
        state_00.probabilities(),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )

    # Product state |0> ⊗ |1> = |01>.
    product = product_basis_state(
        0,
        1,
    )

    assert np.allclose(
        product.state_vector,
        np.array([0.0, 1.0, 0.0, 0.0]),
    )

    assert np.isclose(
        concurrence_pure_state(product),
        0.0,
    )

    # Bell state |Phi+>.
    phi_plus = bell_state("phi_plus")

    assert np.isclose(phi_plus.norm, 1.0)
    assert np.isclose(phi_plus.purity, 1.0)

    assert np.allclose(
        phi_plus.probabilities(),
        np.array([0.5, 0.0, 0.0, 0.5]),
    )

    assert np.isclose(
        concurrence_pure_state(phi_plus),
        1.0,
    )

    rho_a = reduced_density_matrix(
        phi_plus,
        "A",
    )

    rho_b = reduced_density_matrix(
        phi_plus,
        "B",
    )

    expected_reduced = (
        0.5 * np.eye(2, dtype=np.complex128)
    )

    assert np.allclose(
        rho_a,
        expected_reduced,
    )

    assert np.allclose(
        rho_b,
        expected_reduced,
    )

    # Bell correlations.
    assert np.isclose(
        correlation_x(phi_plus),
        1.0,
    )

    assert np.isclose(
        correlation_y(phi_plus),
        -1.0,
    )

    assert np.isclose(
        correlation_z(phi_plus),
        1.0,
    )

    # |Psi-> has the expected singlet correlations.
    psi_minus = bell_state("psi_minus")

    assert np.isclose(
        concurrence_pure_state(psi_minus),
        1.0,
    )

    assert np.isclose(
        correlation_x(psi_minus),
        -1.0,
    )

    assert np.isclose(
        correlation_y(psi_minus),
        -1.0,
    )

    assert np.isclose(
        correlation_z(psi_minus),
        -1.0,
    )

    # Defensive-copy check.
    exposed = phi_plus.state_vector
    exposed[0] = 0.0

    assert np.isclose(
        phi_plus.probability(0),
        0.5,
    )

    # Very small but nonzero vectors remain normalizable.
    small_state = PhotonPairState(
        np.array(
            [1e-300, 0.0, 0.0, 0.0],
            dtype=np.complex128,
        )
    )

    assert np.isclose(
        small_state.norm,
        1.0,
    )

    # Invalid zero state must be rejected.
    try:
        PhotonPairState(
            np.zeros(4, dtype=np.complex128)
        )
    except PhotonPairError:
        pass
    else:
        raise AssertionError(
            "Zero state was not rejected."
        )

    # Invalid state dimension must be rejected.
    try:
        PhotonPairState(
            np.ones(3, dtype=np.complex128)
        )
    except PhotonPairError:
        pass
    else:
        raise AssertionError(
            "Invalid state dimension was not rejected."
        )

    # Invalid dimensions must be rejected.
    for invalid_dimensions in (
        (2.0, 2),
        (True, 2),
        (2, np.bool_(True)),
        (3, 2),
    ):
        try:
            PhotonPairDimensions(*invalid_dimensions)
        except PhotonPairError:
            pass
        else:
            raise AssertionError(
                f"Invalid dimensions were not rejected: "
                f"{invalid_dimensions}."
            )

    # Boolean basis indices must be rejected.
    for invalid_index in (
        True,
        np.bool_(False),
        0.0,
    ):
        try:
            computational_basis_state(
                invalid_index,
                0,
            )
        except PhotonPairError:
            pass
        else:
            raise AssertionError(
                f"Invalid basis index was not rejected: "
                f"{invalid_index!r}."
            )

    # Invalid tolerance must be rejected.
    for invalid_tolerance in (
        True,
        np.bool_(True),
        0.0,
        -1.0,
        float("inf"),
    ):
        try:
            PhotonPairState(
                np.array([1.0, 0.0, 0.0, 0.0]),
                tolerance=invalid_tolerance,
            )
        except PhotonPairError:
            pass
        else:
            raise AssertionError(
                f"Invalid tolerance was not rejected: "
                f"{invalid_tolerance!r}."
            )

    # Invalid subsystem selector must be rejected.
    try:
        reduced_density_matrix(
            phi_plus,
            "C",
        )
    except PhotonPairError:
        pass
    else:
        raise AssertionError(
            "Invalid subsystem selector was not rejected."
        )

    # Invalid Bell label must be rejected.
    try:
        bell_state("invalid")
    except PhotonPairError:
        pass
    else:
        raise AssertionError(
            "Invalid Bell label was not rejected."
        )

    # Invalid numerical input must be rejected.
    try:
        PhotonPairState(
            np.array(
                [1.0, np.nan, 0.0, 0.0],
                dtype=np.complex128,
            )
        )
    except PhotonPairError:
        pass
    else:
        raise AssertionError(
            "Non-finite state vector was not rejected."
        )

    print(
        "photon_pairs.py: all self-tests passed."
    )


if __name__ == "__main__":
    _run_self_tests()
