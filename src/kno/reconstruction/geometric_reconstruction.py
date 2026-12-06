"""
Geometric reconstruction from pairwise distances.

KERR_NEUTRON_OBSERVATORY

This module implements classical multidimensional scaling (MDS) to
reconstruct a Euclidean point configuration from complete pairwise
distances.

Mathematical basis
------------------
For a matrix of squared Euclidean distances D²:

    B = -1/2 J D² J

where:

    J = I - 11ᵀ/N

is the centering matrix.

The reconstructed coordinates are obtained from the positive
eigenvalues and corresponding eigenvectors of B:

    X = V sqrt(Lambda)

Scope
-----
This is a Euclidean spatial reconstruction method.

It does not reconstruct:
- a Lorentzian spacetime metric;
- a Kerr geometry;
- causal structure;
- gravitational curvature;
- missing or unobserved distances;
- the physical embedding of an observer network.

The reconstruction is determined only up to rigid transformations
and, depending on the data, possible reflection.

Units
-----
Input distances and reconstructed coordinates use the same units.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


class GeometricReconstructionError(ValueError):
    """Raised when geometric reconstruction inputs are invalid."""


@dataclass(frozen=True, slots=True)
class ReconstructionResult:
    """Result of a Euclidean distance-based reconstruction."""

    coordinates: np.ndarray
    gram_matrix: np.ndarray
    eigenvalues: np.ndarray
    reconstructed_distances: np.ndarray
    distance_residuals: np.ndarray
    stress: float
    embedding_dimension: int
    numerical_rank: int


def _finite_real(name: str, value: Real) -> float:
    """Validate a finite real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise GeometricReconstructionError(
            f"{name} must be a real scalar."
        )

    result = float(value)

    if not math.isfinite(result):
        raise GeometricReconstructionError(
            f"{name} must be finite."
        )

    return result


def _validate_distance_matrix(
    distances: np.ndarray,
    *,
    symmetry_tolerance: float = 1e-10,
    diagonal_tolerance: float = 1e-10,
) -> np.ndarray:
    """Validate and defensively copy a complete distance matrix."""

    symmetry_tolerance = _finite_real(
        "symmetry_tolerance", symmetry_tolerance
    )
    diagonal_tolerance = _finite_real(
        "diagonal_tolerance", diagonal_tolerance
    )

    if symmetry_tolerance < 0.0 or diagonal_tolerance < 0.0:
        raise GeometricReconstructionError(
            "Validation tolerances must be non-negative."
        )

    try:
        matrix = np.asarray(distances, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometricReconstructionError(
            "Distance matrix must contain real numerical values."
        ) from exc

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise GeometricReconstructionError(
            "Distance matrix must be square."
        )

    if matrix.shape[0] < 2:
        raise GeometricReconstructionError(
            "At least two points are required."
        )

    if not np.all(np.isfinite(matrix)):
        raise GeometricReconstructionError(
            "Distance matrix must contain only finite values."
        )

    if np.any(matrix < 0.0):
        raise GeometricReconstructionError(
            "Distances cannot be negative."
        )

    if not np.allclose(
        matrix,
        matrix.T,
        rtol=symmetry_tolerance,
        atol=symmetry_tolerance,
    ):
        raise GeometricReconstructionError(
            "Distance matrix must be symmetric."
        )

    if not np.allclose(
        np.diag(matrix),
        0.0,
        rtol=0.0,
        atol=diagonal_tolerance,
    ):
        raise GeometricReconstructionError(
            "Distance matrix diagonal must be zero."
        )

    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)

    return np.array(matrix, dtype=float, copy=True)


def _validate_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Validate a point configuration and return a float copy."""

    try:
        points = np.asarray(coordinates, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometricReconstructionError(
            "Coordinates must contain real numerical values."
        ) from exc

    if points.ndim != 2 or points.shape[0] < 2:
        raise GeometricReconstructionError(
            "Coordinates must be a 2D array containing at least two points."
        )

    if points.shape[1] < 1:
        raise GeometricReconstructionError(
            "Coordinates must contain at least one dimension."
        )

    if not np.all(np.isfinite(points)):
        raise GeometricReconstructionError(
            "Coordinates must contain only finite values."
        )

    return np.array(points, dtype=float, copy=True)


def squared_distance_matrix(
    coordinates: np.ndarray,
) -> np.ndarray:
    """
    Calculate pairwise squared Euclidean distances.

    Coordinates must have shape (number_of_points, dimension).
    """
    points = _validate_coordinates(coordinates)

    with np.errstate(over="ignore", invalid="ignore"):
        differences = (
            points[:, np.newaxis, :] - points[np.newaxis, :, :]
        )
        distances_squared = np.sum(differences**2, axis=-1)

    if not np.all(np.isfinite(distances_squared)):
        raise GeometricReconstructionError(
            "Squared distances overflowed or became non-finite."
        )

    distances_squared = 0.5 * (
        distances_squared + distances_squared.T
    )
    np.fill_diagonal(distances_squared, 0.0)

    return distances_squared


def distance_matrix_from_coordinates(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Calculate pairwise Euclidean distances."""
    return np.sqrt(squared_distance_matrix(coordinates))


def double_centered_gram_matrix(
    distances: np.ndarray,
) -> np.ndarray:
    """
    Construct the classical MDS Gram matrix.

        B = -1/2 J D² J

    A Euclidean distance matrix produces a positive-semidefinite
    Gram matrix up to numerical precision.
    """
    matrix = _validate_distance_matrix(distances)

    with np.errstate(over="ignore", invalid="ignore"):
        distances_squared = matrix**2

    if not np.all(np.isfinite(distances_squared)):
        raise GeometricReconstructionError(
            "Squared distances overflowed."
        )

    n_points = matrix.shape[0]

    centering = (
        np.eye(n_points)
        - np.ones((n_points, n_points)) / n_points
    )

    gram = (
        -0.5
        * centering
        @ distances_squared
        @ centering
    )

    if not np.all(np.isfinite(gram)):
        raise GeometricReconstructionError(
            "Gram matrix contains non-finite values."
        )

    return 0.5 * (gram + gram.T)


def _spectral_scale(eigenvalues: np.ndarray) -> float:
    """Return a scale for relative eigenvalue comparisons."""
    return float(np.max(np.abs(eigenvalues)))


def reconstruct_euclidean_geometry(
    distances: np.ndarray,
    *,
    embedding_dimension: int = 3,
    eigenvalue_tolerance: float = 1e-10,
) -> ReconstructionResult:
    """
    Reconstruct a Euclidean point configuration using classical MDS.

    Parameters
    ----------
    distances:
        Complete symmetric pairwise distance matrix.

    embedding_dimension:
        Number of coordinate dimensions to retain. If fewer positive
        eigenvalues exist, remaining coordinate columns are zero-padded.

    eigenvalue_tolerance:
        Relative threshold used to identify numerically significant
        positive eigenvalues.

    Notes
    -----
    Negative eigenvalues beyond numerical tolerance indicate that
    the supplied distances may not be exactly Euclidean.

    The algorithm retains the largest positive eigenvalues. It does
    not force a non-Euclidean distance matrix to become Euclidean
    without residual error.
    """
    matrix = _validate_distance_matrix(distances)

    if (
        isinstance(embedding_dimension, (bool, np.bool_))
        or not isinstance(embedding_dimension, Integral)
    ):
        raise GeometricReconstructionError(
            "Embedding dimension must be an integer."
        )

    dimension = int(embedding_dimension)

    if dimension < 1:
        raise GeometricReconstructionError(
            "Embedding dimension must be at least one."
        )

    tolerance = _finite_real(
        "eigenvalue_tolerance", eigenvalue_tolerance
    )

    if tolerance <= 0.0:
        raise GeometricReconstructionError(
            "Eigenvalue tolerance must be finite and positive."
        )

    gram = double_centered_gram_matrix(matrix)

    try:
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
    except np.linalg.LinAlgError as exc:
        raise GeometricReconstructionError(
            "Gram matrix eigendecomposition did not converge."
        ) from exc

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    spectral_scale = _spectral_scale(eigenvalues)

    if spectral_scale == 0.0:
        threshold = 0.0
    else:
        threshold = tolerance * spectral_scale

    significant_positive = eigenvalues > threshold
    numerical_rank = int(np.count_nonzero(significant_positive))

    retained_count = min(dimension, eigenvalues.size)

    retained_values = np.maximum(
        eigenvalues[:retained_count],
        0.0,
    )

    retained_vectors = eigenvectors[:, :retained_count]

    coordinates = (
        retained_vectors
        * np.sqrt(retained_values)[np.newaxis, :]
    )

    if coordinates.shape[1] < dimension:
        padding = np.zeros(
            (coordinates.shape[0], dimension - coordinates.shape[1]),
            dtype=float,
        )
        coordinates = np.hstack((coordinates, padding))

    coordinates -= np.mean(
        coordinates,
        axis=0,
        keepdims=True,
    )

    reconstructed_distances = distance_matrix_from_coordinates(
        coordinates
    )

    residuals = reconstructed_distances - matrix

    denominator = float(np.sum(matrix**2))
    numerator = float(np.sum(residuals**2))

    if denominator == 0.0:
        stress = 0.0
    else:
        stress = math.sqrt(numerator / denominator)

    if not math.isfinite(stress):
        raise GeometricReconstructionError(
            "Reconstruction stress is not finite."
        )

    return ReconstructionResult(
        coordinates=coordinates,
        gram_matrix=gram,
        eigenvalues=eigenvalues,
        reconstructed_distances=reconstructed_distances,
        distance_residuals=residuals,
        stress=stress,
        embedding_dimension=dimension,
        numerical_rank=numerical_rank,
    )


def is_euclidean_distance_matrix(
    distances: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> bool:
    """
    Test whether a complete distance matrix is Euclidean within tolerance.

    The test checks positive semidefiniteness of the double-centered
    Gram matrix. It is a numerical criterion, not an exact proof.
    """
    tol = _finite_real("tolerance", tolerance)

    if tol <= 0.0:
        raise GeometricReconstructionError(
            "Tolerance must be finite and positive."
        )

    gram = double_centered_gram_matrix(distances)

    try:
        eigenvalues = np.linalg.eigvalsh(gram)
    except np.linalg.LinAlgError as exc:
        raise GeometricReconstructionError(
            "Gram matrix eigendecomposition did not converge."
        ) from exc

    scale = _spectral_scale(eigenvalues)

    if scale == 0.0:
        return True

    return bool(np.min(eigenvalues) >= -tol * scale)


def _run_self_tests() -> None:
    """Run analytical, numerical, and validation consistency checks."""

    # Three non-collinear points in a Euclidean plane.
    original = np.array(
        [
            [0.0, 0.0],
            [3.0, 0.0],
            [0.0, 4.0],
        ]
    )

    distances = distance_matrix_from_coordinates(original)

    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0.0)
    assert is_euclidean_distance_matrix(distances)

    result = reconstruct_euclidean_geometry(
        distances,
        embedding_dimension=2,
    )

    assert result.coordinates.shape == (3, 2)
    assert result.numerical_rank == 2
    assert result.stress < 1e-10
    assert np.allclose(
        result.reconstructed_distances,
        distances,
        atol=1e-10,
    )

    # Reconstruction in a larger embedding space preserves distances.
    result_3d = reconstruct_euclidean_geometry(
        distances,
        embedding_dimension=3,
    )

    assert result_3d.coordinates.shape == (3, 3)
    assert np.allclose(
        result_3d.reconstructed_distances,
        distances,
        atol=1e-10,
    )

    # Collinear points have numerical rank one.
    collinear = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [5.0, 0.0],
        ]
    )

    collinear_distances = distance_matrix_from_coordinates(
        collinear
    )

    collinear_result = reconstruct_euclidean_geometry(
        collinear_distances,
        embedding_dimension=3,
    )

    assert collinear_result.numerical_rank == 1
    assert collinear_result.stress < 1e-10

    # Zero distances are valid for coincident points.
    coincident = np.zeros((3, 3))
    zero_result = reconstruct_euclidean_geometry(
        coincident,
        embedding_dimension=2,
    )

    assert zero_result.numerical_rank == 0
    assert zero_result.stress == 0.0
    assert np.allclose(zero_result.coordinates, 0.0)

    # A non-Euclidean three-point distance configuration.
    invalid_euclidean = np.array(
        [
            [0.0, 1.0, 3.0],
            [1.0, 0.0, 1.0],
            [3.0, 1.0, 0.0],
        ]
    )

    assert not is_euclidean_distance_matrix(invalid_euclidean)

    # Scale invariance of the relative eigenvalue threshold.
    scale_factor = 1e-8
    scaled_result = reconstruct_euclidean_geometry(
        distances * scale_factor,
        embedding_dimension=2,
    )

    assert scaled_result.numerical_rank == 2
    assert scaled_result.stress < 1e-10

    invalid_calls = (
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, 1.0], [2.0, 0.0]])
        ),
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, -1.0], [-1.0, 0.0]])
        ),
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            embedding_dimension=0,
        ),
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            embedding_dimension=1.5,
        ),
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            eigenvalue_tolerance=0.0,
        ),
        lambda: reconstruct_euclidean_geometry(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            eigenvalue_tolerance=float("nan"),
        ),
        lambda: distance_matrix_from_coordinates(
            np.array([[0.0, 0.0], [float("inf"), 1.0]])
        ),
        lambda: is_euclidean_distance_matrix(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            tolerance=-1.0,
        ),
        lambda: _validate_distance_matrix(
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            symmetry_tolerance=-1.0,
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except GeometricReconstructionError:
            pass
        else:
            raise AssertionError(
                "Invalid reconstruction input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("geometric_reconstruction.py: self-tests passed.")
