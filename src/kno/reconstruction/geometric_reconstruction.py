
"""
Geometric reconstruction from pairwise distances.

KERR_NEUTRON_OBSERVATORY

This module implements classical multidimensional scaling (MDS) to
reconstruct a Euclidean point configuration from pairwise distances.

Given N points and their pairwise distances, classical MDS constructs
a centered Gram matrix and extracts a low-dimensional coordinate
representation through eigendecomposition.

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


def _validate_distance_matrix(
    distances: np.ndarray,
    *,
    symmetry_tolerance: float = 1e-10,
    diagonal_tolerance: float = 1e-10,
) -> np.ndarray:
    """Validate and defensively copy a complete distance matrix."""

    matrix = np.asarray(distances, dtype=float)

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
        atol=diagonal_tolerance,
    ):
        raise GeometricReconstructionError(
            "Distance matrix diagonal must be zero."
        )

    # Remove insignificant numerical asymmetry.
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)

    return matrix


def squared_distance_matrix(
    coordinates: np.ndarray,
) -> np.ndarray:
    """
    Calculate pairwise squared Euclidean distances.

    Coordinates must have shape (number_of_points, dimension).
    """

    points = np.asarray(coordinates, dtype=float)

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

    differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]

    distances_squared = np.sum(differences**2, axis=-1)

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

    n_points = matrix.shape[0]

    centering = (
        np.eye(n_points)
        - np.ones((n_points, n_points)) / n_points
    )

    distances_squared = matrix**2

    gram = (
        -0.5
        * centering
        @ distances_squared
        @ centering
    )

    return 0.5 * (gram + gram.T)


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
        Maximum number of coordinate dimensions to retain.

    eigenvalue_tolerance:
        Relative threshold used to identify numerically significant
        positive eigenvalues.

    Notes
    -----
    If fewer positive eigenvalues exist than requested dimensions,
    the remaining coordinate columns are zero-padded.

    Negative eigenvalues beyond numerical tolerance indicate that
    the supplied distances may not be exactly Euclidean.
    """

    matrix = _validate_distance_matrix(distances)

    dimension = int(embedding_dimension)

    if dimension < 1:
        raise GeometricReconstructionError(
            "Embedding dimension must be at least one."
        )

    tolerance = float(eigenvalue_tolerance)

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise GeometricReconstructionError(
            "Eigenvalue tolerance must be finite and positive."
        )

    gram = double_centered_gram_matrix(matrix)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    # Descending order, largest eigenvalue first.
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    scale = max(
        1.0,
        float(np.max(np.abs(eigenvalues))),
    )

    threshold = tolerance * scale

    significant_positive = eigenvalues > threshold

    numerical_rank = int(
        np.count_nonzero(significant_positive)
    )

    retained_values = np.maximum(
        eigenvalues[:dimension],
        0.0,
    )

    retained_vectors = eigenvectors[:, :dimension]

    coordinates = (
        retained_vectors
        * np.sqrt(retained_values)[np.newaxis, :]
    )

    if coordinates.shape[1] < dimension:
        padding = np.zeros(
            (coordinates.shape[0], dimension - coordinates.shape[1])
        )

        coordinates = np.hstack((coordinates, padding))

    # Centering should already be guaranteed by classical MDS.
    coordinates -= np.mean(coordinates, axis=0, keepdims=True)

    reconstructed_distances = distance_matrix_from_coordinates(
        coordinates
    )

    residuals = reconstructed_distances - matrix

    denominator = float(np.sum(matrix**2))

    if denominator == 0.0:
        stress = 0.0
    else:
        stress = float(
            np.sqrt(np.sum(residuals**2) / denominator)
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

    tol = float(tolerance)

    if not np.isfinite(tol) or tol <= 0.0:
        raise GeometricReconstructionError(
            "Tolerance must be finite and positive."
        )

    gram = double_centered_gram_matrix(distances)

    eigenvalues = np.linalg.eigvalsh(gram)

    scale = max(
        1.0,
        float(np.max(np.abs(eigenvalues))),
    )

    return bool(np.min(eigenvalues) >= -tol * scale)


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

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

    # Reconstruction in a larger embedding space must preserve distances.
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

    # A non-Euclidean three-point distance configuration.
    invalid_euclidean = np.array(
        [
            [0.0, 1.0, 3.0],
            [1.0, 0.0, 1.0],
            [3.0, 1.0, 0.0],
        ]
    )

    assert not is_euclidean_distance_matrix(
        invalid_euclidean
    )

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
            eigenvalue_tolerance=0.0,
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
