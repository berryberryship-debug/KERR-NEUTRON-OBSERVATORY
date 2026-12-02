
"""
density_matrix.py

Outils fondamentaux pour les matrices de densité quantiques.

Conventions :
- matrices complexes ;
- base de calcul fournie par l'appelant ;
- trace normalisée à 1 ;
- états physiques représentés par des matrices hermitiennes
  positives semi-définies.

Fonctions :
- validation physique et numérique ;
- construction depuis un vecteur d'état ;
- construction d'états mixtes ;
- pureté ;
- entropie de von Neumann ;
- valeurs propres ;
- fidélité ;
- distance de trace ;
- distance de Hilbert-Schmidt.

Attention :
La distance de Hilbert-Schmidt n'est pas une distance
contractante générale sous tous les canaux quantiques.
La distance de trace possède cette propriété pour les
canaux complètement positifs et préservant la trace.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]
ComplexVector = NDArray[np.complex128]


class DensityMatrixError(ValueError):
    """Erreur de validation ou d'opération sur une matrice de densité."""


def _validate_tolerance(tolerance: float) -> float:
    try:
        value = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise DensityMatrixError(
            "La tolérance doit être numérique."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise DensityMatrixError(
            "La tolérance doit être finie et strictement positive."
        )

    return value


def _as_complex_matrix(matrix: NDArray) -> ComplexMatrix:
    try:
        result = np.asarray(matrix, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise DensityMatrixError(
            "La matrice doit contenir des valeurs numériques."
        ) from exc

    if result.ndim != 2:
        raise DensityMatrixError(
            "La matrice doit être bidimensionnelle."
        )

    if result.shape[0] == 0 or result.shape[1] == 0:
        raise DensityMatrixError(
            "La matrice ne peut pas être vide."
        )

    if not np.all(np.isfinite(result)):
        raise DensityMatrixError(
            "La matrice contient des valeurs non finies."
        )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def _as_complex_vector(vector: NDArray) -> ComplexVector:
    try:
        result = np.asarray(vector, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise DensityMatrixError(
            "Le vecteur doit contenir des valeurs numériques."
        ) from exc

    if result.ndim != 1 or result.size == 0:
        raise DensityMatrixError(
            "Le vecteur doit être unidimensionnel et non vide."
        )

    if not np.all(np.isfinite(result)):
        raise DensityMatrixError(
            "Le vecteur contient des valeurs non finies."
        )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def validate_density_matrix(
    matrix: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Valide une matrice de densité.

    Conditions :
        rho = rho†
        Tr(rho) = 1
        rho >= 0
    """
    tolerance = _validate_tolerance(tolerance)
    rho = _as_complex_matrix(matrix)

    if rho.shape[0] != rho.shape[1]:
        raise DensityMatrixError(
            "Une matrice de densité doit être carrée."
        )

    if not np.allclose(
        rho,
        rho.conj().T,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DensityMatrixError(
            "La matrice doit être hermitienne."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if not np.isclose(
        trace,
        1.0,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DensityMatrixError(
            "La trace doit être égale à 1."
        )

    eigenvalues = np.linalg.eigvalsh(rho)

    if float(np.min(eigenvalues)) < -tolerance:
        raise DensityMatrixError(
            "La matrice doit être positive semi-définie."
        )

    return rho


def normalize_state_vector(
    state: NDArray,
    tolerance: float = 1e-12,
) -> ComplexVector:
    """Normalise un vecteur d'état non nul."""
    tolerance = _validate_tolerance(tolerance)
    vector = _as_complex_vector(state)

    norm = float(np.linalg.norm(vector))

    if norm <= tolerance:
        raise DensityMatrixError(
            "Un vecteur nul ne peut pas représenter un état."
        )

    return vector / norm


def density_matrix_from_state(
    state: NDArray,
    normalize: bool = False,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Construit un état pur :

        rho = |psi><psi|

    Si normalize=False, le vecteur doit déjà être normalisé.
    """
    tolerance = _validate_tolerance(tolerance)
    vector = _as_complex_vector(state)

    norm_squared = float(np.vdot(vector, vector).real)

    if normalize:
        if norm_squared <= tolerance:
            raise DensityMatrixError(
                "Un vecteur nul ne peut pas être normalisé."
            )

        vector = vector / np.sqrt(norm_squared)

    elif not np.isclose(
        norm_squared,
        1.0,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DensityMatrixError(
            "Le vecteur doit être normalisé."
        )

    rho = np.outer(
        vector,
        vector.conj(),
    )

    return validate_density_matrix(
        rho,
        tolerance,
    )


def maximally_mixed_state(
    dimension: int,
) -> ComplexMatrix:
    """Construit l'état maximalement mixte I/d."""
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, (int, np.integer))
        or dimension < 1
    ):
        raise DensityMatrixError(
            "dimension doit être un entier positif."
        )

    return np.eye(
        dimension,
        dtype=np.complex128,
    ) / dimension


def mixture_of_states(
    states: tuple[NDArray, ...],
    probabilities: tuple[float, ...],
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Construit un mélange statistique :

        rho = sum_i p_i |psi_i><psi_i|

    Les vecteurs fournis doivent être normalisés.
    """
    tolerance = _validate_tolerance(tolerance)

    if not states or len(states) != len(probabilities):
        raise DensityMatrixError(
            "Il faut autant d'états que de probabilités."
        )

    weights = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(weights)):
        raise DensityMatrixError(
            "Les probabilités doivent être finies."
        )

    if np.any(weights < 0.0):
        raise DensityMatrixError(
            "Les probabilités ne peuvent pas être négatives."
        )

    if not np.isclose(
        np.sum(weights),
        1.0,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DensityMatrixError(
            "La somme des probabilités doit être égale à 1."
        )

    vectors = [
        _as_complex_vector(state)
        for state in states
    ]

    dimension = vectors[0].size

    if any(vector.size != dimension for vector in vectors):
        raise DensityMatrixError(
            "Tous les états doivent avoir la même dimension."
        )

    result = np.zeros(
        (dimension, dimension),
        dtype=np.complex128,
    )

    for weight, vector in zip(weights, vectors):
        norm_squared = float(
            np.vdot(vector, vector).real
        )

        if not np.isclose(
            norm_squared,
            1.0,
            atol=tolerance,
            rtol=tolerance,
        ):
            raise DensityMatrixError(
                "Tous les vecteurs doivent être normalisés."
            )

        result += weight * np.outer(
            vector,
            vector.conj(),
        )

    return validate_density_matrix(
        result,
        tolerance,
    )


def eigenvalues(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> NDArray[np.float64]:
    """Retourne les valeurs propres réelles ordonnées."""
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    values = np.linalg.eigvalsh(rho)

    # Les petites valeurs négatives compatibles avec l'erreur
    # numérique sont ramenées à zéro.
    return np.maximum(values, 0.0)


def purity(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Calcule la pureté :

        P(rho) = Tr(rho²)
    """
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    return float(
        np.trace(rho @ rho).real
    )


def linear_entropy(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Entropie linéaire :

        S_L = 1 - Tr(rho²)
    """
    return float(
        1.0 - purity(
            density_matrix,
            tolerance,
        )
    )


def von_neumann_entropy(
    density_matrix: NDArray,
    logarithm_base: float = 2.0,
    tolerance: float = 1e-10,
) -> float:
    """
    Entropie de von Neumann :

        S(rho) = -Tr(rho log(rho))

    Les logarithmes sont exprimés dans la base demandée.
    Base 2 : bits.
    Base e : nats.
    """
    tolerance = _validate_tolerance(tolerance)
    base = float(logarithm_base)

    if not np.isfinite(base) or base <= 0.0 or np.isclose(base, 1.0):
        raise DensityMatrixError(
            "La base logarithmique doit être positive "
            "et différente de 1."
        )

    values = eigenvalues(
        density_matrix,
        tolerance,
    )

    # On conserve toutes les valeurs propres strictement
    # positives : aucune coupure physique arbitraire.
    positive = values[values > 0.0]

    if positive.size == 0:
        return 0.0

    entropy = -np.sum(
        positive * np.log(positive)
    ) / np.log(base)

    return float(entropy)


def trace_distance(
    rho_a: NDArray,
    rho_b: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Distance de trace :

        D(rho, sigma) = 1/2 ||rho - sigma||_1

    Elle appartient à [0, 1] pour deux états normalisés.
    """
    a = validate_density_matrix(
        rho_a,
        tolerance,
    )
    b = validate_density_matrix(
        rho_b,
        tolerance,
    )

    if a.shape != b.shape:
        raise DensityMatrixError(
            "Les matrices doivent avoir la même dimension."
        )

    difference = 0.5 * (a - b)

    singular_values = np.linalg.svd(
        difference,
        compute_uv=False,
    )

    return float(np.sum(singular_values))


def hilbert_schmidt_distance(
    rho_a: NDArray,
    rho_b: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """Distance de Hilbert-Schmidt."""
    a = validate_density_matrix(
        rho_a,
        tolerance,
    )
    b = validate_density_matrix(
        rho_b,
        tolerance,
    )

    if a.shape != b.shape:
        raise DensityMatrixError(
            "Les matrices doivent avoir la même dimension."
        )

    difference = a - b

    return float(
        np.linalg.norm(
            difference,
            ord="fro",
        )
    )


def fidelity(
    rho_a: NDArray,
    rho_b: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Fidélité au sens de la racine de la fidélité :

        F(rho, sigma) =
        [Tr sqrt(sqrt(rho) sigma sqrt(rho))]^2

    Le résultat appartient à [0, 1].
    """
    tolerance = _validate_tolerance(tolerance)

    a = validate_density_matrix(
        rho_a,
        tolerance,
    )
    b = validate_density_matrix(
        rho_b,
        tolerance,
    )

    if a.shape != b.shape:
        raise DensityMatrixError(
            "Les matrices doivent avoir la même dimension."
        )

    values_a, vectors_a = np.linalg.eigh(a)

    sqrt_a = (
        vectors_a
        @ np.diag(np.sqrt(np.maximum(values_a, 0.0)))
        @ vectors_a.conj().T
    )

    intermediate = sqrt_a @ b @ sqrt_a
    intermediate = 0.5 * (
        intermediate + intermediate.conj().T
    )

    values = np.linalg.eigvalsh(intermediate)
    values = np.maximum(values, 0.0)

    result = float(
        np.sum(np.sqrt(values)) ** 2
    )

    return float(np.clip(result, 0.0, 1.0))


def run_self_tests() -> None:
    """Tests internes déterministes."""
    tolerance = 1e-10

    zero = np.array(
        [1.0, 0.0],
        dtype=np.complex128,
    )

    one = np.array(
        [0.0, 1.0],
        dtype=np.complex128,
    )

    plus = np.array(
        [1.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    rho_zero = density_matrix_from_state(zero)
    rho_one = density_matrix_from_state(one)
    rho_plus = density_matrix_from_state(plus)

    # État pur.
    assert np.isclose(
        purity(rho_zero),
        1.0,
        atol=tolerance,
    )

    assert np.isclose(
        von_neumann_entropy(rho_zero),
        0.0,
        atol=tolerance,
    )

    # État maximalement mixte.
    rho_mixed = maximally_mixed_state(2)

    assert np.isclose(
        purity(rho_mixed),
        0.5,
        atol=tolerance,
    )

    assert np.isclose(
        von_neumann_entropy(rho_mixed),
        1.0,
        atol=tolerance,
    )

    # Mélange statistique équiprobable.
    mixture = mixture_of_states(
        (zero, one),
        (0.5, 0.5),
    )

    assert np.allclose(
        mixture,
        rho_mixed,
        atol=tolerance,
    )

    # Entropie linéaire.
    assert np.isclose(
        linear_entropy(rho_mixed),
        0.5,
        atol=tolerance,
    )

    # Distances entre états orthogonaux.
    assert np.isclose(
        trace_distance(rho_zero, rho_one),
        1.0,
        atol=tolerance,
    )

    assert np.isclose(
        fidelity(rho_zero, rho_one),
        0.0,
        atol=tolerance,
    )

    assert np.isclose(
        fidelity(rho_zero, rho_zero),
        1.0,
        atol=tolerance,
    )

    # États identiques : distance nulle.
    assert np.isclose(
        trace_distance(rho_plus, rho_plus),
        0.0,
        atol=tolerance,
    )

    assert np.isclose(
        hilbert_schmidt_distance(
            rho_plus,
            rho_plus,
        ),
        0.0,
        atol=tolerance,
    )

    # Normalisation explicite d'un vecteur.
    normalized = normalize_state_vector(
        np.array([2.0, 0.0])
    )

    assert np.isclose(
        np.linalg.norm(normalized),
        1.0,
        atol=tolerance,
    )

    # Rejet d'une matrice non hermitienne.
    try:
        validate_density_matrix(
            np.array(
                [
                    [0.5, 0.2j],
                    [0.0, 0.5],
                ],
                dtype=np.complex128,
            )
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une matrice non hermitienne aurait dû être rejetée."
        )

    # Rejet d'une matrice de trace incorrecte.
    try:
        validate_density_matrix(
            np.eye(2, dtype=np.complex128)
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une matrice de trace incorrecte aurait dû être rejetée."
        )

    # Rejet d'une matrice non positive.
    try:
        validate_density_matrix(
            np.array(
                [
                    [1.2, 0.0],
                    [0.0, -0.2],
                ],
                dtype=np.complex128,
            )
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une matrice non positive aurait dû être rejetée."
        )


if __name__ == "__main__":
    run_self_tests()
    print("density_matrix.py: all self-tests passed.")
