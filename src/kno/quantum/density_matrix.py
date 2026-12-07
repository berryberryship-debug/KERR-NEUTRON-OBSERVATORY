
"""
density_matrix.py

Outils fondamentaux pour les matrices de densité quantiques.

Conventions :
- matrices complexes ;
- base de calcul fournie par l'appelant ;
- trace normalisée à 1 ;
- états physiques représentés par des matrices hermitiennes
  positives semi-définies, à la tolérance numérique près.

Fonctions :
- validation physique et numérique ;
- construction depuis un vecteur d'état ;
- construction d'états mixtes ;
- pureté et entropie linéaire ;
- entropie de von Neumann ;
- valeurs propres ;
- fidélité ;
- distance de trace ;
- distance de Hilbert-Schmidt.

Attention :
La distance de Hilbert-Schmidt n'est pas contractante en général
sous les canaux quantiques.
La distance de trace est contractante sous les applications
complètement positives et préservant la trace (CPTP).
"""

from __future__ import annotations

from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]
ComplexVector = NDArray[np.complex128]


class DensityMatrixError(ValueError):
    """Erreur de validation ou d'opération sur une matrice de densité."""


def _validate_tolerance(tolerance: float) -> float:
    """Valide une tolérance numérique réelle, finie et strictement positive."""
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance, Real
    ):
        raise DensityMatrixError(
            "La tolérance doit être un réel."
        )

    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DensityMatrixError(
            "La tolérance doit être convertible en réel."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise DensityMatrixError(
            "La tolérance doit être finie et strictement positive."
        )

    return value


def _validate_real_scalar(value: object, name: str) -> float:
    """Valide un scalaire réel fini, sans accepter les booléens."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DensityMatrixError(
            f"{name} doit être un nombre réel."
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DensityMatrixError(
            f"{name} ne peut pas être converti en réel fini."
        ) from exc

    if not np.isfinite(result):
        raise DensityMatrixError(
            f"{name} doit être fini."
        )

    return result


def _as_complex_matrix(matrix: NDArray) -> ComplexMatrix:
    """Convertit une entrée en matrice complexe finie et indépendante."""
    try:
        result = np.asarray(matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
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
    """Convertit une entrée en vecteur complexe fini et indépendant."""
    try:
        result = np.asarray(vector, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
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


def _stable_vector_norm(vector: ComplexVector) -> float:
    """
    Calcule une norme euclidienne en limitant les débordements
    intermédiaires.
    """
    scale = float(np.max(np.abs(vector)))

    if scale == 0.0:
        return 0.0

    scaled_norm = float(
        np.linalg.norm(vector / scale)
    )

    norm = scale * scaled_norm

    if not np.isfinite(norm):
        raise DensityMatrixError(
            "La norme du vecteur dépasse la plage numérique disponible."
        )

    return norm


def validate_density_matrix(
    matrix: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Valide une matrice de densité.

    Conditions :
        rho = rho†
        Tr(rho) = 1
        rho >= 0, à la tolérance numérique près.

    Les comparaisons utilisent une tolérance absolue.
    La matrice retournée est une copie hermitisée.

    Les petites valeurs propres négatives compatibles avec
    la tolérance ne sont pas projetées artificiellement à zéro.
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
        rtol=0.0,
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
        rtol=0.0,
    ):
        raise DensityMatrixError(
            "La trace doit être égale à 1."
        )

    try:
        values = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise DensityMatrixError(
            "Le calcul des valeurs propres a échoué."
        ) from exc

    if float(np.min(values)) < -tolerance:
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

    norm = _stable_vector_norm(vector)

    if norm <= tolerance:
        raise DensityMatrixError(
            "Un vecteur nul ou numériquement négligeable "
            "ne peut pas représenter un état."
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

    if not isinstance(normalize, (bool, np.bool_)):
        raise DensityMatrixError(
            "normalize doit être un booléen."
        )

    vector = _as_complex_vector(state)
    norm = _stable_vector_norm(vector)

    if normalize:
        if norm <= tolerance:
            raise DensityMatrixError(
                "Un vecteur nul ne peut pas être normalisé."
            )

        vector = vector / norm

    elif not np.isclose(
        norm,
        1.0,
        atol=tolerance,
        rtol=0.0,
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
        isinstance(dimension, (bool, np.bool_))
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
    states: Sequence[NDArray],
    probabilities: Sequence[float],
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Construit un mélange statistique :

        rho = sum_i p_i |psi_i><psi_i|

    Les vecteurs fournis doivent être normalisés.
    Les probabilités doivent être réelles, positives ou nulles,
    et leur somme doit être égale à 1.
    """
    tolerance = _validate_tolerance(tolerance)

    try:
        state_items = tuple(states)
        probability_items = tuple(probabilities)
    except TypeError as exc:
        raise DensityMatrixError(
            "Les états et probabilités doivent être des séquences."
        ) from exc

    if (
        len(state_items) == 0
        or len(state_items) != len(probability_items)
    ):
        raise DensityMatrixError(
            "Il faut autant d'états que de probabilités."
        )

    weights = np.array(
        [
            _validate_real_scalar(p, "Une probabilité")
            for p in probability_items
        ],
        dtype=np.float64,
    )

    if np.any(weights < 0.0):
        raise DensityMatrixError(
            "Les probabilités ne peuvent pas être négatives."
        )

    if not np.isclose(
        np.sum(weights),
        1.0,
        atol=tolerance,
        rtol=0.0,
    ):
        raise DensityMatrixError(
            "La somme des probabilités doit être égale à 1."
        )

    vectors = [
        _as_complex_vector(state)
        for state in state_items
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
        norm = _stable_vector_norm(vector)

        if not np.isclose(
            norm,
            1.0,
            atol=tolerance,
            rtol=0.0,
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
    """
    Retourne les valeurs propres réelles ordonnées.

    Les petites valeurs négatives compatibles avec la tolérance
    sont ramenées à zéro dans le résultat retourné.
    La matrice originale n'est pas modifiée.
    """
    tolerance = _validate_tolerance(tolerance)

    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    try:
        values = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise DensityMatrixError(
            "Le calcul des valeurs propres a échoué."
        ) from exc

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

    Les très petites valeurs négatives dues aux arrondis
    sont ramenées à zéro.
    """
    tolerance = _validate_tolerance(tolerance)

    result = 1.0 - purity(
        density_matrix,
        tolerance,
    )

    if result < -tolerance:
        raise DensityMatrixError(
            "L'entropie linéaire calculée est hors du domaine physique."
        )

    return float(max(result, 0.0))


def von_neumann_entropy(
    density_matrix: NDArray,
    logarithm_base: float = 2.0,
    tolerance: float = 1e-10,
) -> float:
    """
    Entropie de von Neumann :

        S(rho) = -Tr(rho log(rho))

    Base 2 : bits.
    Base e : nats.
    """
    tolerance = _validate_tolerance(tolerance)
    base = _validate_real_scalar(
        logarithm_base,
        "La base logarithmique",
    )

    if base <= 0.0 or base == 1.0:
        raise DensityMatrixError(
            "La base logarithmique doit être positive "
            "et différente de 1."
        )

    values = eigenvalues(
        density_matrix,
        tolerance,
    )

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

    difference = 0.5 * (a - b)

    try:
        singular_values = np.linalg.svd(
            difference,
            compute_uv=False,
        )
    except np.linalg.LinAlgError as exc:
        raise DensityMatrixError(
            "Le calcul de la distance de trace a échoué."
        ) from exc

    result = float(np.sum(singular_values))

    if result > 1.0 + tolerance:
        raise DensityMatrixError(
            "La distance de trace calculée dépasse sa borne physique."
        )

    return float(np.clip(result, 0.0, 1.0))


def hilbert_schmidt_distance(
    rho_a: NDArray,
    rho_b: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Distance de Hilbert-Schmidt :

        D_HS(rho, sigma) = ||rho - sigma||_F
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
    Fidélité au sens de la fidélité au carré :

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

    try:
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

    except np.linalg.LinAlgError as exc:
        raise DensityMatrixError(
            "Le calcul de la fidélité a échoué."
        ) from exc

    scale = max(
        1.0,
        float(np.linalg.norm(intermediate, ord="fro")),
    )

    numerical_tolerance = tolerance * scale

    if float(np.min(values)) < -numerical_tolerance:
        raise DensityMatrixError(
            "L'opérateur intermédiaire de fidélité "
            "présente une valeur propre négative significative."
        )

    values = np.maximum(values, 0.0)

    result = float(
        np.sum(np.sqrt(values)) ** 2
    )

    if result < -tolerance or result > 1.0 + tolerance:
        raise DensityMatrixError(
            "La fidélité calculée est hors de l'intervalle physique [0, 1]."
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
        rtol=0.0,
    )

    # Probabilité nulle.
    mixture_with_zero_weight = mixture_of_states(
        (zero, one),
        (1.0, 0.0),
    )

    assert np.allclose(
        mixture_with_zero_weight,
        rho_zero,
        atol=tolerance,
        rtol=0.0,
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
        hilbert_schmidt_distance(rho_zero, rho_one),
        np.sqrt(2.0),
        atol=tolerance,
    )

    # Fidélité entre états orthogonaux et identiques.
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

    # Fidélité entre deux états purs non orthogonaux.
    expected_fidelity = abs(np.vdot(zero, plus)) ** 2

    assert np.isclose(
        fidelity(rho_zero, rho_plus),
        expected_fidelity,
        atol=tolerance,
    )

    # États identiques : distances nulles.
    assert np.isclose(
        trace_distance(rho_plus, rho_plus),
        0.0,
        atol=tolerance,
    )

    assert np.isclose(
        hilbert_schmidt_distance(rho_plus, rho_plus),
        0.0,
        atol=tolerance,
    )

    # Normalisation explicite.
    normalized = normalize_state_vector(
        np.array([2.0, 0.0])
    )

    assert np.isclose(
        np.linalg.norm(normalized),
        1.0,
        atol=tolerance,
    )

    # Invariance de l'entropie sous transformation unitaire.
    unitary = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    transformed = unitary @ rho_mixed @ unitary.conj().T

    assert np.isclose(
        von_neumann_entropy(transformed),
        von_neumann_entropy(rho_mixed),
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

    # Rejet d'une trace incorrecte.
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

    # Rejet d'une tolérance booléenne.
    try:
        _validate_tolerance(True)
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une tolérance booléenne aurait dû être rejetée."
        )

    # Rejet d'une probabilité complexe.
    try:
        mixture_of_states(
            (zero, one),
            (0.5 + 0.1j, 0.5),
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une probabilité complexe aurait dû être rejetée."
        )

    # Rejet de dimensions incompatibles.
    try:
        trace_distance(
            rho_zero,
            maximally_mixed_state(3),
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Des dimensions incompatibles auraient dû être rejetées."
        )

    # Une base logarithmique strictement positive et proche de 1
    # reste mathématiquement valide.
    near_one_base = 1.000001

    assert np.isfinite(
        von_neumann_entropy(
            rho_mixed,
            logarithm_base=near_one_base,
        )
    )

    # Rejet de la base logarithmique égale à 1.
    try:
        von_neumann_entropy(
            rho_mixed,
            logarithm_base=1.0,
        )
    except DensityMatrixError:
        pass
    else:
        raise AssertionError(
            "Une base logarithmique égale à 1 aurait dû être rejetée."
        )


if __name__ == "__main__":
    run_self_tests()
    print("density_matrix.py: all self-tests passed.")
