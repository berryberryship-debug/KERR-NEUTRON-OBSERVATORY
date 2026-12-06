"""
decoherence.py

Modèles élémentaires de décohérence pour systèmes quantiques finis.

Canaux implémentés :
- déphasage pur (phase damping) ;
- amortissement d'amplitude ;
- dépolarisation.

Convention générale :
    E(rho) = sum_k K_k rho K_k†

Condition de préservation de la trace :
    sum_k K_k† K_k = I

Déphasage pur :
- les populations sont préservées ;
- les cohérences hors diagonale sont multipliées par (1-p).

Amortissement d'amplitude :
- |1> est l'état excité ;
- |0> est l'état fondamental.

Dépolarisation :
    E(rho) = (1-p)rho
             + p/3 (X rho X + Y rho Y + Z rho Z)

Avec cette convention, le canal envoie tout qubit vers I/2
pour p=3/4, et non pour p=1.

Les probabilités sont des paramètres de canal. Elles ne
définissent pas directement un temps de décohérence.

Ce module ne modélise pas :
- un environnement microscopique explicite ;
- une équation maîtresse de Lindblad ;
- une interaction gravitationnelle ;
- une propagation en espace-temps courbe ;
- une calibration expérimentale.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]


class DecoherenceError(ValueError):
    """Erreur de validation d'un modèle de décohérence."""


def _finite_real(value: float, name: str) -> float:
    """Convertit une valeur en réel fini."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecoherenceError(
            f"{name} doit être une valeur réelle."
        ) from exc

    if not np.isfinite(result):
        raise DecoherenceError(
            f"{name} doit être fini."
        )

    return result


def _validate_probability(
    probability: float,
    name: str = "probability",
) -> float:
    """Valide une probabilité appartenant à [0, 1]."""
    probability = _finite_real(probability, name)

    if not 0.0 <= probability <= 1.0:
        raise DecoherenceError(
            f"{name} doit appartenir à [0, 1]."
        )

    return probability


def _validate_tolerance(tolerance: float) -> float:
    """Valide une tolérance numérique strictement positive."""
    tolerance = _finite_real(tolerance, "tolerance")

    if tolerance <= 0.0:
        raise DecoherenceError(
            "tolerance doit être strictement positive."
        )

    return tolerance


def _as_matrix(
    matrix: NDArray,
    name: str = "density_matrix",
) -> ComplexMatrix:
    """Convertit une entrée en matrice complexe carrée et finie."""
    try:
        result = np.asarray(matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecoherenceError(
            f"{name} doit contenir des valeurs numériques."
        ) from exc

    if result.ndim != 2:
        raise DecoherenceError(
            f"{name} doit être bidimensionnelle."
        )

    if result.shape[0] != result.shape[1]:
        raise DecoherenceError(
            f"{name} doit être carrée."
        )

    if result.shape[0] == 0:
        raise DecoherenceError(
            f"{name} ne peut pas être vide."
        )

    if not np.all(np.isfinite(result)):
        raise DecoherenceError(
            f"{name} contient des valeurs non finies."
        )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def validate_density_matrix(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Valide une matrice de densité.

    Conditions :
    - matrice carrée ;
    - hermiticité ;
    - trace égale à 1 ;
    - positivité semi-définie.

    Une symétrisation corrige uniquement les écarts numériques
    compatibles avec la tolérance fournie.
    """
    tolerance = _validate_tolerance(tolerance)
    rho = _as_matrix(density_matrix)

    if not np.allclose(
        rho,
        rho.conj().T,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DecoherenceError(
            "La matrice de densité doit être hermitienne."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if not np.isclose(
        trace,
        1.0,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DecoherenceError(
            "La trace doit être égale à 1."
        )

    eigenvalues = np.linalg.eigvalsh(rho)

    if float(np.min(eigenvalues)) < -tolerance:
        raise DecoherenceError(
            "La matrice de densité doit être "
            "positive semi-définie."
        )

    return rho


def _validate_kraus_operators(
    kraus_operators: tuple[NDArray, ...],
    dimension: int,
    tolerance: float,
) -> tuple[ComplexMatrix, ...]:
    """Valide les opérateurs de Kraus et leur complétude."""
    try:
        operators_input = tuple(kraus_operators)
    except TypeError as exc:
        raise DecoherenceError(
            "Les opérateurs de Kraus doivent être itérables."
        ) from exc

    if not operators_input:
        raise DecoherenceError(
            "Au moins un opérateur de Kraus est requis."
        )

    operators: list[ComplexMatrix] = []

    completeness = np.zeros(
        (dimension, dimension),
        dtype=np.complex128,
    )

    for index, operator in enumerate(operators_input):
        k = _as_matrix(
            operator,
            f"kraus_operators[{index}]",
        )

        if k.shape != (dimension, dimension):
            raise DecoherenceError(
                "Tous les opérateurs de Kraus doivent avoir "
                "la dimension de la matrice de densité."
            )

        operators.append(k)
        completeness += k.conj().T @ k

    identity = np.eye(
        dimension,
        dtype=np.complex128,
    )

    if not np.allclose(
        completeness,
        identity,
        atol=tolerance,
        rtol=tolerance,
    ):
        raise DecoherenceError(
            "Les opérateurs ne satisfont pas la condition "
            "de préservation de la trace."
        )

    return tuple(operators)


def apply_kraus_channel(
    density_matrix: NDArray,
    kraus_operators: tuple[NDArray, ...],
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Applique un canal de Kraus complètement positif
    et préservant la trace.
    """
    tolerance = _validate_tolerance(tolerance)

    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    operators = _validate_kraus_operators(
        kraus_operators,
        rho.shape[0],
        tolerance,
    )

    result = np.zeros_like(rho)

    for operator in operators:
        result += operator @ rho @ operator.conj().T

    result = 0.5 * (result + result.conj().T)

    if not np.isclose(
        np.trace(result),
        1.0,
        atol=10.0 * tolerance,
        rtol=10.0 * tolerance,
    ):
        raise DecoherenceError(
            "Le canal n'a pas préservé la trace."
        )

    eigenvalues = np.linalg.eigvalsh(result)

    if float(np.min(eigenvalues)) < -10.0 * tolerance:
        raise DecoherenceError(
            "Le résultat n'est pas positif semi-défini."
        )

    return result


def phase_damping_operators(
    probability: float,
) -> tuple[ComplexMatrix, ...]:
    """
    Opérateurs du canal de déphasage pur d'un qubit.

    Les populations sont préservées.
    Les cohérences hors diagonale sont multipliées par (1-p).
    """
    p = _validate_probability(probability)

    k0 = np.sqrt(1.0 - p) * np.eye(
        2,
        dtype=np.complex128,
    )

    k1 = np.sqrt(p) * np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    k2 = np.sqrt(p) * np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.complex128,
    )

    return k0, k1, k2


def amplitude_damping_operators(
    probability: float,
) -> tuple[ComplexMatrix, ...]:
    """
    Opérateurs d'amortissement d'amplitude d'un qubit.

    |1> est l'état excité.
    |0> est l'état fondamental.

    probability=1 conduit à l'état fondamental.
    """
    gamma = _validate_probability(
        probability,
        "gamma",
    )

    k0 = np.array(
        [
            [1.0, 0.0],
            [0.0, np.sqrt(1.0 - gamma)],
        ],
        dtype=np.complex128,
    )

    k1 = np.array(
        [
            [0.0, np.sqrt(gamma)],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    return k0, k1


def depolarizing_operators(
    probability: float,
) -> tuple[ComplexMatrix, ...]:
    """
    Opérateurs du canal de dépolarisation d'un qubit.

    E(rho) = (1-p)rho
             + p/3 (X rho X + Y rho Y + Z rho Z)

    Le mélange maximal I/2 est atteint pour p=3/4.

    À p=1, le canal reste complètement positif et préserve
    la trace, mais ne produit pas I/2 pour tout état.
    """
    p = _validate_probability(probability)

    identity = np.eye(
        2,
        dtype=np.complex128,
    )

    sigma_x = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.complex128,
    )

    sigma_y = np.array(
        [
            [0.0, -1j],
            [1j, 0.0],
        ],
        dtype=np.complex128,
    )

    sigma_z = np.array(
        [
            [1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=np.complex128,
    )

    return (
        np.sqrt(1.0 - p) * identity,
        np.sqrt(p / 3.0) * sigma_x,
        np.sqrt(p / 3.0) * sigma_y,
        np.sqrt(p / 3.0) * sigma_z,
    )


def apply_dephasing(
    density_matrix: NDArray,
    probability: float,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Applique un déphasage pur à un qubit."""
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    if rho.shape != (2, 2):
        raise DecoherenceError(
            "Le déphasage pur implémenté ici exige un qubit."
        )

    operators = phase_damping_operators(probability)

    return apply_kraus_channel(
        rho,
        operators,
        tolerance,
    )


def apply_amplitude_damping(
    density_matrix: NDArray,
    probability: float,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Applique l'amortissement d'amplitude à un qubit."""
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    if rho.shape != (2, 2):
        raise DecoherenceError(
            "L'amortissement d'amplitude implémenté ici "
            "exige un qubit."
        )

    operators = amplitude_damping_operators(probability)

    return apply_kraus_channel(
        rho,
        operators,
        tolerance,
    )


def apply_depolarizing(
    density_matrix: NDArray,
    probability: float,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Applique la dépolarisation à un qubit."""
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    if rho.shape != (2, 2):
        raise DecoherenceError(
            "La dépolarisation implémentée ici exige un qubit."
        )

    operators = depolarizing_operators(probability)

    return apply_kraus_channel(
        rho,
        operators,
        tolerance,
    )


def purity(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Calcule la pureté :

        P(rho) = Tr(rho²)

    Pour une matrice de densité valide de dimension d :

        1/d <= P <= 1
    """
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    value = float(np.trace(rho @ rho).real)

    return value


def coherence_norm(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> float:
    """
    Calcule la norme de Frobenius des éléments hors diagonale.

    Cette quantité dépend de la base choisie. Elle ne constitue
    pas une mesure universelle de décohérence indépendante
    de la représentation.
    """
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    off_diagonal = rho - np.diag(np.diag(rho))

    return float(np.linalg.norm(off_diagonal, ord="fro"))


def run_self_tests() -> None:
    """Tests internes déterministes du module."""
    tolerance = 1e-10

    # ---------------------------------------------------------
    # État pur |+>.
    # ---------------------------------------------------------

    plus_state = np.array(
        [1.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    rho_plus = np.outer(
        plus_state,
        plus_state.conj(),
    )

    # Déphasage nul : état inchangé.
    dephasing_zero = apply_dephasing(
        rho_plus,
        0.0,
    )

    assert np.allclose(
        dephasing_zero,
        rho_plus,
        atol=tolerance,
    )

    # Déphasage maximal : cohérences annulées.
    dephasing_full = apply_dephasing(
        rho_plus,
        1.0,
    )

    expected_dephasing = np.array(
        [
            [0.5, 0.0],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    assert np.allclose(
        dephasing_full,
        expected_dephasing,
        atol=tolerance,
    )

    # ---------------------------------------------------------
    # Amortissement d'amplitude.
    # ---------------------------------------------------------

    excited_state = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.complex128,
    )

    damped = apply_amplitude_damping(
        excited_state,
        1.0,
    )

    ground_state = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    assert np.allclose(
        damped,
        ground_state,
        atol=tolerance,
    )

    # Amortissement nul : état inchangé.
    undamped = apply_amplitude_damping(
        rho_plus,
        0.0,
    )

    assert np.allclose(
        undamped,
        rho_plus,
        atol=tolerance,
    )

    # ---------------------------------------------------------
    # Dépolarisation.
    # ---------------------------------------------------------

    # Pour la convention retenue, p=3/4 donne I/2.
    depolarized = apply_depolarizing(
        excited_state,
        0.75,
    )

    maximally_mixed = 0.5 * np.eye(
        2,
        dtype=np.complex128,
    )

    assert np.allclose(
        depolarized,
        maximally_mixed,
        atol=tolerance,
    )

    # À p=1, l'état |1> devient diag(2/3, 1/3).
    depolarized_full_parameter = apply_depolarizing(
        excited_state,
        1.0,
    )

    expected_p_one = np.array(
        [
            [2.0 / 3.0, 0.0],
            [0.0, 1.0 / 3.0],
        ],
        dtype=np.complex128,
    )

    assert np.allclose(
        depolarized_full_parameter,
        expected_p_one,
        atol=tolerance,
    )

    # ---------------------------------------------------------
    # Préservation de la trace et positivité.
    # ---------------------------------------------------------

    for result in (
        dephasing_full,
        damped,
        depolarized,
        depolarized_full_parameter,
    ):
        assert np.isclose(
            np.trace(result),
            1.0,
            atol=tolerance,
        )

        assert float(
            np.min(np.linalg.eigvalsh(result))
        ) >= -tolerance

    # ---------------------------------------------------------
    # Pureté et cohérence.
    # ---------------------------------------------------------

    assert purity(dephasing_full) < purity(rho_plus)
    assert purity(depolarized) < purity(rho_plus)

    assert coherence_norm(
        dephasing_full
    ) < coherence_norm(rho_plus)

    # ---------------------------------------------------------
    # Complétude des opérateurs de Kraus.
    # ---------------------------------------------------------

    for operators in (
        phase_damping_operators(0.37),
        amplitude_damping_operators(0.37),
        depolarizing_operators(0.37),
    ):
        completeness = sum(
            (
                operator.conj().T @ operator
                for operator in operators
            ),
            np.zeros(
                (2, 2),
                dtype=np.complex128,
            ),
        )

        assert np.allclose(
            completeness,
            np.eye(2),
            atol=tolerance,
        )

    # ---------------------------------------------------------
    # Rejet d'une probabilité invalide.
    # ---------------------------------------------------------

    try:
        apply_dephasing(
            rho_plus,
            1.5,
        )
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Une probabilité hors de [0, 1] aurait dû être rejetée."
        )

    # ---------------------------------------------------------
    # Rejet d'une matrice non normalisée.
    # ---------------------------------------------------------

    try:
        validate_density_matrix(
            np.eye(
                2,
                dtype=np.complex128,
            )
        )
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Une matrice de trace incorrecte aurait dû être rejetée."
        )

    # ---------------------------------------------------------
    # Rejet d'une matrice non positive.
    # ---------------------------------------------------------

    invalid_density = np.array(
        [
            [1.2, 0.0],
            [0.0, -0.2],
        ],
        dtype=np.complex128,
    )

    try:
        validate_density_matrix(invalid_density)
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Une matrice non positive aurait dû être rejetée."
        )

    print("decoherence.py : tous les auto-tests sont réussis.")


if __name__ == "__main__":
    run_self_tests()
