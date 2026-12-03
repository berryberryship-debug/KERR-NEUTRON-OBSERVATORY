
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
- les populations dans la base computationnelle sont préservées ;
- les cohérences hors diagonale sont multipliées par (1-p).

Amortissement d'amplitude :
- |1> est l'état excité ;
- |0> est l'état fondamental.

Dépolarisation :

    E(rho) = (1-p)rho
             + p/3 (X rho X + Y rho Y + Z rho Z)

À p=1, un qubit est envoyé vers I/2.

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

from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]


class DecoherenceError(ValueError):
    """Erreur de validation d'un modèle de décohérence."""


def _finite_real(value: float, name: str) -> float:
    """Valide un scalaire réel fini."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise DecoherenceError(
            f"{name} doit être une valeur réelle scalaire."
        )

    result = float(value)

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
    """Convertit et valide une matrice complexe finie."""
    try:
        result = np.asarray(
            matrix,
            dtype=np.complex128,
        )
    except (TypeError, ValueError) as exc:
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
    - trace réelle égale à 1 ;
    - positivité semi-définie à la tolérance numérique près.

    Une symétrisation corrige uniquement les écarts numériques
    compatibles avec la tolérance fournie.
    """
    tolerance = _validate_tolerance(tolerance)

    rho = _as_matrix(density_matrix)

    hermiticity_error = float(
        np.linalg.norm(
            rho - rho.conj().T,
            ord="fro",
        )
    )

    if hermiticity_error > tolerance:
        raise DecoherenceError(
            "La matrice de densité doit être hermitienne : "
            f"erreur={hermiticity_error:.3e}."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if (
        abs(trace.imag) > tolerance
        or not np.isclose(
            trace.real,
            1.0,
            atol=tolerance,
            rtol=tolerance,
        )
    ):
        raise DecoherenceError(
            "La trace doit être réelle et égale à 1."
        )

    eigenvalues = np.linalg.eigvalsh(rho)

    minimum_eigenvalue = float(np.min(eigenvalues))

    if minimum_eigenvalue < -tolerance:
        raise DecoherenceError(
            "La matrice de densité doit être positive "
            "semi-définie : "
            f"valeur propre minimale={minimum_eigenvalue:.3e}."
        )

    return np.array(
        rho,
        dtype=np.complex128,
        copy=True,
    )


def _validate_kraus_operators(
    kraus_operators: Sequence[NDArray],
    dimension: int,
    tolerance: float,
) -> tuple[ComplexMatrix, ...]:
    """Valide les opérateurs de Kraus et leur complétude."""
    tolerance = _validate_tolerance(tolerance)

    if (
        isinstance(dimension, (bool, np.bool_))
        or not isinstance(dimension, (int, np.integer))
        or dimension < 1
    ):
        raise DecoherenceError(
            "dimension doit être un entier strictement positif."
        )

    try:
        inputs = tuple(kraus_operators)
    except TypeError as exc:
        raise DecoherenceError(
            "kraus_operators doit être une séquence."
        ) from exc

    if not inputs:
        raise DecoherenceError(
            "Au moins un opérateur de Kraus est requis."
        )

    operators: list[ComplexMatrix] = []

    completeness = np.zeros(
        (dimension, dimension),
        dtype=np.complex128,
    )

    for index, operator in enumerate(inputs):
        k = _as_matrix(
            operator,
            f"kraus_operators[{index}]",
        )

        if k.shape != (dimension, dimension):
            raise DecoherenceError(
                f"L'opérateur de Kraus {index} doit avoir "
                f"la dimension {(dimension, dimension)}."
            )

        operators.append(k)
        completeness += k.conj().T @ k

    identity = np.eye(
        dimension,
        dtype=np.complex128,
    )

    completeness_error = float(
        np.linalg.norm(
            completeness - identity,
            ord="fro",
        )
    )

    if completeness_error > tolerance:
        raise DecoherenceError(
            "Les opérateurs ne satisfont pas la condition "
            "de préservation de la trace : "
            f"erreur={completeness_error:.3e}."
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

    trace = np.trace(result)

    if (
        abs(trace.imag) > 10.0 * tolerance
        or not np.isclose(
            trace.real,
            1.0,
            atol=10.0 * tolerance,
            rtol=10.0 * tolerance,
        )
    ):
        raise DecoherenceError(
            "Le canal n'a pas préservé la trace."
        )

    eigenvalues = np.linalg.eigvalsh(result)

    if float(np.min(eigenvalues)) < -10.0 * tolerance:
        raise DecoherenceError(
            "Le résultat n'est pas positif semi-défini."
        )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def phase_damping_operators(
    probability: float,
) -> tuple[ComplexMatrix, ...]:
    """
    Opérateurs du canal de déphasage pur d'un qubit.

    Les populations sont préservées.

    Les cohérences hors diagonale sont multipliées par :

        (1 - probability)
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

    À p=1, le résultat est I/2 pour tout état de qubit.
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
    tolerance = _validate_tolerance(tolerance)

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
    tolerance = _validate_tolerance(tolerance)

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
    tolerance = _validate_tolerance(tolerance)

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

    Pour une matrice de densité de dimension d :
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

    return float(
        np.linalg.norm(
            off_diagonal,
            ord="fro",
        )
    )


def run_self_tests() -> None:
    """Tests internes déterministes du module."""
    tolerance = 1e-10

    # État pur |+>.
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

    # Les populations sont préservées pour plusieurs valeurs de p.
    for probability in (0.0, 0.25, 0.5, 0.9, 1.0):
        result = apply_dephasing(
            rho_plus,
            probability,
        )

        assert np.allclose(
            np.diag(result),
            np.diag(rho_plus),
            atol=tolerance,
        )

        assert np.allclose(
            result[0, 1],
            (1.0 - probability) * rho_plus[0, 1],
            atol=tolerance,
        )

    # Amortissement complet : |1> devient |0>.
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

    # Amortissement partiel : population excitée multipliée par 1-gamma.
    gamma = 0.4

    partial_damping = apply_amplitude_damping(
        rho_plus,
        gamma,
    )

    assert np.isclose(
        partial_damping[1, 1],
        0.5 * (1.0 - gamma),
        atol=tolerance,
    )

    assert np.isclose(
        partial_damping[0, 0],
        0.5 + 0.5 * gamma,
        atol=tolerance,
    )

    # Dépolarisation complète : I/2.
    depolarized = apply_depolarizing(
        excited_state,
        1.0,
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

    # Dépolarisation nulle : état inchangé.
    assert np.allclose(
        apply_depolarizing(rho_plus, 0.0),
        rho_plus,
        atol=tolerance,
    )

    # Vérification de la contraction des cohérences sous dépolarisation.
    p = 0.3

    depolarized_plus = apply_depolarizing(
        rho_plus,
        p,
    )

    assert np.allclose(
        depolarized_plus[0, 1],
        (1.0 - 4.0 * p / 3.0) * rho_plus[0, 1],
        atol=tolerance,
    )

    # Préservation de la trace et de la positivité.
    for result in (
        dephasing_full,
        damped,
        depolarized,
        partial_damping,
    ):
        assert np.isclose(
            np.trace(result),
            1.0,
            atol=tolerance,
        )

        assert float(
            np.min(np.linalg.eigvalsh(result))
        ) >= -tolerance

    # Pureté : déphasage maximal de |+> produit I/2.
    assert np.isclose(
        purity(dephasing_full),
        0.5,
        atol=tolerance,
    )

    assert np.isclose(
        purity(rho_plus),
        1.0,
        atol=tolerance,
    )

    # Norme des cohérences : déphasage maximal les annule.
    assert coherence_norm(dephasing_full) < tolerance

    # Vérification de la complétude des opérateurs.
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

    # Rejet d'une probabilité invalide.
    try:
        apply_dephasing(rho_plus, 1.5)
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Une probabilité hors de [0, 1] aurait dû être rejetée."
        )

    # Rejet d'une matrice non normalisée.
    try:
        validate_density_matrix(
            np.eye(2, dtype=np.complex128)
        )
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Une matrice de trace incorrecte aurait dû être rejetée."
        )

    # Rejet d'une matrice de densité non positive.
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

    # Rejet des booléens comme probabilités.
    try:
        apply_dephasing(rho_plus, True)
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Un booléen aurait dû être rejeté comme probabilité."
        )

    # Rejet d'une complétude incorrecte.
    try:
        apply_kraus_channel(
            rho_plus,
            (
                2.0 * np.eye(2, dtype=np.complex128),
            ),
        )
    except DecoherenceError:
        pass
    else:
        raise AssertionError(
            "Des opérateurs non préservant la trace auraient dû être rejetés."
        )


if __name__ == "__main__":
    run_self_tests()
    print("decoherence.py: all self-tests passed.")
