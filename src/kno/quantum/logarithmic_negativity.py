
"""
logarithmic_negativity.py

Calcul de la négativité et de la négativité logarithmique
pour des systèmes quantiques bipartites.

Pour une matrice de densité rho_AB :

1. Transposition partielle sur B :
       rho_AB^(T_B)

2. Négativité :
       N(rho) = (||rho^(T_B)||_1 - 1) / 2

3. Négativité logarithmique :
       E_N(rho) = log_2(||rho^(T_B)||_1)

La norme ||.||_1 est la norme de trace.

Interprétation :
- E_N = 0 indique une transposition partielle positive ;
- E_N > 0 indique une transposition partielle non positive ;
- une valeur positive certifie l'intrication.

Pour les systèmes de dimension 2 x 2 et 2 x 3,
la positivité de la transposition partielle est une condition
nécessaire et suffisante de séparabilité.

Pour les dimensions supérieures, une transposition partielle
positive ne garantit pas la séparabilité.

Conventions :
- ordre tensoriel A ⊗ B ;
- base de calcul fournie par l'appelant ;
- logarithme en base 2 par défaut.

Ce module ne calcule pas :
- l'entanglement of formation ;
- la concurrence ;
- la distillation d'intrication ;
- une dynamique gravitationnelle ;
- une capacité de communication quantique.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]


class LogarithmicNegativityError(ValueError):
    """Erreur de validation ou de calcul de négativité."""


def _validate_tolerance(tolerance: float) -> float:
    """Valide une tolérance réelle, finie et strictement positive."""
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance,
        Real,
    ):
        raise LogarithmicNegativityError(
            "La tolérance doit être un nombre réel positif."
        )

    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LogarithmicNegativityError(
            "La tolérance doit être convertible en nombre réel."
        ) from exc

    if not np.isfinite(value) or value <= 0.0:
        raise LogarithmicNegativityError(
            "La tolérance doit être finie et positive."
        )

    return value


def _validate_dimensions(
    dimensions: tuple[int, int],
) -> tuple[int, int]:
    """Valide les dimensions du produit tensoriel A ⊗ B."""
    if not isinstance(dimensions, tuple) or len(dimensions) != 2:
        raise LogarithmicNegativityError(
            "dimensions doit être un tuple (dimension_A, dimension_B)."
        )

    dim_a, dim_b = dimensions

    for dimension in (dim_a, dim_b):
        if (
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or dimension < 2
        ):
            raise LogarithmicNegativityError(
                "Les dimensions doivent être des entiers positifs."
            )

    return int(dim_a), int(dim_b)


def _as_numeric_matrix(matrix: NDArray) -> ComplexMatrix:
    """
    Convertit une entrée en matrice complexe finie.

    Les matrices rectangulaires sont autorisées ici.
    """
    try:
        result = np.asarray(
            matrix,
            dtype=np.complex128,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise LogarithmicNegativityError(
            "La matrice doit contenir des valeurs numériques."
        ) from exc

    if result.ndim != 2:
        raise LogarithmicNegativityError(
            "L'entrée doit être une matrice bidimensionnelle."
        )

    if result.shape[0] == 0 or result.shape[1] == 0:
        raise LogarithmicNegativityError(
            "La matrice ne peut pas être vide."
        )

    if not np.all(np.isfinite(result)):
        raise LogarithmicNegativityError(
            "La matrice contient des valeurs non finies."
        )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def _as_matrix(matrix: NDArray) -> ComplexMatrix:
    """Convertit une entrée en matrice carrée complexe finie."""
    result = _as_numeric_matrix(matrix)

    if result.shape[0] != result.shape[1]:
        raise LogarithmicNegativityError(
            "La matrice doit être carrée."
        )

    return result


def validate_density_matrix(
    density_matrix: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Valide une matrice de densité normalisée et positive.

    Les comparaisons utilisent une tolérance absolue.
    Les petites valeurs propres négatives comprises dans la
    tolérance sont acceptées comme erreurs d'arrondi.
    """
    tolerance = _validate_tolerance(tolerance)

    rho = _as_matrix(density_matrix)

    hermiticity_error = float(
        np.linalg.norm(
            rho - rho.conj().T,
            ord="fro",
        )
    )

    if not np.isfinite(hermiticity_error):
        raise LogarithmicNegativityError(
            "L'erreur d'hermiticité dépasse la plage numérique."
        )

    if hermiticity_error > tolerance:
        raise LogarithmicNegativityError(
            "La matrice de densité doit être hermitienne."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if (
        abs(trace.imag) > tolerance
        or abs(trace.real - 1.0) > tolerance
    ):
        raise LogarithmicNegativityError(
            "La trace doit être égale à 1."
        )

    try:
        eigenvalues = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise LogarithmicNegativityError(
            "La diagonalisation de la matrice de densité a échoué."
        ) from exc

    if float(np.min(eigenvalues)) < -tolerance:
        raise LogarithmicNegativityError(
            "La matrice doit être positive semi-définie."
        )

    return np.array(
        rho,
        dtype=np.complex128,
        copy=True,
    )


def validate_bipartite_density_matrix(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Valide la dimension d'un état bipartite A ⊗ B."""
    dim_a, dim_b = _validate_dimensions(dimensions)

    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    expected_dimension = dim_a * dim_b

    if rho.shape != (
        expected_dimension,
        expected_dimension,
    ):
        raise LogarithmicNegativityError(
            "La dimension de la matrice ne correspond pas "
            "au produit tensoriel A ⊗ B."
        )

    return rho


def _validate_partial_transpose_input(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    tolerance: float,
) -> ComplexMatrix:
    """Valide un opérateur hermitien normalisé sans imposer sa positivité."""
    tolerance = _validate_tolerance(tolerance)
    dim_a, dim_b = _validate_dimensions(dimensions)
    rho = _as_matrix(density_matrix)

    expected = dim_a * dim_b
    if rho.shape != (expected, expected):
        raise LogarithmicNegativityError(
            "La dimension de la matrice ne correspond pas au produit tensoriel A ⊗ B."
        )

    if not np.allclose(rho, rho.conj().T, atol=tolerance, rtol=0.0):
        raise LogarithmicNegativityError(
            "L'opérateur doit être hermitien."
        )

    rho = 0.5 * (rho + rho.conj().T)
    trace = np.trace(rho)
    if (
        abs(float(trace.imag)) > tolerance
        or not np.isclose(float(trace.real), 1.0, atol=tolerance, rtol=0.0)
    ):
        raise LogarithmicNegativityError(
            "La trace de l'opérateur doit être égale à 1."
        )

    return np.array(rho, dtype=np.complex128, copy=True)


def partial_transpose(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    subsystem: str = "B",
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Effectue la transposition partielle d'un sous-système.

    Pour A ⊗ B, les indices sont organisés comme suit :

        rho[i_A, i_B, j_A, j_B]

    Transposition partielle sur A :

        rho_PT[i_A, i_B, j_A, j_B]
        = rho[j_A, i_B, i_A, j_B]

    Transposition partielle sur B :

        rho_PT[i_A, i_B, j_A, j_B]
        = rho[i_A, j_B, j_A, i_B]

    Cette opération est un diagnostic mathématique.
    Elle n'est pas nécessairement un canal quantique
    physiquement réalisable.
    """
    if subsystem not in ("A", "B"):
        raise LogarithmicNegativityError(
            "subsystem doit être 'A' ou 'B'."
        )

    dim_a, dim_b = _validate_dimensions(dimensions)

    rho = _validate_partial_transpose_input(
        density_matrix,
        (dim_a, dim_b),
        tolerance,
    )

    tensor = rho.reshape(
        dim_a,
        dim_b,
        dim_a,
        dim_b,
    )

    if subsystem == "A":
        transposed = tensor.transpose(
            2,
            1,
            0,
            3,
        )
    else:
        transposed = tensor.transpose(
            0,
            3,
            2,
            1,
        )

    result = transposed.reshape(
        dim_a * dim_b,
        dim_a * dim_b,
    )

    return np.array(
        result,
        dtype=np.complex128,
        copy=True,
    )


def trace_norm(
    matrix: NDArray,
) -> float:
    """
    Calcule la norme de trace par somme des valeurs singulières.

    Accepte les matrices carrées et rectangulaires.
    """
    value = _as_numeric_matrix(matrix)

    try:
        singular_values = np.linalg.svd(
            value,
            compute_uv=False,
        )
    except np.linalg.LinAlgError as exc:
        raise LogarithmicNegativityError(
            "Le calcul des valeurs singulières a échoué."
        ) from exc

    result = float(
        np.sum(singular_values)
    )

    if not np.isfinite(result):
        raise LogarithmicNegativityError(
            "La norme de trace dépasse la plage numérique."
        )

    return result


def negativity(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    subsystem: str = "B",
    tolerance: float = 1e-10,
) -> float:
    """
    Calcule la négativité :

        N = (||rho^(T_B)||_1 - 1) / 2

    Les petites valeurs négatives dues aux erreurs numériques
    sont ramenées à zéro.
    """
    tolerance = _validate_tolerance(tolerance)

    rho_pt = partial_transpose(
        density_matrix,
        dimensions,
        subsystem,
        tolerance,
    )

    norm = trace_norm(rho_pt)

    result = 0.5 * (norm - 1.0)

    if result < -10.0 * tolerance:
        raise LogarithmicNegativityError(
            "La norme de trace calculée est incompatible "
            "avec une matrice de densité normalisée."
        )

    return float(
        max(0.0, result)
    )


def _validate_logarithm_base(
    logarithm_base: float,
) -> float:
    """Valide une base logarithmique strictement positive et différente de 1."""
    if isinstance(logarithm_base, (bool, np.bool_)) or not isinstance(
        logarithm_base,
        Real,
    ):
        raise LogarithmicNegativityError(
            "La base logarithmique doit être un nombre réel."
        )

    try:
        base = float(logarithm_base)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LogarithmicNegativityError(
            "La base logarithmique doit être numérique."
        ) from exc

    if (
        not np.isfinite(base)
        or base <= 0.0
        or base == 1.0
    ):
        raise LogarithmicNegativityError(
            "La base logarithmique doit être positive "
            "et différente de 1."
        )

    return base


def logarithmic_negativity(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    subsystem: str = "B",
    logarithm_base: float = 2.0,
    tolerance: float = 1e-10,
) -> float:
    """
    Calcule la négativité logarithmique :

        E_N = log_b(||rho^(T_B)||_1)

    Par défaut, b=2 et le résultat est exprimé en bits.
    """
    base = _validate_logarithm_base(
        logarithm_base
    )

    rho_pt = partial_transpose(
        density_matrix,
        dimensions,
        subsystem,
        tolerance,
    )

    norm = trace_norm(rho_pt)

    if norm <= 0.0:
        raise LogarithmicNegativityError(
            "La norme de trace doit être strictement positive."
        )

    # log1p améliore la précision lorsque la base est proche de 1.
    log_base = float(
        np.log1p(base - 1.0)
    )

    if log_base == 0.0 or not np.isfinite(log_base):
        raise LogarithmicNegativityError(
            "La base logarithmique ne permet pas un calcul stable."
        )

    return float(
        np.log(norm) / log_base
    )


def minimum_partial_transpose_eigenvalue(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    subsystem: str = "B",
    tolerance: float = 1e-10,
) -> float:
    """
    Retourne la plus petite valeur propre de rho^(T_B).

    Une valeur strictement négative, au-delà de la tolérance,
    indique une transposition partielle non positive.
    """
    tolerance = _validate_tolerance(tolerance)

    rho_pt = partial_transpose(
        density_matrix,
        dimensions,
        subsystem,
        tolerance,
    )

    hermiticity_error = float(
        np.linalg.norm(
            rho_pt - rho_pt.conj().T,
            ord="fro",
        )
    )

    if (
        not np.isfinite(hermiticity_error)
        or hermiticity_error > 10.0 * tolerance
    ):
        raise LogarithmicNegativityError(
            "La transposition partielle devrait être hermitienne."
        )

    hermitian_pt = 0.5 * (
        rho_pt + rho_pt.conj().T
    )

    try:
        values = np.linalg.eigvalsh(
            hermitian_pt
        )
    except np.linalg.LinAlgError as exc:
        raise LogarithmicNegativityError(
            "La diagonalisation de la transposition partielle a échoué."
        ) from exc

    return float(
        np.min(values)
    )


def is_ppt(
    density_matrix: NDArray,
    dimensions: tuple[int, int],
    subsystem: str = "B",
    tolerance: float = 1e-10,
) -> bool:
    """
    Indique si la transposition partielle est positive
    à la tolérance numérique spécifiée.

    PPT signifie Positive Partial Transpose.
    """
    tolerance = _validate_tolerance(tolerance)

    minimum = minimum_partial_transpose_eigenvalue(
        density_matrix,
        dimensions,
        subsystem,
        tolerance,
    )

    return bool(
        minimum >= -tolerance
    )


def run_self_tests() -> None:
    """Tests internes déterministes du module."""
    tolerance = 1e-10

    # État produit |00>.
    product_state = np.array(
        [1.0, 0.0, 0.0, 0.0],
        dtype=np.complex128,
    )

    product_rho = np.outer(
        product_state,
        product_state.conj(),
    )

    assert np.isclose(
        negativity(
            product_rho,
            (2, 2),
        ),
        0.0,
        atol=tolerance,
    )

    assert np.isclose(
        logarithmic_negativity(
            product_rho,
            (2, 2),
        ),
        0.0,
        atol=tolerance,
    )

    assert is_ppt(
        product_rho,
        (2, 2),
    )

    # État de Bell |Phi+> = (|00> + |11>)/sqrt(2).
    bell_state = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    bell_rho = np.outer(
        bell_state,
        bell_state.conj(),
    )

    assert np.isclose(
        negativity(
            bell_rho,
            (2, 2),
        ),
        0.5,
        atol=tolerance,
    )

    assert np.isclose(
        logarithmic_negativity(
            bell_rho,
            (2, 2),
        ),
        1.0,
        atol=tolerance,
    )

    assert not is_ppt(
        bell_rho,
        (2, 2),
    )

    assert minimum_partial_transpose_eigenvalue(
        bell_rho,
        (2, 2),
    ) < 0.0

    # Les transpositions partielles sur A et B donnent
    # la même négativité pour un état bipartite.
    neg_a = negativity(
        bell_rho,
        (2, 2),
        subsystem="A",
    )

    neg_b = negativity(
        bell_rho,
        (2, 2),
        subsystem="B",
    )

    assert np.isclose(
        neg_a,
        neg_b,
        atol=tolerance,
    )

    # État maximalement mixte : PPT et négativité nulle.
    mixed_rho = np.eye(
        4,
        dtype=np.complex128,
    ) / 4.0

    assert is_ppt(
        mixed_rho,
        (2, 2),
    )

    assert np.isclose(
        logarithmic_negativity(
            mixed_rho,
            (2, 2),
        ),
        0.0,
        atol=tolerance,
    )

    # Mélange bruité de l'état de Bell.
    noisy_rho = (
        0.8 * bell_rho
        + 0.2 * mixed_rho
    )

    assert negativity(
        noisy_rho,
        (2, 2),
    ) > 0.0

    # Vérification d'un système de dimensions 2 x 3.
    six_dimensional_mixed = np.eye(
        6,
        dtype=np.complex128,
    ) / 6.0

    assert is_ppt(
        six_dimensional_mixed,
        (2, 3),
    )

    assert np.isclose(
        negativity(
            six_dimensional_mixed,
            (2, 3),
        ),
        0.0,
        atol=tolerance,
    )

    # La norme de trace doit accepter une matrice rectangulaire.
    rectangular = np.array(
        [
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
        ],
        dtype=np.complex128,
    )

    assert np.isclose(
        trace_norm(rectangular),
        7.0,
        atol=tolerance,
    )

    # Rejet de dimensions incompatibles.
    try:
        partial_transpose(
            product_rho,
            (2, 3),
        )
    except LogarithmicNegativityError:
        pass
    else:
        raise AssertionError(
            "Des dimensions incompatibles auraient dû être rejetées."
        )

    # Rejet d'un sous-système inconnu.
    try:
        partial_transpose(
            bell_rho,
            (2, 2),
            subsystem="C",
        )
    except LogarithmicNegativityError:
        pass
    else:
        raise AssertionError(
            "Un sous-système inconnu aurait dû être rejeté."
        )

    # Rejet des dimensions booléennes.
    for invalid_dimensions in (
        (True, 2),
        (2, np.bool_(True)),
        (2.0, 2),
        (0, 2),
    ):
        try:
            _validate_dimensions(invalid_dimensions)
        except LogarithmicNegativityError:
            pass
        else:
            raise AssertionError(
                f"Dimensions invalides non rejetées : "
                f"{invalid_dimensions!r}."
            )

    # Rejet des tolérances booléennes et invalides.
    for invalid_tolerance in (
        True,
        np.bool_(True),
        0.0,
        -1.0,
        float("inf"),
    ):
        try:
            _validate_tolerance(invalid_tolerance)
        except LogarithmicNegativityError:
            pass
        else:
            raise AssertionError(
                f"Tolérance invalide non rejetée : "
                f"{invalid_tolerance!r}."
            )

    # Une base proche de 1, mais différente de 1, est valide.
    near_one_base = 1.000001

    near_one_result = logarithmic_negativity(
        bell_rho,
        (2, 2),
        logarithm_base=near_one_base,
    )

    expected_near_one = (
        np.log(2.0) / np.log1p(near_one_base - 1.0)
    )

    assert np.isclose(
        near_one_result,
        expected_near_one,
        rtol=1e-10,
        atol=0.0,
    )

    # Une base égale à 1 doit être rejetée.
    try:
        logarithmic_negativity(
            bell_rho,
            (2, 2),
            logarithm_base=1.0,
        )
    except LogarithmicNegativityError:
        pass
    else:
        raise AssertionError(
            "La base logarithmique 1 aurait dû être rejetée."
        )

    # Une base booléenne doit être rejetée.
    try:
        logarithmic_negativity(
            bell_rho,
            (2, 2),
            logarithm_base=True,
        )
    except LogarithmicNegativityError:
        pass
    else:
        raise AssertionError(
            "Une base logarithmique booléenne aurait dû être rejetée."
        )

    # Rejet d'une matrice non hermitienne.
    non_hermitian = np.array(
        [
            [0.5, 0.2j],
            [0.0, 0.5],
        ],
        dtype=np.complex128,
    )

    try:
        validate_density_matrix(non_hermitian)
    except LogarithmicNegativityError:
        pass
    else:
        raise AssertionError(
            "Une matrice non hermitienne aurait dû être rejetée."
        )


if __name__ == "__main__":
    run_self_tests()
    print(
        "logarithmic_negativity.py: all self-tests passed."
    )
