
"""
phase_evolution.py

Évolution unitaire de phase d'états quantiques de dimension finie.

Conventions
-----------
- Les phases sont exprimées en radians.
- Les fréquences angulaires sont exprimées en rad/s.
- Les temps sont exprimés en secondes.
- Les matrices de densité suivent la base choisie par l'appelant.
- Pour un qubit, la convention retenue est :

      U(phi) = diag(exp(-i phi/2), exp(+i phi/2))

- Pour un système bipartite, l'ordre tensoriel est A ⊗ B.

Ce module distingue :
1. la phase globale d'un vecteur d'état ;
2. la phase relative entre composantes ;
3. l'évolution unitaire d'une matrice de densité ;
4. l'application locale d'une phase à un sous-système.

Ce module ne modélise pas :
- le déphasage dû à un environnement ;
- la décohérence ;
- la propagation en espace-temps courbe ;
- le décalage gravitationnel de fréquence ;
- les interactions entre systèmes ;
- une mesure ou un processus de réduction d'état.

Une phase accumulée par évolution unitaire ne constitue pas,
à elle seule, un modèle de décohérence.
"""

from __future__ import annotations

from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray


ComplexMatrix = NDArray[np.complex128]
ComplexVector = NDArray[np.complex128]


class PhaseEvolutionError(ValueError):
    """Erreur de validation ou d'évolution de phase."""


def _finite_real(value: float, name: str) -> float:
    """Convertit une valeur réelle en scalaire fini."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, Real
    ):
        raise PhaseEvolutionError(
            f"{name} doit être une valeur réelle."
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhaseEvolutionError(
            f"{name} doit être une valeur réelle finie."
        ) from exc

    if not np.isfinite(result):
        raise PhaseEvolutionError(
            f"{name} doit être fini."
        )

    return result


def _validate_tolerance(tolerance: float) -> float:
    """Valide une tolérance numérique strictement positive."""
    tolerance = _finite_real(tolerance, "tolerance")

    if tolerance <= 0.0:
        raise PhaseEvolutionError(
            "tolerance doit être strictement positive."
        )

    return tolerance


def _as_complex_vector(
    vector: NDArray,
    name: str = "vector",
) -> ComplexVector:
    """Valide et copie un vecteur complexe fini."""
    try:
        array = np.asarray(vector, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhaseEvolutionError(
            f"{name} doit être convertible en vecteur complexe."
        ) from exc

    if array.ndim != 1:
        raise PhaseEvolutionError(
            f"{name} doit être un vecteur unidimensionnel."
        )

    if array.size == 0:
        raise PhaseEvolutionError(
            f"{name} ne peut pas être vide."
        )

    if not np.all(np.isfinite(array)):
        raise PhaseEvolutionError(
            f"{name} contient des valeurs non finies."
        )

    return np.array(array, dtype=np.complex128, copy=True)


def _as_complex_matrix(
    matrix: NDArray,
    name: str = "matrix",
) -> ComplexMatrix:
    """Valide et copie une matrice complexe finie."""
    try:
        array = np.asarray(matrix, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhaseEvolutionError(
            f"{name} doit être convertible en matrice complexe."
        ) from exc

    if array.ndim != 2:
        raise PhaseEvolutionError(
            f"{name} doit être une matrice bidimensionnelle."
        )

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise PhaseEvolutionError(
            f"{name} ne peut pas être vide."
        )

    if not np.all(np.isfinite(array)):
        raise PhaseEvolutionError(
            f"{name} contient des valeurs non finies."
        )

    return np.array(array, dtype=np.complex128, copy=True)


def validate_state_vector(
    state: NDArray,
    tolerance: float = 1e-10,
) -> ComplexVector:
    """
    Valide un vecteur d'état normalisé.

    La norme doit satisfaire :

        <psi|psi> = 1
    """
    tol = _validate_tolerance(tolerance)
    vector = _as_complex_vector(state, "state")

    norm_squared = float(np.vdot(vector, vector).real)

    if not np.isfinite(norm_squared) or not np.isclose(
        norm_squared,
        1.0,
        atol=tol,
        rtol=0.0,
    ):
        raise PhaseEvolutionError(
            "Le vecteur d'état doit être normalisé."
        )

    return vector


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

    Une symétrisation limitée aux erreurs numériques est appliquée.
    """
    tol = _validate_tolerance(tolerance)

    rho = _as_complex_matrix(
        density_matrix,
        "density_matrix",
    )

    if rho.shape[0] != rho.shape[1]:
        raise PhaseEvolutionError(
            "La matrice de densité doit être carrée."
        )

    hermiticity_error = float(
        np.linalg.norm(
            rho - rho.conj().T,
            ord="fro",
        )
    )

    if not np.isfinite(hermiticity_error) or hermiticity_error > tol:
        raise PhaseEvolutionError(
            "La matrice de densité doit être hermitienne."
        )

    rho = 0.5 * (rho + rho.conj().T)

    trace = np.trace(rho)

    if (
        abs(float(trace.imag)) > tol
        or not np.isclose(
            float(trace.real),
            1.0,
            atol=tol,
            rtol=0.0,
        )
    ):
        raise PhaseEvolutionError(
            "La trace de la matrice de densité doit être égale à 1."
        )

    try:
        eigenvalues = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError as exc:
        raise PhaseEvolutionError(
            "Le calcul des valeurs propres a échoué."
        ) from exc

    if float(np.min(eigenvalues)) < -tol:
        raise PhaseEvolutionError(
            "La matrice de densité doit être positive semi-définie."
        )

    return np.array(rho, dtype=np.complex128, copy=True)


def global_phase_unitary(
    dimension: int,
    phase: float,
) -> ComplexMatrix:
    """
    Construit une transformation de phase globale :

        U = exp(i phi) I

    Cette transformation ne modifie pas la matrice de densité.
    """
    if (
        isinstance(dimension, (bool, np.bool_))
        or not isinstance(dimension, (int, np.integer))
    ):
        raise PhaseEvolutionError(
            "dimension doit être un entier."
        )

    if dimension < 1:
        raise PhaseEvolutionError(
            "dimension doit être positive."
        )

    phase = _finite_real(phase, "phase")

    return (
        np.exp(1j * phase)
        * np.eye(dimension, dtype=np.complex128)
    )


def diagonal_phase_unitary(
    phases: NDArray,
) -> ComplexMatrix:
    """
    Construit une transformation unitaire diagonale :

        U = diag(exp(i phi_0), ..., exp(i phi_n))

    Chaque composante peut recevoir une phase distincte.
    """
    try:
        phases_array = np.asarray(
            phases,
            dtype=np.float64,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise PhaseEvolutionError(
            "phases doit être convertible en vecteur réel."
        ) from exc

    if phases_array.ndim != 1 or phases_array.size == 0:
        raise PhaseEvolutionError(
            "phases doit être un vecteur non vide."
        )

    if not np.all(np.isfinite(phases_array)):
        raise PhaseEvolutionError(
            "Les phases doivent être finies."
        )

    return np.diag(
        np.exp(1j * phases_array)
    ).astype(np.complex128)


def qubit_phase_unitary(
    phase: float,
) -> ComplexMatrix:
    """
    Transformation de phase relative d'un qubit :

        U(phi) = diag(exp(-i phi/2), exp(+i phi/2))
    """
    phase = _finite_real(phase, "phase")

    return np.diag(
        [
            np.exp(-0.5j * phase),
            np.exp(0.5j * phase),
        ]
    ).astype(np.complex128)


def phase_from_frequency(
    angular_frequency: float,
    elapsed_time: float,
    initial_phase: float = 0.0,
) -> float:
    """
    Calcule une phase accumulée à fréquence angulaire constante :

        phi(t) = phi_0 + omega * t

    Cette relation suppose une fréquence constante pendant
    l'intervalle considéré.
    """
    omega = _finite_real(
        angular_frequency,
        "angular_frequency",
    )
    elapsed = _finite_real(
        elapsed_time,
        "elapsed_time",
    )
    initial = _finite_real(
        initial_phase,
        "initial_phase",
    )

    result = initial + omega * elapsed

    if not np.isfinite(result):
        raise PhaseEvolutionError(
            "La phase calculée n'est pas finie."
        )

    return float(result)


def evolve_state_vector(
    state: NDArray,
    unitary: NDArray,
    tolerance: float = 1e-10,
) -> ComplexVector:
    """
    Applique une transformation unitaire à un vecteur d'état :

        |psi'> = U |psi>
    """
    tol = _validate_tolerance(tolerance)

    vector = validate_state_vector(state, tol)
    operator = _as_complex_matrix(unitary, "unitary")

    dimension = vector.size

    if operator.shape != (dimension, dimension):
        raise PhaseEvolutionError(
            "La dimension de l'opérateur ne correspond pas "
            "à celle du vecteur d'état."
        )

    identity = np.eye(dimension, dtype=np.complex128)

    unitary_error = float(
        np.linalg.norm(
            operator.conj().T @ operator - identity,
            ord="fro",
        )
    )

    if not np.isfinite(unitary_error) or unitary_error > tol:
        raise PhaseEvolutionError(
            "L'opérateur fourni n'est pas unitaire."
        )

    evolved = operator @ vector

    norm_squared = float(np.vdot(evolved, evolved).real)

    if not np.isfinite(norm_squared) or not np.isclose(
        norm_squared,
        1.0,
        atol=10.0 * tol,
        rtol=0.0,
    ):
        raise PhaseEvolutionError(
            "La transformation n'a pas préservé la norme."
        )

    return np.array(evolved, dtype=np.complex128, copy=True)


def evolve_density_matrix(
    density_matrix: NDArray,
    unitary: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Applique une évolution unitaire :

        rho' = U rho U†

    La trace n'est pas renormalisée artificiellement.
    """
    tol = _validate_tolerance(tolerance)

    rho = validate_density_matrix(
        density_matrix,
        tol,
    )

    operator = _as_complex_matrix(unitary, "unitary")

    dimension = rho.shape[0]

    if operator.shape != (dimension, dimension):
        raise PhaseEvolutionError(
            "La dimension de l'opérateur ne correspond pas "
            "à celle de la matrice de densité."
        )

    identity = np.eye(dimension, dtype=np.complex128)

    unitary_error = float(
        np.linalg.norm(
            operator.conj().T @ operator - identity,
            ord="fro",
        )
    )

    if not np.isfinite(unitary_error) or unitary_error > tol:
        raise PhaseEvolutionError(
            "L'opérateur fourni n'est pas unitaire."
        )

    evolved = operator @ rho @ operator.conj().T
    evolved = 0.5 * (evolved + evolved.conj().T)

    trace = np.trace(evolved)

    if (
        abs(float(trace.imag)) > 10.0 * tol
        or not np.isclose(
            float(trace.real),
            1.0,
            atol=10.0 * tol,
            rtol=0.0,
        )
    ):
        raise PhaseEvolutionError(
            "L'évolution n'a pas préservé la trace."
        )

    return validate_density_matrix(
        evolved,
        tolerance=max(tol, 100.0 * np.finfo(float).eps),
    )


def evolve_qubit_phase(
    density_matrix: NDArray,
    phase: float,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Applique la phase relative définie pour un qubit."""
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    if rho.shape != (2, 2):
        raise PhaseEvolutionError(
            "evolve_qubit_phase exige une matrice 2x2."
        )

    unitary = qubit_phase_unitary(phase)

    return evolve_density_matrix(
        rho,
        unitary,
        tolerance,
    )


def evolve_bipartite_local_phase(
    density_matrix: NDArray,
    phase: float,
    subsystem: Literal["A", "B"],
    dimensions: tuple[int, int] = (2, 2),
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """
    Applique une phase locale à un système bipartite A ⊗ B.

    La phase est appliquée au sous-espace de niveau 1 du
    sous-système sélectionné. Les autres niveaux conservent
    une phase nulle.

    Pour un qubit, cette convention donne :

        U_local = diag(1, exp(i phi))

    Elle diffère d'une phase globale près de la convention
    symétrique utilisée par qubit_phase_unitary().
    """
    tol = _validate_tolerance(tolerance)
    phase = _finite_real(phase, "phase")

    if subsystem not in ("A", "B"):
        raise PhaseEvolutionError(
            "subsystem doit être 'A' ou 'B'."
        )

    if (
        not isinstance(dimensions, tuple)
        or len(dimensions) != 2
        or any(
            isinstance(d, (bool, np.bool_))
            or not isinstance(d, (int, np.integer))
            or d < 1
            for d in dimensions
        )
    ):
        raise PhaseEvolutionError(
            "dimensions doit être un tuple de deux entiers positifs."
        )

    dimension_a, dimension_b = map(int, dimensions)
    total_dimension = dimension_a * dimension_b

    rho = validate_density_matrix(
        density_matrix,
        tol,
    )

    if rho.shape != (
        total_dimension,
        total_dimension,
    ):
        raise PhaseEvolutionError(
            "La dimension de la matrice de densité "
            "ne correspond pas à A ⊗ B."
        )

    if subsystem == "A":
        local_dimension = dimension_a
        identity_other = np.eye(
            dimension_b,
            dtype=np.complex128,
        )
    else:
        local_dimension = dimension_b
        identity_other = np.eye(
            dimension_a,
            dtype=np.complex128,
        )

    phases = np.zeros(
        local_dimension,
        dtype=np.float64,
    )

    if local_dimension > 1:
        phases[1] = phase

    local_unitary = diagonal_phase_unitary(phases)

    if subsystem == "A":
        full_unitary = np.kron(
            local_unitary,
            identity_other,
        )
    else:
        full_unitary = np.kron(
            identity_other,
            local_unitary,
        )

    return evolve_density_matrix(
        rho,
        full_unitary,
        tol,
    )


def apply_global_phase_to_state(
    state: NDArray,
    phase: float,
    tolerance: float = 1e-10,
) -> ComplexVector:
    """
    Applique une phase globale à un vecteur :

        |psi'> = exp(i phi) |psi>

    Le vecteur change, mais son état physique représenté
    par rho = |psi><psi| reste identique.
    """
    vector = validate_state_vector(state, tolerance)
    phase = _finite_real(phase, "phase")

    return np.exp(1j * phase) * vector


def density_matrix_from_state(
    state: NDArray,
    tolerance: float = 1e-10,
) -> ComplexMatrix:
    """Construit rho = |psi><psi| à partir d'un état pur."""
    vector = validate_state_vector(state, tolerance)

    rho = np.outer(
        vector,
        vector.conj(),
    )

    return validate_density_matrix(
        rho,
        tolerance,
    )


def phase_coherence(
    density_matrix: NDArray,
    row: int,
    column: int,
    tolerance: float = 1e-10,
) -> complex:
    """
    Retourne un élément hors diagonale ou diagonal de rho.

    Les éléments hors diagonale représentent les cohérences
    dans la base utilisée.
    """
    rho = validate_density_matrix(
        density_matrix,
        tolerance,
    )

    dimension = rho.shape[0]

    for index, name in (
        (row, "row"),
        (column, "column"),
    ):
        if (
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < dimension
        ):
            raise PhaseEvolutionError(
                f"{name} doit être un indice valide."
            )

    return complex(rho[int(row), int(column)])


def run_self_tests() -> None:
    """Tests internes déterministes du module."""

    tolerance = 1e-10

    # État |+>.
    plus_state = np.array(
        [1.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    rho_plus = density_matrix_from_state(plus_state)

    # Une phase globale ne modifie pas la matrice de densité.
    globally_shifted = apply_global_phase_to_state(
        plus_state,
        1.234,
    )

    rho_global = density_matrix_from_state(
        globally_shifted
    )

    assert np.allclose(
        rho_plus,
        rho_global,
        atol=tolerance,
    )

    # Une phase relative modifie les cohérences.
    phase = 0.7

    rho_evolved = evolve_qubit_phase(
        rho_plus,
        phase,
    )

    expected = np.array(
        [
            [0.5, 0.5 * np.exp(-1j * phase)],
            [0.5 * np.exp(1j * phase), 0.5],
        ],
        dtype=np.complex128,
    )

    assert np.allclose(
        rho_evolved,
        expected,
        atol=tolerance,
    )

    # La trace et la pureté sont préservées par l'unitaire.
    assert np.isclose(
        np.trace(rho_evolved),
        1.0,
        atol=tolerance,
    )

    assert np.isclose(
        np.trace(rho_evolved @ rho_evolved),
        1.0,
        atol=tolerance,
    )

    # Une phase globale appliquée à une matrice de densité
    # laisse cette dernière inchangée.
    global_unitary = global_phase_unitary(
        2,
        0.83,
    )

    rho_unchanged = evolve_density_matrix(
        rho_plus,
        global_unitary,
    )

    assert np.allclose(
        rho_unchanged,
        rho_plus,
        atol=tolerance,
    )

    # Accumulation de phase à fréquence constante.
    accumulated = phase_from_frequency(
        angular_frequency=2.0,
        elapsed_time=3.0,
        initial_phase=0.5,
    )

    assert np.isclose(accumulated, 6.5)

    # Phase locale sur le sous-système A.
    bell_state = np.array(
        [1.0, 0.0, 0.0, 1.0],
        dtype=np.complex128,
    ) / np.sqrt(2.0)

    bell_rho = density_matrix_from_state(bell_state)

    local_evolved = evolve_bipartite_local_phase(
        bell_rho,
        phase=phase,
        subsystem="A",
    )

    assert np.isclose(
        np.trace(local_evolved),
        1.0,
        atol=tolerance,
    )

    assert np.isclose(
        np.trace(local_evolved @ local_evolved),
        1.0,
        atol=tolerance,
    )

    assert np.allclose(
        np.linalg.eigvalsh(local_evolved),
        np.linalg.eigvalsh(bell_rho),
        atol=tolerance,
    )

    # Évolution unitaire d'un état mixte.
    mixed_state = np.eye(2, dtype=np.complex128) / 2.0

    mixed_evolved = evolve_qubit_phase(
        mixed_state,
        phase,
    )

    assert np.allclose(
        mixed_evolved,
        mixed_state,
        atol=tolerance,
    )

    # Rejet d'une matrice non unitaire.
    try:
        evolve_density_matrix(
            rho_plus,
            np.array(
                [[1.0, 0.0], [0.0, 2.0]],
                dtype=np.complex128,
            ),
        )
    except PhaseEvolutionError:
        pass
    else:
        raise AssertionError(
            "Une matrice non unitaire aurait dû être rejetée."
        )

    # Rejet d'un état non normalisé.
    try:
        validate_state_vector(
            np.array([1.0, 1.0], dtype=np.complex128)
        )
    except PhaseEvolutionError:
        pass
    else:
        raise AssertionError(
            "Un état non normalisé aurait dû être rejeté."
        )

    # Rejet d'une dimension bipartite incorrecte.
    try:
        evolve_bipartite_local_phase(
            bell_rho,
            phase,
            "A",
            dimensions=(2, 3),
        )
    except PhaseEvolutionError:
        pass
    else:
        raise AssertionError(
            "Une dimension bipartite incorrecte aurait dû être rejetée."
        )

    # Rejet des booléens comme valeurs physiques.
    for invalid_value in (True, np.bool_(False)):
        try:
            _finite_real(invalid_value, "test")
        except PhaseEvolutionError:
            pass
        else:
            raise AssertionError(
                "Une valeur booléenne aurait dû être rejetée."
            )


if __name__ == "__main__":
    run_self_tests()
    print("phase_evolution.py: all self-tests passed.")
