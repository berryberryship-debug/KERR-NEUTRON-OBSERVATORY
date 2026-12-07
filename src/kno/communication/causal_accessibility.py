#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
causal_accessibility.py

Classification causale locale et accessibilité lumineuse en espace-temps plat.

Convention métrique :
    Signature lorentzienne (-, +, +, +)

Intervalle de Minkowski :
    ds² = -(c Δt)² + |Δx|²

Le module distingue :
    - Événements / vecteurs de genre temps (TIMELIKE) : ds² < 0 ;
    - Événements / vecteurs de genre lumière ou nuls (NULL) : ds² = 0 ;
    - Événements / vecteurs de genre espace (SPACELIKE) : ds² > 0.

L'accessibilité causale entre deux événements requiert à la fois :
    1. Un ordre temporel causal futur : t_reception >= t_emission ;
    2. Un intervalle non de genre espace : c Δt >= |Δx|.

Limites :
    Ce module opère en espace-temps plat ou localement lorentzien tangent.
    Il ne résout pas les géodésiques globales en espace-temps courbe (ex. Kerr/Schwarzschild).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Any, Sequence, Tuple

import numpy as np
import numpy.typing as npt


# ---------------------------------------------------------------------
# Exceptions et énumérations
# ---------------------------------------------------------------------

class CausalAccessibilityError(ValueError):
    """Erreur de validation ou de calcul de causalité."""


class CausalCharacter(str, Enum):
    """Classification causale invariante d'un vecteur ou intervalle."""
    TIMELIKE = "timelike"
    NULL = "null"
    SPACELIKE = "spacelike"


@dataclass(frozen=True, slots=True)
class CausalClassification:
    """Résultat de la classification causale invariante."""
    character: CausalCharacter
    norm_squared: float
    tolerance: float

    def __post_init__(self) -> None:
        if not isinstance(self.character, CausalCharacter):
            raise CausalAccessibilityError("Caractère causal non reconnu.")
        if not isinstance(self.norm_squared, Real) or isinstance(self.norm_squared, (bool, np.bool_)):
            raise CausalAccessibilityError("norm_squared doit être un scalaire réel.")
        valeur = float(self.norm_squared)
        if not np.isfinite(valeur):
            raise CausalAccessibilityError("norm_squared doit être finie.")
        object.__setattr__(self, "norm_squared", valeur)

        if (
            not isinstance(self.tolerance, Real)
            or isinstance(self.tolerance, (bool, np.bool_))
        ):
            raise CausalAccessibilityError("tolerance doit être un scalaire réel.")
        seuil = float(self.tolerance)
        if not np.isfinite(seuil) or seuil < 0.0:
            raise CausalAccessibilityError("tolerance doit être finie et positive ou nulle.")
        object.__setattr__(self, "tolerance", seuil)


@dataclass(frozen=True, slots=True)
class AccessibilityResult:
    """Résultat de l'analyse d'accessibilité lumineuse ou sous-lumineuse."""
    accessible: bool
    propagation_time: float
    light_travel_time: float
    spatial_distance: float
    margin: float

    def __post_init__(self) -> None:
        for nom in ("propagation_time", "light_travel_time", "spatial_distance", "margin"):
            val = getattr(self, nom)
            if not isinstance(val, Real) or isinstance(val, (bool, np.bool_)):
                raise CausalAccessibilityError(f"'{nom}' doit être un scalaire réel.")
            flottant = float(val)
            if not np.isfinite(flottant):
                raise CausalAccessibilityError(f"'{nom}' doit être fini.")
            object.__setattr__(self, nom, flottant)

        if self.spatial_distance < 0.0 or self.light_travel_time < 0.0:
            raise CausalAccessibilityError("La distance spatiale et le temps de trajet doivent être positifs.")


# ---------------------------------------------------------------------
# Validation numérique
# ---------------------------------------------------------------------

def _real_scalar(
    value: Any,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    """Valide et retourne un scalaire réel fini."""
    if isinstance(value, (bool, np.bool_)):
        raise CausalAccessibilityError(f"{name} doit être un réel, pas un booléen.")

    if not isinstance(value, Real):
        raise CausalAccessibilityError(f"{name} doit être un scalaire réel.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CausalAccessibilityError(f"{name} ne peut pas être converti en réel.") from exc

    if not np.isfinite(result):
        raise CausalAccessibilityError(f"{name} doit être fini.")

    if positive and result <= 0.0:
        raise CausalAccessibilityError(f"{name} doit être strictement positif.")

    if nonnegative and result < 0.0:
        raise CausalAccessibilityError(f"{name} doit être positif ou nul.")

    return result


def _real_array(
    value: Any,
    name: str,
    shape: tuple[int, ...],
) -> npt.NDArray[np.float64]:
    """Valide et retourne un tableau réel immuable de forme déterminée."""
    try:
        brut = np.asarray(value)
    except Exception as exc:
        raise CausalAccessibilityError(f"{name} ne constitue pas un conteneur valide.") from exc

    if np.iscomplexobj(brut) or brut.dtype.kind in ("b", "c", "O", "U", "S"):
        raise CausalAccessibilityError(f"{name} doit contenir exclusivement des réels non booléens.")

    if brut.shape != shape:
        raise CausalAccessibilityError(f"{name} doit avoir la forme {shape} (reçu: {brut.shape}).")

    try:
        array = np.asarray(brut, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CausalAccessibilityError(f"{name} contient des valeurs non convertibles en float64.") from exc

    if not np.all(np.isfinite(array)):
        raise CausalAccessibilityError(f"{name} doit contenir uniquement des valeurs finies.")

    tableau_immuable = np.copy(array)
    tableau_immuable.flags.writeable = False
    return tableau_immuable


def _vector_norm(vector: npt.NDArray[np.float64]) -> float:
    """Norme euclidienne calculée avec mise à l'échelle pour éviter l'overflow."""
    scale = float(np.max(np.abs(vector)))
    if scale == 0.0:
        return 0.0

    scaled = vector / scale
    try:
        with np.errstate(all="raise"):
            norm = scale * float(np.sqrt(np.dot(scaled, scaled)))
    except (FloatingPointError, OverflowError) as exc:
        raise CausalAccessibilityError("Débordement numérique lors du calcul de la norme.") from exc

    if not np.isfinite(norm):
        raise CausalAccessibilityError("Norme spatiale non finie.")

    return norm


def _validate_metric(metric: Any) -> npt.NDArray[np.float64]:
    """
    Vérifie une métrique lorentzienne 4x4 symétrique de signature (-,+,+,+).
    """
    matrix = _real_array(metric, "metric", (4, 4))
    scale = float(np.max(np.abs(matrix)))

    if scale == 0.0:
        raise CausalAccessibilityError("La métrique est nulle/dégénérée.")

    # Tolérance de symétrie proportionnelle à l'amplitude de la métrique
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14 * max(1.0, scale)):
        raise CausalAccessibilityError("La métrique doit être symétrique.")

    symmetric = 0.5 * (matrix + matrix.T)

    try:
        eigenvalues = np.linalg.eigvalsh(symmetric)
    except np.linalg.LinAlgError as exc:
        raise CausalAccessibilityError("Impossible de diagonaliser la métrique.") from exc

    spectre_max = float(np.max(np.abs(eigenvalues)))
    threshold = 1e-14 * spectre_max

    if np.any(np.abs(eigenvalues) <= threshold):
        raise CausalAccessibilityError("La métrique possède une valeur propre quasi-nulle (dégénérée).")

    negative_count = int(np.count_nonzero(eigenvalues < -threshold))
    positive_count = int(np.count_nonzero(eigenvalues > threshold))

    if negative_count != 1 or positive_count != 3:
        raise CausalAccessibilityError(
            f"Signature lorentzienne (-,+,+,+) requise. Trouvé : {negative_count} négatives, {positive_count} positives."
        )

    symmetric.flags.writeable = False
    return symmetric


# ---------------------------------------------------------------------
# Classification causale
# ---------------------------------------------------------------------

def classify_causal_character(
    vector: Any,
    metric: Any,
    tolerance: float = 1e-10,
) -> CausalClassification:
    """
    Classe un quadrivecteur selon sa norme lorentzienne q = v^T @ g @ v.

    Signature conventionnelle : (-, +, +, +)
        - TIMELIKE : q < -tol_adaptative
        - NULL     : |q| <= tol_adaptative
        - SPACELIKE: q > tol_adaptative
    """
    v = _real_array(vector, "vector", (4,))
    g = _validate_metric(metric)
    tol = _real_scalar(tolerance, "tolerance", positive=True)

    try:
        with np.errstate(all="raise"):
            q = float(v @ g @ v)
    except (FloatingPointError, OverflowError) as exc:
        raise CausalAccessibilityError("Débordement lors du calcul de la pseudo-norme.") from exc

    if not np.isfinite(q):
        raise CausalAccessibilityError("Pseudo-norme calculée non finie.")

    # Tolérance mise à l'échelle pour éviter les faux classements sur de très grands vecteurs
    v_norm_sq = float(np.dot(v, v))
    g_scale = float(np.max(np.abs(g)))
    echelle = max(1.0, v_norm_sq * g_scale)
    tol_effective = tol * echelle

    if q < -tol_effective:
        character = CausalCharacter.TIMELIKE
    elif q > tol_effective:
        character = CausalCharacter.SPACELIKE
    else:
        character = CausalCharacter.NULL

    return CausalClassification(character=character, norm_squared=q, tolerance=tol_effective)


# ---------------------------------------------------------------------
# Intervalle de Minkowski
# ---------------------------------------------------------------------

def flat_spacetime_interval(
    delta_time: float,
    spatial_displacement: Any,
    speed_of_light: float = 1.0,
) -> float:
    """
    Calcule l'intervalle invariant de Minkowski en espace plat :
        ds² = -(c Δt)² + |Δx|²
    """
    dt = _real_scalar(delta_time, "delta_time")
    c = _real_scalar(speed_of_light, "speed_of_light", positive=True)
    dx = _real_array(spatial_displacement, "spatial_displacement", (3,))

    distance = _vector_norm(dx)

    try:
        with np.errstate(all="raise"):
            cdt = c * dt
            temporal_term = cdt * cdt
            spatial_term = distance * distance
            interval = spatial_term - temporal_term
    except (FloatingPointError, OverflowError) as exc:
        raise CausalAccessibilityError("Débordement lors du calcul de l'intervalle.") from exc

    if not np.isfinite(interval):
        raise CausalAccessibilityError("L'intervalle de Minkowski calculé n'est pas fini.")

    return float(interval)


# ---------------------------------------------------------------------
# Accessibilité d'un signal lumineux
# ---------------------------------------------------------------------

def flat_spacetime_accessibility(
    emission_time: float,
    reception_time: float,
    source_position: Any,
    receiver_position: Any,
    speed_of_light: float = 1.0,
    tolerance: float = 1e-10,
) -> AccessibilityResult:
    """
    Évalue l'accessibilité causale vers le futur entre deux événements en espace plat.

    Critères stricts :
        1. Ordre temporel futur : t_reception >= t_emission - tolerance
        2. Cône de lumière futur : marge = (t_reception - t_emission) - (|x_rec - x_src| / c) >= -tolerance
    """
    t_emit = _real_scalar(emission_time, "emission_time")
    t_receive = _real_scalar(reception_time, "reception_time")
    c = _real_scalar(speed_of_light, "speed_of_light", positive=True)
    tol = _real_scalar(tolerance, "tolerance", positive=True)

    source = _real_array(source_position, "source_position", (3,))
    receiver = _real_array(receiver_position, "receiver_position", (3,))

    try:
        with np.errstate(all="raise"):
            displacement = receiver - source
            distance = _vector_norm(displacement)
            propagation_time = t_receive - t_emit
            light_travel_time = distance / c
            margin = propagation_time - light_travel_time
    except (FloatingPointError, OverflowError) as exc:
        raise CausalAccessibilityError("Débordement lors du calcul cinématique.") from exc

    if not (np.isfinite(propagation_time) and np.isfinite(light_travel_time) and np.isfinite(margin)):
        raise CausalAccessibilityError("Résultats cinématiques non finis.")

    # Condition causale : réception dans le futur ET à l'intérieur/sur le cône de lumière
    causalement_accessible = bool(propagation_time >= -tol and margin >= -tol)

    return AccessibilityResult(
        accessible=causalement_accessible,
        propagation_time=float(propagation_time),
        light_travel_time=float(light_travel_time),
        spatial_distance=float(distance),
        margin=float(margin),
    )


# ---------------------------------------------------------------------
# Ordre temporel coordonné
# ---------------------------------------------------------------------

def causal_ordering(
    first_time: float,
    second_time: float,
    tolerance: float = 1e-12,
) -> int:
    """
    Compare deux temps coordonnés avec tolérance numérique.

    Retourne :
        -1 si first_time < second_time - tolerance
         0 si |first_time - second_time| <= tolerance
         1 si first_time > second_time + tolerance
    """
    t1 = _real_scalar(first_time, "first_time")
    t2 = _real_scalar(second_time, "second_time")
    tol = _real_scalar(tolerance, "tolerance", nonnegative=True)

    if t1 < t2 - tol:
        return -1
    if t1 > t2 + tol:
        return 1
    return 0


# ---------------------------------------------------------------------
# Tests de robustesse et auto-vérification
# ---------------------------------------------------------------------

def _run_self_tests() -> None:
    """Suite de vérifications analytiques et numériques."""
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])

    # 1. Classification causale standard
    v_time = [2.0, 0.0, 0.0, 1.0]   # -(2)^2 + 1^2 = -3 < 0 -> TIMELIKE
    v_null = [1.0, 1.0, 0.0, 0.0]   # -(1)^2 + 1^2 = 0 -> NULL
    v_space = [1.0, 2.0, 0.0, 0.0]  # -(1)^2 + 2^2 = +3 > 0 -> SPACELIKE

    assert classify_causal_character(v_time, eta).character == CausalCharacter.TIMELIKE
    assert classify_causal_character(v_null, eta).character == CausalCharacter.NULL
    assert classify_causal_character(v_space, eta).character == CausalCharacter.SPACELIKE

    # 2. Invariance par changement d'échelle de grand vecteur (anti-overflow)
    v_huge_null = [1e150, 1e150, 0.0, 0.0]
    assert classify_causal_character(v_huge_null, eta).character == CausalCharacter.NULL

    # 3. Intervalle de Minkowski
    assert np.isclose(flat_spacetime_interval(2.0, [0.0, 0.0, 1.0], speed_of_light=1.0), -3.0)

    # 4. Accessibilité causale (futur vs passé)
    # Signal vers le futur direct
    res_futur = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=5.0,
        source_position=[0.0, 0.0, 0.0],
        receiver_position=[3.0, 0.0, 0.0],
        speed_of_light=1.0,
    )
    assert res_futur.accessible is True
    assert np.isclose(res_futur.spatial_distance, 3.0)
    assert np.isclose(res_futur.margin, 2.0)

    # Signal vers le passé (non causal même si la distance spatiale correspondrait)
    res_passe = flat_spacetime_accessibility(
        emission_time=5.0,
        reception_time=0.0,
        source_position=[0.0, 0.0, 0.0],
        receiver_position=[3.0, 0.0, 0.0],
        speed_of_light=1.0,
    )
    assert res_passe.accessible is False

    # 5. Détection des erreurs d'entrées
    cas_invalides: Sequence[Tuple[Any, ...]] = [
        ([1.0, 0.0], eta),                     # Dimension incorrecte
        ([True, 1.0, 0.0, 0.0], eta),          # Booléen
        ([1.0, 1.0, 0.0, 1j], eta),            # Complexe
        ([1.0, 0.0, 0.0, 0.0], np.eye(4)),     # Métrique euclidienne (+,+,+,+) rejetée
    ]
    for vec, g in cas_invalides:
        try:
            classify_causal_character(vec, g)
        except CausalAccessibilityError:
            pass
        else:
            raise AssertionError(f"Entrée invalide non rejetée : {vec}, {g}")

    # 6. Ordre temporel
    assert causal_ordering(1.0, 2.0) == -1
    assert causal_ordering(2.0, 1.0) == 1
    assert causal_ordering(1.0, 1.0 + 1e-15) == 0

    print("causal_accessibility.py : tests de robustesse validés avec succès.")


if __name__ == "__main__":
    _run_self_tests()
