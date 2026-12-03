
# -*- coding: utf-8 -*-

"""
Tests analytiques des frontières causales.

Module testé :
    src/kno/communication/causal_accessibility.py

Périmètre :
    - classification temporelle, nulle et spatiale ;
    - signature lorentzienne (-, +, +, +) ;
    - intervalle de Minkowski ;
    - accessibilité d'un signal lumineux en espace plat ;
    - ordre temporel coordonné ;
    - invariance sous rotations et translations spatiales ;
    - validation des entrées et tolérances numériques.

Limites :
    Ces tests ne prétendent pas établir la connectivité causale
    globale d'un espace-temps de Kerr.

    Le vecteur nul mathématique est classé NULL, mais le vecteur
    nul lui-même ne représente pas une direction de propagation
    lumineuse non dégénérée.
"""

import numpy as np
import pytest

from kno.communication.causal_accessibility import (
    AccessibilityResult,
    CausalAccessibilityError,
    CausalCharacter,
    CausalClassification,
    causal_ordering,
    classify_causal_character,
    flat_spacetime_accessibility,
    flat_spacetime_interval,
)


MINKOWSKI = np.diag([-1.0, 1.0, 1.0, 1.0])

TOL = 1e-10


# ---------------------------------------------------------------------
# 1. Classification causale locale
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("vector", "expected_character", "expected_norm"),
    [
        (
            np.array([2.0, 1.0, 0.0, 0.0]),
            CausalCharacter.TIMELIKE,
            -3.0,
        ),
        (
            np.array([1.0, 1.0, 0.0, 0.0]),
            CausalCharacter.NULL,
            0.0,
        ),
        (
            np.array([1.0, 2.0, 0.0, 0.0]),
            CausalCharacter.SPACELIKE,
            3.0,
        ),
    ],
)
def test_minkowski_causal_classification(
    vector,
    expected_character,
    expected_norm,
):
    result = classify_causal_character(vector, MINKOWSKI)

    assert isinstance(result, CausalClassification)
    assert result.character is expected_character
    assert result.norm_squared == pytest.approx(expected_norm)


def test_timelike_vector_has_negative_norm():
    result = classify_causal_character(
        np.array([2.0, 0.0, 0.0, 0.0]),
        MINKOWSKI,
    )

    assert result.norm_squared < 0.0
    assert result.character is CausalCharacter.TIMELIKE


def test_null_vector_has_zero_norm():
    result = classify_causal_character(
        np.array([1.0, 1.0, 0.0, 0.0]),
        MINKOWSKI,
    )

    assert result.norm_squared == pytest.approx(0.0)
    assert result.character is CausalCharacter.NULL


def test_spacelike_vector_has_positive_norm():
    result = classify_causal_character(
        np.array([0.0, 2.0, 0.0, 0.0]),
        MINKOWSKI,
    )

    assert result.norm_squared > 0.0
    assert result.character is CausalCharacter.SPACELIKE


def test_zero_vector_is_classified_as_null():
    """
    Le vecteur nul a une norme lorentzienne nulle.

    Cette classification est algébrique : le vecteur nul ne constitue
    pas un vecteur tangent non nul à une trajectoire lumineuse.
    """
    result = classify_causal_character(
        np.zeros(4),
        MINKOWSKI,
    )

    assert result.character is CausalCharacter.NULL
    assert result.norm_squared == pytest.approx(0.0)


def test_classification_is_invariant_under_positive_vector_scaling():
    vector = np.array([2.0, 1.0, 0.0, 0.0])

    reference = classify_causal_character(
        vector,
        MINKOWSKI,
    )

    for factor in (2.0, 10.0, 100.0):
        result = classify_causal_character(
            factor * vector,
            MINKOWSKI,
        )

        assert result.character is reference.character
        assert result.norm_squared == pytest.approx(
            factor**2 * reference.norm_squared
        )


def test_small_norm_inside_tolerance_is_classified_as_null():
    result = classify_causal_character(
        np.array(
            [1.0, np.sqrt(1.0 - 1e-12), 0.0, 0.0]
        ),
        MINKOWSKI,
        tolerance=1e-10,
    )

    assert result.character is CausalCharacter.NULL


def test_norm_outside_tolerance_is_not_classified_as_null():
    result = classify_causal_character(
        np.array(
            [1.0, np.sqrt(1.0 - 1e-6), 0.0, 0.0]
        ),
        MINKOWSKI,
        tolerance=1e-10,
    )

    assert result.character is CausalCharacter.TIMELIKE


# ---------------------------------------------------------------------
# 2. Validation de la métrique
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "metric",
    [
        np.eye(4),
        np.diag([-1.0, -1.0, 1.0, 1.0]),
        np.diag([-1.0, 1.0, 1.0, 0.0]),
        np.zeros((4, 4)),
        np.diag([-1.0, -1.0, -1.0, 1.0]),
    ],
)
def test_rejects_metric_without_required_lorentzian_signature(metric):
    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            metric,
        )


def test_rejects_non_symmetric_metric():
    metric = MINKOWSKI.copy()
    metric[0, 1] = 0.1

    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            metric,
        )


def test_rejects_non_finite_metric():
    metric = MINKOWSKI.copy()
    metric[0, 0] = np.nan

    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            metric,
        )


def test_rejects_metric_with_wrong_shape():
    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            np.eye(3),
        )


def test_rejects_metric_with_nearly_degenerate_eigenvalue():
    metric = np.diag(
        [-1.0, 1.0, 1.0, 1e-16]
    )

    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            metric,
        )


# ---------------------------------------------------------------------
# 3. Validation des vecteurs et des tolérances
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "vector",
    [
        np.ones(3),
        np.ones(5),
        np.array([1.0, 0.0, np.nan, 0.0]),
        np.array([1.0, 0.0, np.inf, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        + 1j,
        np.array([True, False, False, False]),
        np.array(["1", "0", "0", "0"], dtype=object),
    ],
)
def test_rejects_invalid_four_vectors(vector):
    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            vector,
            MINKOWSKI,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1e-10,
        np.nan,
        np.inf,
        True,
        1j,
    ],
)
def test_rejects_invalid_classification_tolerance(tolerance):
    with pytest.raises(CausalAccessibilityError):
        classify_causal_character(
            np.ones(4),
            MINKOWSKI,
            tolerance=tolerance,
        )


# ---------------------------------------------------------------------
# 4. Intervalle de Minkowski
# ---------------------------------------------------------------------

def test_null_minkowski_interval():
    interval = flat_spacetime_interval(
        delta_time=1.0,
        spatial_displacement=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert interval == pytest.approx(0.0)


def test_timelike_minkowski_interval():
    interval = flat_spacetime_interval(
        delta_time=2.0,
        spatial_displacement=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert interval == pytest.approx(-3.0)


def test_spacelike_minkowski_interval():
    interval = flat_spacetime_interval(
        delta_time=1.0,
        spatial_displacement=np.array([2.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert interval == pytest.approx(3.0)


def test_interval_respects_speed_of_light():
    interval = flat_spacetime_interval(
        delta_time=2.0,
        spatial_displacement=np.array([6.0, 0.0, 0.0]),
        speed_of_light=3.0,
    )

    assert interval == pytest.approx(0.0)


def test_interval_is_invariant_under_spatial_rotation():
    displacement = np.array([3.0, 4.0, 0.0])

    angle = np.pi / 3.0

    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    rotated = rotation @ displacement

    first = flat_spacetime_interval(
        delta_time=2.0,
        spatial_displacement=displacement,
        speed_of_light=2.0,
    )

    second = flat_spacetime_interval(
        delta_time=2.0,
        spatial_displacement=rotated,
        speed_of_light=2.0,
    )

    assert np.linalg.norm(rotated) == pytest.approx(
        np.linalg.norm(displacement)
    )
    assert first == pytest.approx(second)


def test_interval_is_invariant_under_spatial_translation():
    displacement = np.array([3.0, -2.0, 5.0])
    translation = np.array([10.0, 20.0, -7.0])

    first = flat_spacetime_interval(
        4.0,
        displacement,
        speed_of_light=2.0,
    )

    second = flat_spacetime_interval(
        4.0,
        (translation + displacement) - translation,
        speed_of_light=2.0,
    )

    assert first == pytest.approx(second)


def test_interval_rejects_wrong_spatial_dimension():
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_interval(
            1.0,
            np.array([1.0, 0.0]),
        )


def test_interval_rejects_non_finite_displacement():
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_interval(
            1.0,
            np.array([1.0, np.nan, 0.0]),
        )


def test_interval_rejects_non_positive_speed_of_light():
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_interval(
            1.0,
            np.ones(3),
            speed_of_light=0.0,
        )


@pytest.mark.parametrize(
    "speed_of_light",
    [
        -1.0,
        np.nan,
        np.inf,
        True,
        1j,
    ],
)
def test_interval_rejects_invalid_speed_of_light(speed_of_light):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_interval(
            1.0,
            np.ones(3),
            speed_of_light=speed_of_light,
        )


@pytest.mark.parametrize(
    "delta_time",
    [
        np.nan,
        np.inf,
        -np.inf,
        True,
        1j,
    ],
)
def test_interval_rejects_invalid_time(delta_time):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_interval(
            delta_time,
            np.ones(3),
        )


# ---------------------------------------------------------------------
# 5. Accessibilité d'un signal lumineux
# ---------------------------------------------------------------------

def test_signal_is_accessible_after_light_travel_time():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=2.0,
        source_position=np.zeros(3),
        receiver_position=np.array([2.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert isinstance(result, AccessibilityResult)
    assert result.accessible
    assert result.propagation_time == pytest.approx(2.0)
    assert result.light_travel_time == pytest.approx(2.0)
    assert result.margin == pytest.approx(0.0)


def test_signal_is_accessible_with_positive_temporal_margin():
    result = flat_spacetime_accessibility(
        emission_time=1.0,
        reception_time=4.0,
        source_position=np.zeros(3),
        receiver_position=np.array([2.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert result.accessible
    assert result.margin == pytest.approx(1.0)


def test_signal_is_not_accessible_before_light_arrival():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=1.0,
        source_position=np.zeros(3),
        receiver_position=np.array([2.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert not result.accessible
    assert result.margin == pytest.approx(-1.0)


def test_same_position_allows_zero_propagation_time():
    result = flat_spacetime_accessibility(
        emission_time=1.0,
        reception_time=1.0,
        source_position=np.zeros(3),
        receiver_position=np.zeros(3),
        speed_of_light=1.0,
    )

    assert result.accessible
    assert result.spatial_distance == pytest.approx(0.0)
    assert result.light_travel_time == pytest.approx(0.0)
    assert result.margin == pytest.approx(0.0)


def test_same_position_does_not_allow_reception_before_emission():
    result = flat_spacetime_accessibility(
        emission_time=2.0,
        reception_time=1.0,
        source_position=np.zeros(3),
        receiver_position=np.zeros(3),
        speed_of_light=1.0,
    )

    assert not result.accessible
    assert result.margin == pytest.approx(-1.0)


def test_accessibility_respects_non_unit_speed_of_light():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=2.0,
        source_position=np.zeros(3),
        receiver_position=np.array([6.0, 0.0, 0.0]),
        speed_of_light=3.0,
    )

    assert result.accessible
    assert result.light_travel_time == pytest.approx(2.0)
    assert result.margin == pytest.approx(0.0)


def test_accessibility_is_translation_invariant():
    first = flat_spacetime_accessibility(
        0.0,
        3.0,
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
    )

    second = flat_spacetime_accessibility(
        0.0,
        3.0,
        np.array([10.0, -5.0, 7.0]),
        np.array([12.0, -5.0, 7.0]),
    )

    assert first.spatial_distance == pytest.approx(
        second.spatial_distance
    )
    assert first.margin == pytest.approx(second.margin)
    assert first.accessible is second.accessible


def test_accessibility_is_rotation_invariant():
    source = np.array([1.0, 2.0, 3.0])
    receiver = np.array([4.0, 6.0, 3.0])

    angle = np.pi / 4.0

    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    first = flat_spacetime_accessibility(
        0.0,
        3.0,
        source,
        receiver,
    )

    second = flat_spacetime_accessibility(
        0.0,
        3.0,
        rotation @ source,
        rotation @ receiver,
    )

    assert second.spatial_distance == pytest.approx(
        first.spatial_distance
    )
    assert second.light_travel_time == pytest.approx(
        first.light_travel_time
    )
    assert second.margin == pytest.approx(first.margin)
    assert second.accessible is first.accessible


def test_accessibility_uses_tolerance_at_light_cone_boundary():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=1.0 - 5e-11,
        source_position=np.zeros(3),
        receiver_position=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
        tolerance=1e-10,
    )

    assert result.accessible
    assert result.margin < 0.0


def test_accessibility_rejects_margin_beyond_tolerance():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=1.0 - 1e-6,
        source_position=np.zeros(3),
        receiver_position=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
        tolerance=1e-10,
    )

    assert not result.accessible


def test_accessibility_accepts_positive_margin():
    result = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=1.5,
        source_position=np.zeros(3),
        receiver_position=np.array([1.0, 0.0, 0.0]),
        speed_of_light=1.0,
    )

    assert result.accessible
    assert result.margin > 0.0


# ---------------------------------------------------------------------
# 6. Validation de l'accessibilité
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("source", "receiver"),
    [
        (np.zeros(2), np.zeros(3)),
        (np.zeros(3), np.zeros(2)),
        (np.zeros(4), np.zeros(4)),
        (
            np.array([0.0, np.nan, 0.0]),
            np.zeros(3),
        ),
        (
            np.zeros(3),
            np.array([0.0, 0.0, np.inf]),
        ),
        (
            np.array([True, False, False]),
            np.zeros(3),
        ),
        (
            np.zeros(3),
            np.array([1.0, 0.0, 0.0], dtype=complex) + 1j,
        ),
    ],
)
def test_accessibility_rejects_invalid_positions(source, receiver):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_accessibility(
            0.0,
            1.0,
            source,
            receiver,
        )


@pytest.mark.parametrize(
    ("emission_time", "reception_time"),
    [
        (np.nan, 1.0),
        (0.0, np.inf),
        (-np.inf, 1.0),
        (True, 1.0),
        (0.0, 1j),
    ],
)
def test_accessibility_rejects_invalid_times(
    emission_time,
    reception_time,
):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_accessibility(
            emission_time,
            reception_time,
            np.zeros(3),
            np.ones(3),
        )


@pytest.mark.parametrize(
    "speed_of_light",
    [
        0.0,
        -1.0,
        np.nan,
        np.inf,
        True,
        1j,
    ],
)
def test_accessibility_rejects_invalid_speed_of_light(speed_of_light):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_accessibility(
            0.0,
            1.0,
            np.zeros(3),
            np.ones(3),
            speed_of_light=speed_of_light,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0.0,
        -1e-10,
        np.nan,
        np.inf,
        True,
        1j,
    ],
)
def test_accessibility_rejects_invalid_tolerance(tolerance):
    with pytest.raises(CausalAccessibilityError):
        flat_spacetime_accessibility(
            0.0,
            1.0,
            np.zeros(3),
            np.ones(3),
            tolerance=tolerance,
        )


# ---------------------------------------------------------------------
# 7. Ordre temporel coordonné
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (1.0, 2.0, -1),
        (2.0, 1.0, 1),
        (1.0, 1.0, 0),
        (-2.0, 0.0, -1),
        (0.0, -2.0, 1),
    ],
)
def test_causal_ordering(first, second, expected):
    assert causal_ordering(first, second) == expected


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (np.nan, 1.0),
        (0.0, np.inf),
        (-np.inf, 0.0),
        (True, 1.0),
        (0.0, 1j),
    ],
)
def test_causal_ordering_rejects_invalid_times(first, second):
    with pytest.raises(CausalAccessibilityError):
        causal_ordering(first, second)


def test_causal_ordering_is_strictly_coordinate_based():
    """
    causal_ordering compare deux temps coordonnés.

    Ce test ne lui attribue pas la fonction d'un test de
    causalité covariante entre deux événements.
    """
    assert causal_ordering(1.0, 2.0) == -1
    assert causal_ordering(2.0, 1.0) == 1
    assert causal_ordering(2.0, 2.0) == 0


# ---------------------------------------------------------------------
# 8. Cohérence analytique
# ---------------------------------------------------------------------

def test_light_cone_boundary_matches_minkowski_null_interval():
    distance = 5.0
    speed_of_light = 2.0
    travel_time = distance / speed_of_light

    interval = flat_spacetime_interval(
        delta_time=travel_time,
        spatial_displacement=np.array(
            [distance, 0.0, 0.0]
        ),
        speed_of_light=speed_of_light,
    )

    accessibility = flat_spacetime_accessibility(
        emission_time=0.0,
        reception_time=travel_time,
        source_position=np.zeros(3),
        receiver_position=np.array(
            [distance, 0.0, 0.0]
        ),
        speed_of_light=speed_of_light,
    )

    assert interval == pytest.approx(0.0)
    assert accessibility.accessible
    assert accessibility.margin == pytest.approx(0.0)


def test_timelike_reception_event_is_accessible():
    distance = 3.0
    speed_of_light = 2.0
    propagation_time = 2.0

    interval = flat_spacetime_interval(
        delta_time=propagation_time,
        spatial_displacement=np.array(
            [distance, 0.0, 0.0]
        ),
        speed_of_light=speed_of_light,
    )

    accessibility = flat_spacetime_accessibility(
        0.0,
        propagation_time,
        np.zeros(3),
        np.array([distance, 0.0, 0.0]),
        speed_of_light=speed_of_light,
    )

    assert interval < 0.0
    assert accessibility.accessible


def test_spacelike_reception_event_is_not_accessible():
    distance = 5.0
    speed_of_light = 2.0
    propagation_time = 2.0

    interval = flat_spacetime_interval(
        delta_time=propagation_time,
        spatial_displacement=np.array(
            [distance, 0.0, 0.0]
        ),
        speed_of_light=speed_of_light,
    )

    accessibility = flat_spacetime_accessibility(
        0.0,
        propagation_time,
        np.zeros(3),
        np.array([distance, 0.0, 0.0]),
        speed_of_light=speed_of_light,
    )

    assert interval > 0.0
    assert not accessibility.accessible


def test_accessibility_margin_matches_interval_sign():
    """
    Pour un événement de réception postérieur à l'émission,
    en espace plat et pour c > 0 :

        marge = Δt - distance/c

    Le signe de la marge doit correspondre à l'opposé du signe
    de l'intervalle de Minkowski avec la signature (-,+,+,+).
    """
    cases = [
        (3.0, 2.0, 2.0),
        (5.0, 2.0, 2.0),
        (4.0, 2.0, 2.0),
    ]

    for distance, speed, delta_time in cases:
        interval = flat_spacetime_interval(
            delta_time,
            np.array([distance, 0.0, 0.0]),
            speed_of_light=speed,
        )

        result = flat_spacetime_accessibility(
            0.0,
            delta_time,
            np.zeros(3),
            np.array([distance, 0.0, 0.0]),
            speed_of_light=speed,
        )

        if result.margin > TOL:
            assert interval < 0.0
            assert result.accessible

        elif result.margin < -TOL:
            assert interval > 0.0
            assert not result.accessible

        else:
            assert interval == pytest.approx(0.0, abs=TOL)
            assert result.accessible
