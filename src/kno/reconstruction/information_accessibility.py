
"""
Information accessibility measures for KERR_NEUTRON_OBSERVATORY.

This module quantifies how much information is available from a set
of observations and how much remains inaccessible under a specified
observation mask.

It provides:

- validation of observation and accessibility arrays;
- accessible-channel selection;
- accessible information fraction;
- Shannon entropy for discrete probability distributions;
- information loss relative to a reference distribution;
- an observation summary.

The module is an information-accounting layer. It does not infer
physical information transmission from quantum correlations, nor
does it determine causal accessibility in curved spacetime.

Conventions
-----------
- Observation channels are represented by the final array dimension.
- An accessibility mask uses True for accessible channels.
- Entropy is expressed in bits by default.
- Missing or inaccessible observations are not silently replaced
  with zero-valued physical measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class InformationAccessibilityError(ValueError):
    """Raised when information-accessibility inputs are invalid."""


@dataclass(frozen=True, slots=True)
class AccessibilitySummary:
    """Summary of accessible observation channels."""

    total_channels: int
    accessible_channels: int
    inaccessible_channels: int
    accessible_fraction: float
    inaccessible_fraction: float


@dataclass(frozen=True, slots=True)
class InformationLossResult:
    """Comparison between reference and accessible distributions."""

    reference_entropy: float
    accessible_entropy: float
    entropy_difference: float
    normalized_entropy_difference: float | None


def _as_finite_array(
    values: np.ndarray,
    name: str,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.size == 0:
        raise InformationAccessibilityError(
            f"{name} cannot be empty."
        )

    if not np.all(np.isfinite(array)):
        raise InformationAccessibilityError(
            f"{name} must contain only finite values."
        )

    return array


def _validate_mask(
    mask: np.ndarray,
    number_of_channels: int,
) -> np.ndarray:
    raw = np.asarray(mask)

    if raw.ndim != 1 or raw.size != number_of_channels:
        raise InformationAccessibilityError(
            "Accessibility mask must be one-dimensional and match "
            "the number of channels."
        )

    if raw.dtype.kind != "b":
        raise InformationAccessibilityError(
            "Accessibility mask must contain Boolean values."
        )

    return raw.astype(bool, copy=True)


def summarize_accessibility(
    mask: np.ndarray,
) -> AccessibilitySummary:
    """Count accessible and inaccessible observation channels."""

    raw = np.asarray(mask)

    if raw.ndim != 1 or raw.size == 0:
        raise InformationAccessibilityError(
            "Mask must be a non-empty one-dimensional array."
        )

    if raw.dtype.kind != "b":
        raise InformationAccessibilityError(
            "Mask must contain Boolean values."
        )

    accessible = int(np.count_nonzero(raw))
    total = int(raw.size)
    inaccessible = total - accessible

    return AccessibilitySummary(
        total_channels=total,
        accessible_channels=accessible,
        inaccessible_channels=inaccessible,
        accessible_fraction=float(accessible / total),
        inaccessible_fraction=float(inaccessible / total),
    )


def select_accessible_channels(
    observations: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Select accessible channels along the final array dimension.

    For an observation array with shape (..., channels), the result
    has shape (..., accessible_channels).

    Inaccessible channels are excluded rather than replaced by zero.
    """

    data = _as_finite_array(observations, "Observations")

    if data.ndim < 1:
        raise InformationAccessibilityError(
            "Observations must have at least one dimension."
        )

    accessibility = _validate_mask(
        mask,
        data.shape[-1],
    )

    if not np.any(accessibility):
        raise InformationAccessibilityError(
            "At least one observation channel must be accessible."
        )

    return np.array(
        data[..., accessibility],
        copy=True,
    )


def accessible_information_fraction(
    channel_information: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Calculate the fraction of non-negative channel weights accessible.

    This is a weighted accessibility fraction, not Shannon mutual
    information. The weights must be non-negative and have a positive
    total.
    """

    weights = _as_finite_array(
        channel_information,
        "Channel information weights",
    )

    if weights.ndim != 1:
        raise InformationAccessibilityError(
            "Channel information weights must be one-dimensional."
        )

    if np.any(weights < 0.0):
        raise InformationAccessibilityError(
            "Channel information weights cannot be negative."
        )

    accessibility = _validate_mask(
        mask,
        weights.size,
    )

    total = float(np.sum(weights))

    if total <= 0.0:
        raise InformationAccessibilityError(
            "Total information weight must be positive."
        )

    available = float(np.sum(weights[accessibility]))

    return float(available / total)


def shannon_entropy(
    probabilities: np.ndarray,
    *,
    base: float = 2.0,
) -> float:
    """
    Calculate Shannon entropy for a discrete probability distribution.

    H(X) = -sum_i p_i log_base(p_i)

    Zero-probability terms contribute zero.
    """

    p = _as_finite_array(
        probabilities,
        "Probabilities",
    )

    if p.ndim != 1:
        raise InformationAccessibilityError(
            "Probabilities must be one-dimensional."
        )

    if np.any(p < 0.0):
        raise InformationAccessibilityError(
            "Probabilities cannot be negative."
        )

    total = float(np.sum(p))

    if not np.isclose(total, 1.0, rtol=1e-10, atol=1e-12):
        raise InformationAccessibilityError(
            "Probabilities must sum to one."
        )

    logarithm_base = float(base)

    if (
        not np.isfinite(logarithm_base)
        or logarithm_base <= 0.0
        or np.isclose(logarithm_base, 1.0)
    ):
        raise InformationAccessibilityError(
            "Logarithm base must be positive and different from one."
        )

    positive = p > 0.0

    entropy = -np.sum(
        p[positive] * np.log(p[positive])
    ) / np.log(logarithm_base)

    return float(entropy)


def compare_information_distributions(
    reference_probabilities: np.ndarray,
    accessible_probabilities: np.ndarray,
    *,
    base: float = 2.0,
) -> InformationLossResult:
    """
    Compare entropies of two discrete distributions.

    The difference is defined as:

        H(reference) - H(accessible)

    This quantity is an entropy difference, not generally mutual
    information or a guaranteed measure of lost information.
    """

    reference = _as_finite_array(
        reference_probabilities,
        "Reference probabilities",
    )

    accessible = _as_finite_array(
        accessible_probabilities,
        "Accessible probabilities",
    )

    if reference.shape != accessible.shape:
        raise InformationAccessibilityError(
            "Reference and accessible distributions must have "
            "the same shape."
        )

    reference_entropy = shannon_entropy(
        reference,
        base=base,
    )

    accessible_entropy = shannon_entropy(
        accessible,
        base=base,
    )

    difference = reference_entropy - accessible_entropy

    if reference_entropy > 0.0:
        normalized = difference / reference_entropy
    else:
        normalized = None

    return InformationLossResult(
        reference_entropy=reference_entropy,
        accessible_entropy=accessible_entropy,
        entropy_difference=float(difference),
        normalized_entropy_difference=(
            None if normalized is None else float(normalized)
        ),
    )


def _run_self_tests() -> None:
    """Run basic analytical consistency checks."""

    mask = np.array(
        [True, False, True, False],
        dtype=bool,
    )

    summary = summarize_accessibility(mask)

    assert summary.total_channels == 4
    assert summary.accessible_channels == 2
    assert summary.inaccessible_channels == 2
    assert np.isclose(summary.accessible_fraction, 0.5)

    observations = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ]
    )

    selected = select_accessible_channels(
        observations,
        mask,
    )

    assert selected.shape == (2, 2)
    assert np.allclose(
        selected,
        np.array([[1.0, 3.0], [5.0, 7.0]]),
    )

    fraction = accessible_information_fraction(
        np.array([1.0, 2.0, 3.0, 4.0]),
        mask,
    )

    assert np.isclose(fraction, 0.4)

    # Uniform distribution over four states: entropy = 2 bits.
    uniform = np.full(4, 0.25)

    assert np.isclose(
        shannon_entropy(uniform),
        2.0,
    )

    # Deterministic distribution: entropy = 0.
    deterministic = np.array([1.0, 0.0, 0.0])

    assert np.isclose(
        shannon_entropy(deterministic),
        0.0,
    )

    comparison = compare_information_distributions(
        reference_probabilities=np.array([0.5, 0.5]),
        accessible_probabilities=np.array([1.0, 0.0]),
    )

    assert np.isclose(comparison.reference_entropy, 1.0)
    assert np.isclose(comparison.accessible_entropy, 0.0)
    assert np.isclose(comparison.entropy_difference, 1.0)
    assert np.isclose(
        comparison.normalized_entropy_difference,
        1.0,
    )

    invalid_calls = (
        lambda: summarize_accessibility(
            np.array([1, 0, 1])
        ),
        lambda: select_accessible_channels(
            np.ones((2, 3)),
            np.array([True, False]),
        ),
        lambda: accessible_information_fraction(
            np.array([1.0, -1.0]),
            np.array([True, False]),
        ),
        lambda: shannon_entropy(
            np.array([0.2, 0.2])
        ),
        lambda: shannon_entropy(
            np.array([0.5, 0.5]),
            base=1.0,
        ),
        lambda: compare_information_distributions(
            np.array([0.5, 0.5]),
            np.array([1.0, 0.0, 0.0]),
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except InformationAccessibilityError:
            pass
        else:
            raise AssertionError(
                "Invalid information-accessibility input was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("information_accessibility.py: self-tests passed.")
