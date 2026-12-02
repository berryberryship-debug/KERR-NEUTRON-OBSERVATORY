
"""
Reliability thresholds for reconstructed observables in
KERR_NEUTRON_OBSERVATORY.

This module evaluates whether a reconstruction satisfies a set
of predefined numerical acceptance criteria.

It distinguishes three outcomes:

- ACCEPTED: all required measurements satisfy their thresholds;
- REJECTED: at least one measured criterion violates its threshold;
- INDETERMINATE: one or more required measurements are unavailable
  or invalid, and no measured criterion has already caused rejection.

The thresholds are protocol parameters. They must be justified
and fixed before evaluating the reconstruction.

They are not universal physical constants and do not establish
physical validity, causal consistency, or experimental certainty.

Conventions
-----------
- RMSE is non-negative.
- Relative error is non-negative.
- Accessible fraction belongs to [0, 1].
- SNR is non-negative.
- Maximum-error thresholds are inclusive.
- Minimum-acceptance thresholds are inclusive.
- Missing or non-finite measurements cannot establish acceptance.
- A measured threshold violation takes precedence over missing data.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class ReliabilityThresholdError(ValueError):
    """Raised when threshold definitions are invalid."""


class ReliabilityStatus(str, Enum):
    """Possible outcomes of a reliability evaluation."""

    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INDETERMINATE = "INDETERMINATE"


@dataclass(frozen=True, slots=True)
class ReliabilityThreshold:
    """
    Numerical acceptance criteria for a reconstruction.

    Parameters
    ----------
    maximum_rmse:
        Maximum permitted root mean square error.

    maximum_relative_error:
        Optional maximum permitted relative error.

    minimum_accessible_fraction:
        Optional minimum fraction of accessible channels.

    minimum_snr:
        Optional minimum signal-to-noise ratio.

    A criterion is required only when its corresponding threshold
    is defined. Missing measurements for required criteria produce
    an INDETERMINATE outcome unless another measured criterion
    already produces a rejection.
    """

    maximum_rmse: float
    maximum_relative_error: float | None = None
    minimum_accessible_fraction: float | None = None
    minimum_snr: float | None = None

    def __post_init__(self) -> None:
        self._validate_non_negative(
            self.maximum_rmse,
            "maximum_rmse",
            allow_none=False,
        )

        self._validate_non_negative(
            self.maximum_relative_error,
            "maximum_relative_error",
        )

        self._validate_fraction(
            self.minimum_accessible_fraction,
            "minimum_accessible_fraction",
        )

        self._validate_non_negative(
            self.minimum_snr,
            "minimum_snr",
        )

    @staticmethod
    def _validate_non_negative(
        value: float | None,
        name: str,
        *,
        allow_none: bool = True,
    ) -> None:
        if value is None:
            if allow_none:
                return

            raise ReliabilityThresholdError(
                f"{name} is required."
            )

        if isinstance(value, bool):
            raise ReliabilityThresholdError(
                f"{name} must be a finite non-negative number."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ReliabilityThresholdError(
                f"{name} must be a finite non-negative number."
            ) from exc

        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise ReliabilityThresholdError(
                f"{name} must be a finite non-negative number."
            )

    @staticmethod
    def _validate_fraction(
        value: float | None,
        name: str,
    ) -> None:
        if value is None:
            return

        if isinstance(value, bool):
            raise ReliabilityThresholdError(
                f"{name} must belong to [0, 1]."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ReliabilityThresholdError(
                f"{name} must belong to [0, 1]."
            ) from exc

        if (
            not math.isfinite(numeric_value)
            or not 0.0 <= numeric_value <= 1.0
        ):
            raise ReliabilityThresholdError(
                f"{name} must belong to [0, 1]."
            )


@dataclass(frozen=True, slots=True)
class ReliabilityEvaluation:
    """Result of a reconstruction reliability evaluation."""

    status: ReliabilityStatus
    reasons: tuple[str, ...]
    checked_criteria: tuple[str, ...]
    missing_criteria: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        """Return True only when all required criteria are satisfied."""

        return self.status is ReliabilityStatus.ACCEPTED


def _read_measurement(
    value: float | None,
    name: str,
) -> tuple[float | None, str | None]:
    """
    Validate a measurement without converting invalid values
    into apparently valid numerical results.

    None and non-finite values are treated as unavailable.
    Negative measurements are treated as invalid.
    """

    if value is None:
        return None, f"{name} is missing."

    if isinstance(value, bool):
        return None, f"{name} is invalid."

    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, f"{name} is invalid."

    if not math.isfinite(numeric_value):
        return None, f"{name} is non-finite."

    if numeric_value < 0.0:
        return None, f"{name} cannot be negative."

    return numeric_value, None


def evaluate_reliability(
    thresholds: ReliabilityThreshold,
    *,
    rmse: float | None,
    relative_error: float | None = None,
    accessible_fraction: float | None = None,
    snr: float | None = None,
) -> ReliabilityEvaluation:
    """
    Evaluate a reconstruction against predefined thresholds.

    Rejection takes precedence over indeterminacy:
    if an available measurement violates a criterion, the
    reconstruction is REJECTED even if another required
    measurement is missing.

    Otherwise, missing or invalid required measurements produce
    INDETERMINATE.

    All configured thresholds must be satisfied for ACCEPTED.
    """

    if not isinstance(thresholds, ReliabilityThreshold):
        raise ReliabilityThresholdError(
            "thresholds must be a ReliabilityThreshold instance."
        )

    reasons: list[str] = []
    checked: list[str] = []
    missing: list[str] = []
    rejected = False

    # RMSE is always a required measurement.
    measured_rmse, rmse_error = _read_measurement(
        rmse,
        "RMSE",
    )

    if rmse_error is not None:
        missing.append("rmse")
        reasons.append(rmse_error)
    else:
        checked.append("rmse")

        if measured_rmse > thresholds.maximum_rmse:
            rejected = True
            reasons.append(
                "RMSE exceeds the maximum permitted threshold."
            )

    # Relative error is checked only when configured.
    if thresholds.maximum_relative_error is not None:
        measured_relative, relative_error_message = (
            _read_measurement(
                relative_error,
                "Relative error",
            )
        )

        if relative_error_message is not None:
            missing.append("relative_error")
            reasons.append(relative_error_message)
        else:
            checked.append("relative_error")

            if (
                measured_relative
                > thresholds.maximum_relative_error
            ):
                rejected = True
                reasons.append(
                    "Relative error exceeds the maximum permitted threshold."
                )

    # Accessible fraction is checked only when configured.
    if thresholds.minimum_accessible_fraction is not None:
        measured_accessible, accessible_error = _read_measurement(
            accessible_fraction,
            "Accessible fraction",
        )

        if accessible_error is not None:
            missing.append("accessible_fraction")
            reasons.append(accessible_error)
        elif measured_accessible > 1.0:
            missing.append("accessible_fraction")
            reasons.append(
                "Accessible fraction must belong to [0, 1]."
            )
        else:
            checked.append("accessible_fraction")

            if (
                measured_accessible
                < thresholds.minimum_accessible_fraction
            ):
                rejected = True
                reasons.append(
                    "Accessible fraction is below the minimum permitted threshold."
                )

    # SNR is checked only when configured.
    if thresholds.minimum_snr is not None:
        measured_snr, snr_error = _read_measurement(
            snr,
            "SNR",
        )

        if snr_error is not None:
            missing.append("snr")
            reasons.append(snr_error)
        else:
            checked.append("snr")

            if measured_snr < thresholds.minimum_snr:
                rejected = True
                reasons.append(
                    "SNR is below the minimum permitted threshold."
                )

    if rejected:
        status = ReliabilityStatus.REJECTED

    elif missing:
        status = ReliabilityStatus.INDETERMINATE

    else:
        status = ReliabilityStatus.ACCEPTED
        reasons.append(
            "All configured reliability criteria are satisfied."
        )

    return ReliabilityEvaluation(
        status=status,
        reasons=tuple(reasons),
        checked_criteria=tuple(checked),
        missing_criteria=tuple(missing),
    )


def _run_self_tests() -> None:
    """Run analytical and numerical consistency checks."""

    # All configured criteria satisfied.
    thresholds = ReliabilityThreshold(
        maximum_rmse=0.10,
        maximum_relative_error=0.05,
        minimum_accessible_fraction=0.80,
        minimum_snr=10.0,
    )

    accepted = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=0.02,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert accepted.status is ReliabilityStatus.ACCEPTED
    assert accepted.accepted
    assert not accepted.missing_criteria

    # Excessive RMSE must cause rejection.
    excessive_error = evaluate_reliability(
        thresholds,
        rmse=0.20,
        relative_error=0.02,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert excessive_error.status is ReliabilityStatus.REJECTED

    # Insufficient accessible fraction must cause rejection.
    insufficient_access = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=0.02,
        accessible_fraction=0.50,
        snr=15.0,
    )

    assert insufficient_access.status is ReliabilityStatus.REJECTED

    # Missing required data must produce an indeterminate result.
    missing_data = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=None,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert missing_data.status is ReliabilityStatus.INDETERMINATE
    assert "relative_error" in missing_data.missing_criteria

    # A measured rejection takes precedence over missing data.
    rejection_with_missing_data = evaluate_reliability(
        thresholds,
        rmse=0.20,
        relative_error=None,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert (
        rejection_with_missing_data.status
        is ReliabilityStatus.REJECTED
    )

    # Threshold boundaries are inclusive.
    boundary = evaluate_reliability(
        thresholds,
        rmse=0.10,
        relative_error=0.05,
        accessible_fraction=0.80,
        snr=10.0,
    )

    assert boundary.status is ReliabilityStatus.ACCEPTED

    # Non-finite measurements cannot establish acceptance.
    non_finite = evaluate_reliability(
        thresholds,
        rmse=float("nan"),
        relative_error=0.02,
        accessible_fraction=0.90,
        snr=float("inf"),
    )

    assert non_finite.status is ReliabilityStatus.INDETERMINATE
    assert "rmse" in non_finite.missing_criteria
    assert "snr" in non_finite.missing_criteria

    # An accessible fraction outside its domain is unavailable.
    invalid_fraction = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=0.02,
        accessible_fraction=1.2,
        snr=15.0,
    )

    assert (
        invalid_fraction.status
        is ReliabilityStatus.INDETERMINATE
    )

    # Optional criteria do not require measurements.
    rmse_only = ReliabilityThreshold(
        maximum_rmse=0.10,
    )

    simple_result = evaluate_reliability(
        rmse_only,
        rmse=0.05,
    )

    assert simple_result.status is ReliabilityStatus.ACCEPTED

    # Invalid threshold definitions must be rejected.
    invalid_thresholds = (
        lambda: ReliabilityThreshold(maximum_rmse=-0.1),
        lambda: ReliabilityThreshold(maximum_rmse=float("nan")),
        lambda: ReliabilityThreshold(
            maximum_rmse=0.1,
            maximum_relative_error=-0.1,
        ),
        lambda: ReliabilityThreshold(
            maximum_rmse=0.1,
            minimum_accessible_fraction=1.1,
        ),
        lambda: ReliabilityThreshold(
            maximum_rmse=0.1,
            minimum_snr=float("inf"),
        ),
    )

    for call in invalid_thresholds:
        try:
            call()
        except ReliabilityThresholdError:
            pass
        else:
            raise AssertionError(
                "Invalid reliability threshold was accepted."
            )


if __name__ == "__main__":
    _run_self_tests()
    print("reliability_threshold.py: self-tests passed.")
