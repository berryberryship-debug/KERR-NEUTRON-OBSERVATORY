
"""
Physical validity diagnostics for numerical models.

This module checks explicitly declared physical constraints on
parameters and numerical observables.

It provides:
- finite-value validation;
- positivity and non-negativity checks;
- bounded-interval checks;
- unit-interval checks;
- structured validity reports.

Important
---------
Passing these checks does not establish that a model is physically
correct. It only establishes compatibility with the constraints
provided to this diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np


class PhysicalStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    INDETERMINATE = "indeterminate"


class ConstraintType(str, Enum):
    FINITE = "finite"
    POSITIVE = "positive"
    NON_NEGATIVE = "non_negative"
    UNIT_INTERVAL = "unit_interval"
    BOUNDED = "bounded"


@dataclass(frozen=True)
class PhysicalConstraint:
    """A physical constraint applied to one named quantity."""

    name: str
    constraint_type: ConstraintType
    lower: float | None = None
    upper: float | None = None
    inclusive: bool = True

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Constraint name must be a non-empty string.")

        if not isinstance(self.constraint_type, ConstraintType):
            raise TypeError(
                "constraint_type must be a ConstraintType."
            )

        if not isinstance(self.inclusive, bool):
            raise TypeError("inclusive must be a boolean.")

        if self.constraint_type is ConstraintType.BOUNDED:
            if self.lower is None or self.upper is None:
                raise ValueError(
                    "Bounded constraints require lower and upper values."
                )

            lower = _finite_real(self.lower, "lower")
            upper = _finite_real(self.upper, "upper")

            if lower > upper:
                raise ValueError(
                    "The lower bound cannot exceed the upper bound."
                )

        elif self.lower is not None or self.upper is not None:
            raise ValueError(
                "lower and upper are only supported for BOUNDED constraints."
            )


@dataclass(frozen=True)
class ConstraintResult:
    """Evaluation result for a single constraint."""

    name: str
    status: PhysicalStatus
    value: float | None
    constraint_type: ConstraintType
    explanation: str


@dataclass(frozen=True)
class PhysicalValidityReport:
    """Aggregated physical validity report."""

    status: PhysicalStatus
    results: tuple[ConstraintResult, ...]
    valid_count: int
    invalid_count: int
    indeterminate_count: int
    reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return self.status is PhysicalStatus.VALID


def _finite_real(value: object, name: str) -> float:
    """Validate and convert a finite real scalar."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real scalar, not a boolean.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a real scalar.")

    converted = float(value)

    if not np.isfinite(converted):
        raise ValueError(f"{name} must be finite.")

    return converted


def _extract_scalar(
    values: Mapping[str, object],
    name: str,
) -> tuple[float | None, str | None]:
    """Extract one finite scalar without propagating conversion errors."""

    if name not in values:
        return None, "The quantity is missing."

    raw_value = values[name]

    try:
        array = np.asarray(raw_value)

        if array.ndim != 0:
            return None, "The quantity is not a scalar."

        if np.iscomplexobj(array):
            return None, "Complex values are not supported."

        value = _finite_real(array.item(), name)

    except (TypeError, ValueError, OverflowError) as exc:
        return None, str(exc)

    return value, None


def evaluate_constraint(
    value: float,
    constraint: PhysicalConstraint,
) -> ConstraintResult:
    """Evaluate one constraint against a finite scalar."""

    constraint.validate()
    numeric_value = _finite_real(value, constraint.name)

    kind = constraint.constraint_type

    if kind is ConstraintType.FINITE:
        return ConstraintResult(
            name=constraint.name,
            status=PhysicalStatus.VALID,
            value=numeric_value,
            constraint_type=kind,
            explanation="The value is finite.",
        )

    if kind is ConstraintType.POSITIVE:
        valid = numeric_value > 0.0

    elif kind is ConstraintType.NON_NEGATIVE:
        valid = numeric_value >= 0.0

    elif kind is ConstraintType.UNIT_INTERVAL:
        valid = 0.0 <= numeric_value <= 1.0

    elif kind is ConstraintType.BOUNDED:
        lower = float(constraint.lower)
        upper = float(constraint.upper)

        if constraint.inclusive:
            valid = lower <= numeric_value <= upper
        else:
            valid = lower < numeric_value < upper

    else:
        raise ValueError(f"Unsupported constraint type: {kind!r}")

    if valid:
        status = PhysicalStatus.VALID
        explanation = "The value satisfies the declared constraint."
    else:
        status = PhysicalStatus.INVALID
        explanation = "The value violates the declared constraint."

    return ConstraintResult(
        name=constraint.name,
        status=status,
        value=numeric_value,
        constraint_type=kind,
        explanation=explanation,
    )


def evaluate_physical_validity(
    values: Mapping[str, object],
    constraints: tuple[PhysicalConstraint, ...]
    | list[PhysicalConstraint],
) -> PhysicalValidityReport:
    """
    Evaluate a collection of declared physical constraints.

    Parameters
    ----------
    values:
        Mapping from quantity names to scalar numerical values.

    constraints:
        Constraints to evaluate. Every constraint name must refer
        to a corresponding key in values.

    Returns
    -------
    PhysicalValidityReport
        Aggregated status and individual constraint results.

    Status precedence
    -----------------
    INVALID:
        At least one constraint is violated.

    INDETERMINATE:
        No constraint is violated, but at least one quantity is
        missing or cannot be evaluated.

    VALID:
        Every declared constraint is satisfied.
    """

    if not isinstance(values, Mapping):
        raise TypeError("values must be a mapping.")

    if not isinstance(constraints, (tuple, list)):
        raise TypeError("constraints must be a tuple or list.")

    results: list[ConstraintResult] = []
    reasons: list[str] = []

    seen_names: set[str] = set()

    for constraint in constraints:
        if not isinstance(constraint, PhysicalConstraint):
            raise TypeError(
                "Every item in constraints must be a PhysicalConstraint."
            )

        constraint.validate()

        if constraint.name in seen_names:
            raise ValueError(
                f"Duplicate constraint name: {constraint.name!r}"
            )

        seen_names.add(constraint.name)

        value, extraction_error = _extract_scalar(
            values,
            constraint.name,
        )

        if extraction_error is not None:
            results.append(
                ConstraintResult(
                    name=constraint.name,
                    status=PhysicalStatus.INDETERMINATE,
                    value=None,
                    constraint_type=constraint.constraint_type,
                    explanation=extraction_error,
                )
            )
            reasons.append(
                f"{constraint.name}: {extraction_error}"
            )
            continue

        result = evaluate_constraint(value, constraint)
        results.append(result)

        if result.status is PhysicalStatus.INVALID:
            reasons.append(
                f"{constraint.name}: {result.explanation}"
            )

    valid_count = sum(
        result.status is PhysicalStatus.VALID
        for result in results
    )

    invalid_count = sum(
        result.status is PhysicalStatus.INVALID
        for result in results
    )

    indeterminate_count = sum(
        result.status is PhysicalStatus.INDETERMINATE
        for result in results
    )

    if invalid_count:
        status = PhysicalStatus.INVALID
    elif indeterminate_count:
        status = PhysicalStatus.INDETERMINATE
    else:
        status = PhysicalStatus.VALID

    if not constraints:
        status = PhysicalStatus.INDETERMINATE
        reasons.append(
            "No physical constraints were provided."
        )

    if status is PhysicalStatus.VALID:
        reasons.append(
            "All declared physical constraints are satisfied."
        )

    return PhysicalValidityReport(
        status=status,
        results=tuple(results),
        valid_count=int(valid_count),
        invalid_count=int(invalid_count),
        indeterminate_count=int(indeterminate_count),
        reasons=tuple(reasons),
    )


def standard_constraints() -> tuple[PhysicalConstraint, ...]:
    """
    Return a small set of generic constraints.

    These are examples, not universal physical laws.
    Apply them only to quantities whose definitions justify them.
    """

    return (
        PhysicalConstraint(
            name="mass",
            constraint_type=ConstraintType.POSITIVE,
        ),
        PhysicalConstraint(
            name="radius",
            constraint_type=ConstraintType.POSITIVE,
        ),
        PhysicalConstraint(
            name="probability",
            constraint_type=ConstraintType.UNIT_INTERVAL,
        ),
    )


def self_test() -> None:
    """Run basic physical validity tests."""

    constraints = [
        PhysicalConstraint(
            name="mass",
            constraint_type=ConstraintType.POSITIVE,
        ),
        PhysicalConstraint(
            name="radius",
            constraint_type=ConstraintType.POSITIVE,
        ),
        PhysicalConstraint(
            name="probability",
            constraint_type=ConstraintType.UNIT_INTERVAL,
        ),
        PhysicalConstraint(
            name="spin",
            constraint_type=ConstraintType.BOUNDED,
            lower=-1.0,
            upper=1.0,
        ),
    ]

    valid_report = evaluate_physical_validity(
        values={
            "mass": 1.4,
            "radius": 12.0,
            "probability": 0.5,
            "spin": 0.8,
        },
        constraints=constraints,
    )

    assert valid_report.status is PhysicalStatus.VALID
    assert valid_report.valid_count == 4

    invalid_report = evaluate_physical_validity(
        values={
            "mass": -1.0,
            "radius": 12.0,
            "probability": 1.2,
            "spin": 0.8,
        },
        constraints=constraints,
    )

    assert invalid_report.status is PhysicalStatus.INVALID
    assert invalid_report.invalid_count == 2

    missing_report = evaluate_physical_validity(
        values={
            "mass": 1.4,
            "radius": 12.0,
        },
        constraints=constraints,
    )

    assert missing_report.status is PhysicalStatus.INDETERMINATE
    assert missing_report.indeterminate_count == 2

    # Invalidity takes precedence over missing data.
    mixed_report = evaluate_physical_validity(
        values={
            "mass": -1.0,
        },
        constraints=constraints,
    )

    assert mixed_report.status is PhysicalStatus.INVALID

    # Empty constraints are indeterminate.
    empty_report = evaluate_physical_validity(
        values={},
        constraints=[],
    )

    assert empty_report.status is PhysicalStatus.INDETERMINATE

    # Exclusive interval.
    exclusive = PhysicalConstraint(
        name="parameter",
        constraint_type=ConstraintType.BOUNDED,
        lower=0.0,
        upper=1.0,
        inclusive=False,
    )

    assert (
        evaluate_constraint(0.5, exclusive).status
        is PhysicalStatus.VALID
    )
    assert (
        evaluate_constraint(0.0, exclusive).status
        is PhysicalStatus.INVALID
    )

    # Non-scalar values are indeterminate in aggregate evaluation.
    nonscalar_report = evaluate_physical_validity(
        values={"mass": np.array([1.0, 2.0])},
        constraints=[
            PhysicalConstraint(
                name="mass",
                constraint_type=ConstraintType.POSITIVE,
            )
        ],
    )

    assert (
        nonscalar_report.status
        is PhysicalStatus.INDETERMINATE
    )

    # Duplicate constraint names are rejected.
    try:
        evaluate_physical_validity(
            values={"mass": 1.0},
            constraints=[
                PhysicalConstraint(
                    name="mass",
                    constraint_type=ConstraintType.POSITIVE,
                ),
                PhysicalConstraint(
                    name="mass",
                    constraint_type=ConstraintType.FINITE,
                ),
            ],
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Duplicate constraint names should raise ValueError."
        )

    # Invalid bounded interval.
    try:
        PhysicalConstraint(
            name="x",
            constraint_type=ConstraintType.BOUNDED,
            lower=2.0,
            upper=1.0,
        ).validate()
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Reversed bounds should raise ValueError."
        )


if __name__ == "__main__":
    self_test()
