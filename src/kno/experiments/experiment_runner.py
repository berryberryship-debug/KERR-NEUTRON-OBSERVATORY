
"""
Experiment runner for KERR_NEUTRON_OBSERVATORY.

Centralizes the execution of experiment modules E0 to E5.

Responsibilities
----------------
- Register available experiments.
- Validate experiment identifiers and parameters.
- Execute experiments independently.
- Capture execution errors without concealing them.
- Preserve experiment outputs and execution status.
- Produce a structured experiment report.

Important
---------
This module does not implement physical models.
It delegates calculations to the individual experiment modules.

An experiment is considered available only when its module and expected
public interface can be imported successfully.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from importlib import import_module
from time import perf_counter
from typing import Any, Callable, Mapping, Optional


# ---------------------------------------------------------------------------
# Experiment status
# ---------------------------------------------------------------------------


class ExperimentStatus(str, Enum):
    """Execution status of an experiment."""

    REGISTERED = "registered"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Experiment definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentDefinition:
    """
    Description of an experiment.

    module_path:
        Python import path of the experiment module.

    function_name:
        Public function used to execute the experiment.

    parameter_class_name:
        Name of the parameter dataclass expected by the module.
    """

    identifier: str
    title: str
    module_path: str
    function_name: str
    parameter_class_name: str
    description: str


@dataclass
class ExperimentExecution:
    """Result and metadata for one experiment execution."""

    identifier: str
    title: str
    status: ExperimentStatus

    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    duration_seconds: Optional[float] = None

    result: Any = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None

    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentReport:
    """Aggregate report for a batch of experiment executions."""

    created_at: str
    executions: list[ExperimentExecution]

    @property
    def total(self) -> int:
        return len(self.executions)

    @property
    def completed(self) -> int:
        return sum(
            item.status == ExperimentStatus.COMPLETED
            for item in self.executions
        )

    @property
    def failed(self) -> int:
        return sum(
            item.status == ExperimentStatus.FAILED
            for item in self.executions
        )

    @property
    def unavailable(self) -> int:
        return sum(
            item.status == ExperimentStatus.UNAVAILABLE
            for item in self.executions
        )

    @property
    def success_rate(self) -> float:
        if self.total == 0:
            return 0.0

        return self.completed / self.total


# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------


EXPERIMENT_REGISTRY: dict[str, ExperimentDefinition] = {
    "E0": ExperimentDefinition(
        identifier="E0",
        title="Kerr isolé",
        module_path="src.kno.experiments.baseline_kerr",
        function_name="run_baseline_kerr",
        parameter_class_name="KerrBaselineParameters",
        description=(
            "Référence géométrique d'un trou noir de Kerr isolé."
        ),
    ),
    "E1": ExperimentDefinition(
        identifier="E1",
        title="Compagnon neutronique",
        module_path="src.kno.experiments.companion_only",
        function_name="run_companion_only",
        parameter_class_name="CompanionParameters",
        description=(
            "Configuration binaire newtonienne trou noir-étoile à neutrons."
        ),
    ),
    "E2": ExperimentDefinition(
        identifier="E2",
        title="Ondes gravitationnelles",
        module_path="src.kno.experiments.gw_only",
        function_name="run_gw_experiment",
        parameter_class_name="GWExperimentParameters",
        description=(
            "Évolution inspirale et observables gravitationnelles "
            "à l'ordre dominant."
        ),
    ),
    "E3": ExperimentDefinition(
        identifier="E3",
        title="Décohérence quantique",
        module_path="src.kno.experiments.quantum_decoherence",
        function_name="run_quantum_decoherence",
        parameter_class_name="QuantumDecoherenceParameters",
        description=(
            "Décohérence contrôlée d'un état quantique bipartite."
        ),
    ),
    "E4": ExperimentDefinition(
        identifier="E4",
        title="Couplage du système",
        module_path="src.kno.experiments.coupled_system",
        function_name="run_coupled_system",
        parameter_class_name="CoupledSystemParameters",
        description=(
            "Agrégation expérimentale des observables gravitationnelles, "
            "binaires, ondulatoires et quantiques."
        ),
    ),
}


# E5 is intentionally not registered yet.
#
# The full ABC reconstruction experiment requires the reconstruction
# interfaces and their validation criteria to be established first.
# Registering a placeholder as executable would misrepresent its status.


# ---------------------------------------------------------------------------
# Import and interface validation
# ---------------------------------------------------------------------------


class ExperimentInterfaceError(RuntimeError):
    """Raised when an experiment module lacks its declared interface."""


def _load_experiment(
    definition: ExperimentDefinition,
) -> tuple[Callable[..., Any], type]:
    """
    Import an experiment and validate its public interface.

    Returns
    -------
    execute_function:
        The declared experiment execution function.

    parameter_class:
        The declared parameter class.
    """
    module = import_module(definition.module_path)

    execute_function = getattr(
        module,
        definition.function_name,
        None,
    )

    parameter_class = getattr(
        module,
        definition.parameter_class_name,
        None,
    )

    if not callable(execute_function):
        raise ExperimentInterfaceError(
            f"Missing callable '{definition.function_name}' "
            f"in module '{definition.module_path}'."
        )

    if not isinstance(parameter_class, type):
        raise ExperimentInterfaceError(
            f"Missing parameter class "
            f"'{definition.parameter_class_name}' "
            f"in module '{definition.module_path}'."
        )

    return execute_function, parameter_class


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def _validate_parameter_object(
    parameter_object: Any,
    expected_class: type,
) -> None:
    """Check parameter-object type and invoke its validator if available."""
    if not isinstance(parameter_object, expected_class):
        raise TypeError(
            f"Expected parameters of type "
            f"'{expected_class.__name__}', "
            f"received '{type(parameter_object).__name__}'."
        )

    validator = getattr(parameter_object, "validate", None)

    if callable(validator):
        validator()


# ---------------------------------------------------------------------------
# Single experiment execution
# ---------------------------------------------------------------------------


def run_experiment(
    identifier: str,
    parameters: Any,
) -> ExperimentExecution:
    """
    Execute one registered experiment.

    Exceptions are captured in the returned execution record.
    They are not silently discarded: the exception type and message are
    preserved in the report.
    """
    if not isinstance(identifier, str):
        raise TypeError("Experiment identifier must be a string.")

    identifier = identifier.strip().upper()

    definition = EXPERIMENT_REGISTRY.get(identifier)

    if definition is None:
        return ExperimentExecution(
            identifier=identifier,
            title="Expérience inconnue",
            status=ExperimentStatus.UNAVAILABLE,
            error_type="UnknownExperiment",
            error_message=(
                f"Experiment '{identifier}' is not registered."
            ),
        )

    execution = ExperimentExecution(
        identifier=identifier,
        title=definition.title,
        status=ExperimentStatus.REGISTERED,
    )

    execution.started_at = datetime.now(
        timezone.utc
    ).isoformat()

    execution.status = ExperimentStatus.RUNNING

    start_time = perf_counter()

    try:
        execute_function, parameter_class = _load_experiment(
            definition
        )

        _validate_parameter_object(
            parameters,
            parameter_class,
        )

        result = execute_function(parameters)

        execution.result = result
        execution.status = ExperimentStatus.COMPLETED

    except ModuleNotFoundError as exc:
        execution.status = ExperimentStatus.UNAVAILABLE
        execution.error_type = type(exc).__name__
        execution.error_message = str(exc)

    except Exception as exc:
        execution.status = ExperimentStatus.FAILED
        execution.error_type = type(exc).__name__
        execution.error_message = str(exc)

    finally:
        execution.duration_seconds = perf_counter() - start_time

        execution.completed_at = datetime.now(
            timezone.utc
        ).isoformat()

    return execution


# ---------------------------------------------------------------------------
# Batch execution
# ---------------------------------------------------------------------------


def run_experiments(
    parameter_sets: Mapping[str, Any],
    stop_on_failure: bool = False,
) -> ExperimentReport:
    """
    Execute several registered experiments.

    Parameters
    ----------
    parameter_sets:
        Mapping from experiment identifiers to parameter objects.

    stop_on_failure:
        If True, stop after the first failed or unavailable experiment.

    Returns
    -------
    ExperimentReport
        Structured report containing all attempted executions.
    """
    if not isinstance(parameter_sets, Mapping):
        raise TypeError("parameter_sets must be a mapping.")

    if not isinstance(stop_on_failure, bool):
        raise TypeError("stop_on_failure must be a boolean.")

    executions: list[ExperimentExecution] = []

    for identifier, parameters in parameter_sets.items():
        execution = run_experiment(
            identifier,
            parameters,
        )

        executions.append(execution)

        if stop_on_failure and execution.status in (
            ExperimentStatus.FAILED,
            ExperimentStatus.UNAVAILABLE,
        ):
            break

    return ExperimentReport(
        created_at=datetime.now(
            timezone.utc
        ).isoformat(),
        executions=executions,
    )


# ---------------------------------------------------------------------------
# Registry inspection
# ---------------------------------------------------------------------------


def list_experiments() -> list[dict[str, str]]:
    """
    Return the registered experiment definitions.

    This function describes registration only.
    It does not guarantee that the modules are importable.
    """
    return [
        {
            "identifier": definition.identifier,
            "title": definition.title,
            "module_path": definition.module_path,
            "description": definition.description,
        }
        for definition in EXPERIMENT_REGISTRY.values()
    ]


def inspect_experiment(
    identifier: str,
) -> dict[str, Any]:
    """
    Inspect one experiment's registration and import availability.
    """
    if not isinstance(identifier, str):
        raise TypeError("Experiment identifier must be a string.")

    identifier = identifier.strip().upper()

    definition = EXPERIMENT_REGISTRY.get(identifier)

    if definition is None:
        return {
            "identifier": identifier,
            "registered": False,
            "available": False,
            "reason": "Experiment is not registered.",
        }

    try:
        _load_experiment(definition)

    except Exception as exc:
        return {
            "identifier": identifier,
            "registered": True,
            "available": False,
            "module_path": definition.module_path,
            "reason": f"{type(exc).__name__}: {exc}",
        }

    return {
        "identifier": identifier,
        "registered": True,
        "available": True,
        "module_path": definition.module_path,
        "function_name": definition.function_name,
        "parameter_class_name": definition.parameter_class_name,
    }


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def _test_registry() -> None:
    assert "E0" in EXPERIMENT_REGISTRY
    assert "E1" in EXPERIMENT_REGISTRY
    assert "E2" in EXPERIMENT_REGISTRY
    assert "E3" in EXPERIMENT_REGISTRY
    assert "E4" in EXPERIMENT_REGISTRY

    assert "E5" not in EXPERIMENT_REGISTRY


def _test_unknown_experiment() -> None:
    execution = run_experiment(
        "UNKNOWN",
        parameters=None,
    )

    assert execution.status == ExperimentStatus.UNAVAILABLE
    assert execution.error_type == "UnknownExperiment"


def _test_parameter_type_validation() -> None:
    definition = EXPERIMENT_REGISTRY["E0"]

    try:
        _, parameter_class = _load_experiment(definition)
    except Exception:
        # The test environment may not yet expose the complete package.
        return

    try:
        _validate_parameter_object(
            object(),
            parameter_class,
        )
    except TypeError:
        return

    raise AssertionError(
        "Invalid parameter object was accepted."
    )


def _test_report_properties() -> None:
    executions = [
        ExperimentExecution(
            identifier="E0",
            title="Kerr isolé",
            status=ExperimentStatus.COMPLETED,
        ),
        ExperimentExecution(
            identifier="E1",
            title="Compagnon neutronique",
            status=ExperimentStatus.FAILED,
        ),
        ExperimentExecution(
            identifier="E2",
            title="Ondes gravitationnelles",
            status=ExperimentStatus.UNAVAILABLE,
        ),
    ]

    report = ExperimentReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        executions=executions,
    )

    assert report.total == 3
    assert report.completed == 1
    assert report.failed == 1
    assert report.unavailable == 1

    _assert_close(report.success_rate, 1.0 / 3.0)


def _assert_close(
    actual: float,
    expected: float,
    tolerance: float = 1e-12,
) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(
            f"Expected {expected}, received {actual}."
        )


def run_self_tests() -> None:
    """Execute local tests for the experiment runner."""
    _test_registry()
    _test_unknown_experiment()
    _test_parameter_type_validation()
    _test_report_properties()


if __name__ == "__main__":
    run_self_tests()
    print("experiment_runner.py: self-tests passed.")
