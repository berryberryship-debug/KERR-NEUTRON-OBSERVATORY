
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/reconstruction/reliability_threshold.py

Seuils de fiabilité pour les observables reconstruites dans
KERR_NEUTRON_OBSERVATORY.

Ce module évalue une reconstruction à partir de critères
numériques d'acceptation définis préalablement.

Trois résultats sont possibles :

- ACCEPTED : tous les critères requis sont satisfaits ;
- REJECTED : au moins un critère mesuré viole son seuil ;
- INDETERMINATE : une ou plusieurs mesures requises sont
  indisponibles ou invalides, sans violation mesurée.

Les seuils sont des paramètres du protocole.
Ils doivent être justifiés et fixés avant l'évaluation.

Ils ne constituent pas des constantes physiques universelles
et ne démontrent ni validité physique, ni cohérence causale,
ni certitude expérimentale.

Conventions
-----------
- RMSE >= 0.
- Erreur relative >= 0.
- Fraction accessible dans [0, 1].
- SNR >= 0.
- Les seuils maximum sont inclusifs.
- Les seuils minimum sont inclusifs.
- Une mesure absente ou invalide ne permet pas l'acceptation.
- Une violation mesurée prévaut sur une donnée manquante.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Any


class ReliabilityThresholdError(ValueError):
    """Erreur dans la définition ou l'utilisation des seuils."""


class ReliabilityStatus(str, Enum):
    """Résultats possibles d'une évaluation de fiabilité."""

    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INDETERMINATE = "INDETERMINATE"


def _validate_threshold(
    value: Any,
    name: str,
    *,
    allow_none: bool = True,
    maximum: float | None = None,
) -> float | None:
    """
    Valide et normalise un seuil numérique.

    Les booléens, chaînes, nombres complexes et valeurs non finies
    sont refusés.
    """

    if value is None:
        if allow_none:
            return None
        raise ReliabilityThresholdError(
            f"{name} est obligatoire."
        )

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ReliabilityThresholdError(
            f"{name} doit être un nombre réel."
        )

    numeric = float(value)

    if numeric != numeric or numeric in (float("inf"), float("-inf")):
        raise ReliabilityThresholdError(
            f"{name} doit être fini."
        )

    if numeric < 0.0:
        raise ReliabilityThresholdError(
            f"{name} doit être positif ou nul."
        )

    if maximum is not None and numeric > maximum:
        raise ReliabilityThresholdError(
            f"{name} doit appartenir à [0, {maximum}]."
        )

    return numeric


@dataclass(frozen=True, slots=True)
class ReliabilityThreshold:
    """
    Critères numériques d'acceptation d'une reconstruction.

    Parameters
    ----------
    maximum_rmse:
        Erreur quadratique moyenne maximale autorisée.

    maximum_relative_error:
        Erreur relative maximale facultative.

    minimum_accessible_fraction:
        Fraction minimale de canaux accessibles.

    minimum_snr:
        Rapport signal/bruit minimal.

    Un critère facultatif n'est évalué que si son seuil est défini.
    """

    maximum_rmse: float
    maximum_relative_error: float | None = None
    minimum_accessible_fraction: float | None = None
    minimum_snr: float | None = None

    def __post_init__(self) -> None:
        # Normalisation et validation en une seule opération.
        object.__setattr__(
            self,
            "maximum_rmse",
            _validate_threshold(
                self.maximum_rmse,
                "maximum_rmse",
                allow_none=False,
            ),
        )

        object.__setattr__(
            self,
            "maximum_relative_error",
            _validate_threshold(
                self.maximum_relative_error,
                "maximum_relative_error",
            ),
        )

        object.__setattr__(
            self,
            "minimum_accessible_fraction",
            _validate_threshold(
                self.minimum_accessible_fraction,
                "minimum_accessible_fraction",
                maximum=1.0,
            ),
        )

        object.__setattr__(
            self,
            "minimum_snr",
            _validate_threshold(
                self.minimum_snr,
                "minimum_snr",
            ),
        )


@dataclass(frozen=True, slots=True)
class ReliabilityEvaluation:
    """Résultat immuable d'une évaluation de fiabilité."""

    status: ReliabilityStatus
    reasons: tuple[str, ...]
    checked_criteria: tuple[str, ...]
    missing_criteria: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.status, ReliabilityStatus):
            raise ReliabilityThresholdError(
                "status doit être une valeur de ReliabilityStatus."
            )

        for name in (
            "reasons",
            "checked_criteria",
            "missing_criteria",
        ):
            value = getattr(self, name)

            if not isinstance(value, tuple):
                raise ReliabilityThresholdError(
                    f"{name} doit être un tuple."
                )

            if not all(isinstance(item, str) for item in value):
                raise ReliabilityThresholdError(
                    f"Tous les éléments de {name} doivent être des chaînes."
                )

        if set(self.checked_criteria) & set(self.missing_criteria):
            raise ReliabilityThresholdError(
                "Un critère ne peut pas être simultanément vérifié "
                "et manquant."
            )

    @property
    def accepted(self) -> bool:
        """Indique si l'évaluation est acceptée."""

        return self.status is ReliabilityStatus.ACCEPTED


def _read_measurement(
    value: Any,
    name: str,
) -> tuple[float | None, str | None]:
    """
    Valide une mesure.

    None et les valeurs non finies sont indisponibles.
    Les types non numériques et les valeurs négatives sont invalides.
    """

    if value is None:
        return None, f"{name} is missing."

    if isinstance(value, bool) or not isinstance(value, Real):
        return None, f"{name} is invalid."

    numeric = float(value)

    if numeric != numeric or numeric in (
        float("inf"),
        float("-inf"),
    ):
        return None, f"{name} is non-finite."

    if numeric < 0.0:
        return None, f"{name} cannot be negative."

    return numeric, None


def evaluate_reliability(
    thresholds: ReliabilityThreshold,
    *,
    rmse: float | None,
    relative_error: float | None = None,
    accessible_fraction: float | None = None,
    snr: float | None = None,
) -> ReliabilityEvaluation:
    """
    Évalue une reconstruction par rapport aux seuils prédéfinis.

    Priorité décisionnelle
    ----------------------
    1. REJECTED si au moins une violation mesurée existe.
    2. INDETERMINATE si une mesure requise est absente ou invalide.
    3. ACCEPTED si tous les critères configurés sont satisfaits.
    """

    if not isinstance(thresholds, ReliabilityThreshold):
        raise ReliabilityThresholdError(
            "thresholds doit être une instance de ReliabilityThreshold."
        )

    reasons: list[str] = []
    checked: list[str] = []
    missing: list[str] = []

    rejected = False

    def evaluate_maximum(
        name: str,
        measurement: Any,
        threshold: float | None,
        display_name: str,
    ) -> None:
        nonlocal rejected

        if threshold is None:
            return

        measured, error = _read_measurement(
            measurement,
            display_name,
        )

        if error is not None:
            missing.append(name)
            reasons.append(error)
            return

        checked.append(name)

        if measured > threshold:
            rejected = True
            reasons.append(
                f"{display_name} exceeds the maximum permitted threshold."
            )

    def evaluate_minimum(
        name: str,
        measurement: Any,
        threshold: float | None,
        display_name: str,
    ) -> None:
        nonlocal rejected

        if threshold is None:
            return

        measured, error = _read_measurement(
            measurement,
            display_name,
        )

        if error is not None:
            missing.append(name)
            reasons.append(error)
            return

        # La fraction accessible possède un domaine physique
        # et mathématique spécifique.
        if name == "accessible_fraction" and measured > 1.0:
            missing.append(name)
            reasons.append(
                "Accessible fraction must belong to [0, 1]."
            )
            return

        checked.append(name)

        if measured < threshold:
            rejected = True
            reasons.append(
                f"{display_name} is below the minimum permitted threshold."
            )

    # RMSE : critère toujours obligatoire.
    evaluate_maximum(
        "rmse",
        rmse,
        thresholds.maximum_rmse,
        "RMSE",
    )

    # Critères facultatifs.
    evaluate_maximum(
        "relative_error",
        relative_error,
        thresholds.maximum_relative_error,
        "Relative error",
    )

    evaluate_minimum(
        "accessible_fraction",
        accessible_fraction,
        thresholds.minimum_accessible_fraction,
        "Accessible fraction",
    )

    evaluate_minimum(
        "snr",
        snr,
        thresholds.minimum_snr,
        "SNR",
    )

    # Priorité à toute violation mesurée.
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
    """Vérifications analytiques et numériques du module."""

    thresholds = ReliabilityThreshold(
        maximum_rmse=0.10,
        maximum_relative_error=0.05,
        minimum_accessible_fraction=0.80,
        minimum_snr=10.0,
    )

    # 1. Toutes les mesures satisfont les critères.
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

    # 2. RMSE excessive.
    rejected_rmse = evaluate_reliability(
        thresholds,
        rmse=0.20,
        relative_error=0.02,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert rejected_rmse.status is ReliabilityStatus.REJECTED

    # 3. Fraction accessible insuffisante.
    rejected_access = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=0.02,
        accessible_fraction=0.50,
        snr=15.0,
    )

    assert rejected_access.status is ReliabilityStatus.REJECTED

    # 4. Mesure requise absente.
    indeterminate = evaluate_reliability(
        thresholds,
        rmse=0.05,
        relative_error=None,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert indeterminate.status is ReliabilityStatus.INDETERMINATE
    assert "relative_error" in indeterminate.missing_criteria

    # 5. Une violation mesurée prévaut sur une mesure absente.
    rejection_with_missing = evaluate_reliability(
        thresholds,
        rmse=0.20,
        relative_error=None,
        accessible_fraction=0.90,
        snr=15.0,
    )

    assert (
        rejection_with_missing.status
        is ReliabilityStatus.REJECTED
    )

    # 6. Les frontières sont inclusives.
    boundary = evaluate_reliability(
        thresholds,
        rmse=0.10,
        relative_error=0.05,
        accessible_fraction=0.80,
        snr=10.0,
    )

    assert boundary.status is ReliabilityStatus.ACCEPTED

    # 7. Les valeurs non finies sont indisponibles.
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

    # 8. Une fraction supérieure à 1 est invalide.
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

    # 9. Une configuration RMSE seule fonctionne.
    rmse_only = ReliabilityThreshold(
        maximum_rmse=0.10,
    )

    simple = evaluate_reliability(
        rmse_only,
        rmse=0.05,
    )

    assert simple.status is ReliabilityStatus.ACCEPTED

    # 10. Les mesures de type chaîne ou booléen sont invalides.
    invalid_measurements = (
        "0.05",
        True,
        0.05 + 0.0j,
        object(),
    )

    for measurement in invalid_measurements:
        result = evaluate_reliability(
            rmse_only,
            rmse=measurement,
        )

        assert result.status is ReliabilityStatus.INDETERMINATE

    # 11. Les seuils incorrects sont refusés.
    invalid_thresholds = (
        lambda: ReliabilityThreshold(maximum_rmse=-0.1),
        lambda: ReliabilityThreshold(maximum_rmse=float("nan")),
        lambda: ReliabilityThreshold(maximum_rmse=True),
        lambda: ReliabilityThreshold(maximum_rmse="0.1"),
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

    for constructor in invalid_thresholds:
        try:
            constructor()
        except ReliabilityThresholdError:
            pass
        else:
            raise AssertionError(
                "Un seuil invalide a été accepté."
            )

    # 12. Vérification de la normalisation des seuils.
    normalized = ReliabilityThreshold(
        maximum_rmse=0.1,
        maximum_relative_error=0.05,
    )

    assert isinstance(normalized.maximum_rmse, float)
    assert isinstance(normalized.maximum_relative_error, float)

    # 13. Les critères vérifiés et manquants sont disjoints.
    assert not (
        set(accepted.checked_criteria)
        & set(accepted.missing_criteria)
    )


if __name__ == "__main__":
    _run_self_tests()
    print("reliability_threshold.py: self-tests passed.")
