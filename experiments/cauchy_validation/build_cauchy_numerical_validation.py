#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Générateur de synthèse scientifique Cauchy/Kerr.

Lit les six rapports JSON et les six CSV présents dans :
experiments/cauchy_validation/results/2026-12-10/

Contrôle les sources, construit un inventaire SHA-256 et produit
une synthèse Markdown en français.

Les rapports JSON et les CSV sources ne sont jamais modifiés.

La sortie existante n'est jamais remplacée sans --overwrite.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATE_TAG = "2026-12-10"

RESULTS_DIR = (
    Path("experiments")
    / "cauchy_validation"
    / "results"
    / DATE_TAG
)

OUTPUT_RELATIVE = (
    Path("docs")
    / "validation"
    / "cauchy_numerical_validation.generated.md"
)

DATASETS = {
    "grid_refinement": {
        "title": "Raffinement du maillage",
        "directory": "grid_refinement",
        "json": "grid_refinement_report.json",
        "csv": "grid_refinement_transitions.csv",
        "audit": "audit_cauchy_grid_refinement.py",
    },
    "representability": {
        "title": "Représentabilité radiale",
        "directory": "representability",
        "json": "representability_refinement_report.json",
        "csv": "representability_transitions.csv",
        "audit": "audit_cauchy_representability_refinement.py",
    },
    "operator_terms": {
        "title": "Décomposition de l'opérateur radial",
        "directory": "operator_terms",
        "json": "operator_terms_report.json",
        "csv": "operator_terms_endpoints.csv",
        "audit": "audit_cauchy_operator_terms.py",
    },
    "current_identity": {
        "title": "Identité du courant",
        "directory": "current_identity",
        "json": "current_identity_report.json",
        "csv": "current_identity_transitions.csv",
        "audit": "audit_cauchy_current_identity.py",
    },
    "initial_current": {
        "title": "Courant initial analytique",
        "directory": "initial_current",
        "json": "initial_current_report.json",
        "csv": "initial_current_transitions.csv",
        "audit": "audit_cauchy_initial_current.py",
    },
    "initial_boundary": {
        "title": "Sensibilité à la frontière initiale",
        "directory": "initial_boundary",
        "json": "initial_boundary_report.json",
        "csv": "initial_boundary_transitions.csv",
        "audit": "audit_cauchy_initial_boundary.py",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"La racine JSON doit être un dictionnaire : {path}"
        )

    return data


def inspect_csv(path: Path) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError(f"En-tête CSV absent : {path}")

    if not rows:
        raise ValueError(f"CSV sans ligne de données : {path}")

    if any(not field for field in fields):
        raise ValueError(f"Nom de colonne vide : {path}")

    if any(None in row for row in rows):
        raise ValueError(
            f"Nombre de colonnes incohérent : {path}"
        )

    return {
        "rows": len(rows),
        "columns": len(fields),
        "fields": fields,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


def get_value(
    data: dict,
    *keys: str,
    default: Any = None,
) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]

    return default


def get_records(
    data: dict,
    *keys: str,
) -> list[dict]:
    for key in keys:
        value = data.get(key)

        if isinstance(value, list):
            return [
                item for item in value
                if isinstance(item, dict)
            ]

        if isinstance(value, dict):
            return [
                item for item in value.values()
                if isinstance(item, dict)
            ]

    return []


def as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(number):
        return None

    return number


def fmt(
    value: Any,
    digits: int = 8,
) -> str:
    if value is None:
        return "—"

    if isinstance(value, bool):
        return "Oui" if value else "Non"

    number = as_float(value)

    if number is None:
        return str(value)

    return f"{number:.{digits}g}"


def fmt_exp(value: Any) -> str:
    number = as_float(value)

    if number is None:
        return "—"

    return f"{number:.6e}"


def percent(value: Any) -> str:
    number = as_float(value)

    if number is None:
        return "—"

    if abs(number) <= 1:
        number *= 100

    return f"{number:.5g} %"


def markdown_table(
    headers: list[str],
    rows: list[list[Any]],
) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |",
    ]

    for row in rows:
        values = [
            str(value)
            .replace("|", "\\|")
            .replace("\n", " ")
            for value in row
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def build_dataset_inventory(
    root: Path,
) -> tuple[dict, list[dict], list[str]]:

    loaded = {}
    inventory = []
    problems = []

    audit_dir = (
        root
        / "experiments"
        / "cauchy_validation"
        / "audits"
    )

    results_root = root / RESULTS_DIR

    for key, spec in DATASETS.items():

        source_dir = (
            results_root
            / spec["directory"]
        )

        report_path = source_dir / spec["json"]
        csv_path = source_dir / spec["csv"]
        audit_path = audit_dir / spec["audit"]

        required = [
            report_path,
            csv_path,
            audit_path,
        ]

        missing = [
            path for path in required
            if not path.is_file()
        ]

        if missing:
            problems.extend(
                f"Fichier absent : {path}"
                for path in missing
            )
            continue

        try:
            report = load_json(report_path)
            csv_info = inspect_csv(csv_path)

            loaded[key] = {
                "report": report,
                "json_path": report_path,
                "csv_path": csv_path,
                "audit_path": audit_path,
                "json_sha256": sha256_file(report_path),
                "csv_info": csv_info,
            }

            inventory.extend([
                {
                    "type": "Script Python",
                    "name": spec["audit"],
                    "path": audit_path.relative_to(root).as_posix(),
                    "size": audit_path.stat().st_size,
                    "sha256": sha256_file(audit_path),
                },
                {
                    "type": "Rapport JSON",
                    "name": spec["json"],
                    "path": report_path.relative_to(root).as_posix(),
                    "size": report_path.stat().st_size,
                    "sha256": sha256_file(report_path),
                },
                {
                    "type": "Données CSV",
                    "name": spec["csv"],
                    "path": csv_path.relative_to(root).as_posix(),
                    "size": csv_info["size"],
                    "sha256": csv_info["sha256"],
                },
            ])

        except (
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            problems.append(
                f"{key} : {type(exc).__name__}: {exc}"
            )

    if len(loaded) != 6:
        problems.append(
            f"Six audits attendus, {len(loaded)} chargés."
        )

    return loaded, inventory, problems


def validate_report_structures(
    loaded: dict,
) -> list[str]:

    problems = []

    expected = {
        "grid_refinement": (
            "runs",
            "parameters",
        ),
        "representability": (
            "results",
            "parameters",
        ),
        "operator_terms": (
            "transition_count",
            "parameters",
        ),
        "current_identity": (
            "current",
            "transition_counts",
        ),
        "initial_current": (
            "current",
            "transition_counts",
        ),
        "initial_boundary": (
            "cases",
            "parameters",
        ),
    }

    for name, required_keys in expected.items():

        report = loaded[name]["report"]

        for key in required_keys:
            if key not in report:
                problems.append(
                    f"{name} : clé JSON attendue absente : {key}"
                )

        if name == "grid_refinement":
            if not isinstance(report.get("runs"), list):
                problems.append(
                    "grid_refinement : runs doit être une liste."
                )

        elif name == "representability":
            if not isinstance(report.get("results"), list):
                problems.append(
                    "representability : results doit être une liste."
                )

        elif name in (
            "operator_terms",
            "current_identity",
            "initial_current",
        ):
            if not isinstance(
                report.get("parameters"),
                dict,
            ):
                problems.append(
                    f"{name} : paramètres invalides."
                )

        elif name == "initial_boundary":
            if not isinstance(report.get("cases"), dict):
                problems.append(
                    "initial_boundary : cases doit être un dictionnaire."
                )

    if not get_records(
        loaded["representability"]["report"],
        "results",
    ):
        problems.append(
            "representability : aucun résultat exploitable."
        )

    if not get_records(
        loaded["grid_refinement"]["report"],
        "runs",
    ):
        problems.append(
            "grid_refinement : aucun calcul exploitable."
        )

    return problems


def build_document(
    loaded: dict,
    inventory: list[dict],
) -> str:

    generated = datetime.now(
        timezone.utc
    ).isoformat()

    parts = []

    def add(value: str = "") -> None:
        parts.append(value)

    def section(title: str) -> None:
        add(f"## {title}")
        add()

    # ---------------------------------------------------------
    # Introduction
    # ---------------------------------------------------------

    add(
        "# KNO — Validation numérique exploratoire "
        "du profil de Cauchy en géométrie de Kerr"
    )
    add()

    add(f"**Date des expériences :** {DATE_TAG}")
    add(f"**Génération UTC :** {generated}")
    add("**Statut :** reproductibilité numérique exploratoire")
    add("**Configuration générale :** Kerr, M = 1, a = 0,5")
    add()

    add("---")
    add()

    section("1. Objet")

    add(
        "Cette synthèse est construite à partir des six rapports "
        "JSON, des six fichiers CSV et des six scripts d'audit "
        "présents dans le dépôt."
    )
    add()

    add("L'équation radiale étudiée est :")
    add()
    add(r"\[\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.\]")
    add()

    add(
        "Le profil construit utilise la transformation "
        r"$R_{\mathrm{amp}}=|\psi|/\sqrt{r^2+a^2}$."
    )
    add()

    add(
        "**Limite fondamentale :** la reproductibilité numérique "
        "ne constitue pas, à elle seule, une validation physique "
        "indépendante de l'opérateur Q."
    )
    add()

    # ---------------------------------------------------------
    # Inventaire
    # ---------------------------------------------------------

    section("2. Inventaire et provenance")

    inventory_rows = []

    for item in inventory:
        inventory_rows.append([
            item["type"],
            item["name"],
            f'{item["size"]:,}'.replace(",", " "),
            item["sha256"][:16] + "...",
        ])

    add(markdown_table(
        [
            "Type",
            "Fichier",
            "Octets",
            "SHA-256 abrégé",
        ],
        inventory_rows,
    ))
    add()

    add(
        "Les empreintes SHA-256 identifient les fichiers présents "
        "au moment de la génération. Elles permettent leur "
        "traçabilité, mais ne constituent pas une validation "
        "scientifique des résultats."
    )
    add()

    add(
        "Les fichiers CSV sont lus automatiquement pour contrôler "
        "leur structure et établir leur empreinte. Leur ouverture "
        "manuelle n'est pas nécessaire."
    )
    add()

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    initial_report = loaded["initial_current"]["report"]
    parameters = initial_report.get("parameters", {})

    section("3. Configuration de référence")

    parameter_rows = [
        ["Masse Kerr M", get_value(parameters, "M", default="—")],
        ["Paramètre de spin a", get_value(parameters, "a", default="—")],
        ["Fréquence omega", get_value(parameters, "omega", default="—")],
        ["Nombre angulaire l", get_value(parameters, "l", default="—")],
        ["Nombre azimutal m", get_value(parameters, "m", default="—")],
        ["Masse modale mu", get_value(parameters, "mu", default="—")],
        ["Points", get_value(parameters, "points", default="—")],
        ["Tolérance relative", get_value(parameters, "rtol", default="—")],
        ["Tolérance absolue", get_value(parameters, "atol", default="—")],
        ["Angle theta", get_value(parameters, "theta", default="—")],
    ]

    add(markdown_table(
        ["Paramètre", "Valeur enregistrée"],
        parameter_rows,
    ))
    add()

    add(
        "La contribution angulaire facultative de l'opérateur Q "
        "est désactivée dans les expériences documentées."
    )
    add()

    # ---------------------------------------------------------
    # Raffinement du maillage
    # ---------------------------------------------------------

    grid = loaded["grid_refinement"]["report"]
    grid_runs = get_records(grid, "runs")

    section("4. Raffinement du maillage")

    add(
        f"Nombre de résolutions dans cette campagne : "
        f"**{len(grid_runs)}**."
    )
    add()

    grid_rows = []

    for run in grid_runs:
        grid_rows.append([
            get_value(run, "resolution", default="—"),
            get_value(run, "positive_q_points", default="—"),
            get_value(run, "negative_q_points", default="—"),
            get_value(run, "transition_count", default="—"),
            fmt_exp(run.get("wronskian_relative_drift")),
            fmt(run.get("r_nonrepresentable_points")),
        ])

    add(markdown_table(
        [
            "Résolution",
            "Q positif",
            "Q négatif",
            "Transitions",
            "Dérive Wronskien relative",
            "Points non représentables",
        ],
        grid_rows,
    ))
    add()

    displacement_rows = []

    for index in range(1, len(grid_runs)):

        previous = grid_runs[index - 1]
        current = grid_runs[index]

        differences = current.get(
            "root_differences_from_previous",
            [],
        )

        if not isinstance(differences, list):
            continue

        delta_r = [
            abs(value)
            for item in differences
            if isinstance(item, dict)
            and (value := as_float(item.get("delta_r_star"))) is not None
        ]

        delta_log = [
            abs(value)
            for item in differences
            if isinstance(item, dict)
            and (value := as_float(item.get("delta_log10_eps"))) is not None
        ]

        if not delta_r or not delta_log:
            continue

        same_signs = (
            len(differences) == 8
            and all(
                item.get("same_signs") is True
                for item in differences
                if isinstance(item, dict)
            )
        )

        displacement_rows.append([
            (
                f'{previous.get("resolution", "—")} → '
                f'{current.get("resolution", "—")}'
            ),
            fmt_exp(max(delta_r)),
            fmt_exp(max(delta_log)),
            "Oui" if same_signs else "Non",
        ])

    if displacement_rows:
        add("### Déplacements des transitions")
        add()

        add(markdown_table(
            [
                "Comparaison",
                "Déplacement maximal en r*",
                "Déplacement maximal en log10(epsilon)",
                "Signes conservés",
            ],
            displacement_rows,
        ))
        add()

    profile_rows = []

    for run in grid_runs:
        profile_rows.append([
            get_value(run, "resolution", default="—"),
            fmt_exp(
                run.get(
                    "normalized_profile_max_difference_from_7200"
                )
            ),
            fmt_exp(
                run.get(
                    "normalized_profile_rms_difference_from_7200"
                )
            ),
        ])

    if profile_rows:
        add("### Comparaison des profils normalisés")
        add()

        add(markdown_table(
            [
                "Résolution",
                "Différence maximale",
                "Différence RMS",
            ],
            profile_rows,
        ))
        add()

    if grid_runs:
        monotonic = all(
            run.get("z_strictly_decreasing") is True
            for run in grid_runs
        )

        if monotonic:
            add(
                "La coordonnée logarithmique z est signalée "
                "comme strictement décroissante dans tous les "
                "calculs de cette campagne."
            )
            add()

        counts = [
            run.get("transition_count")
            for run in grid_runs
        ]

        if counts and all(value == counts[0] for value in counts):
            add(
                f"Les {counts[0]} transitions sont retrouvées "
                f"dans les {len(grid_runs)} résolutions "
                "de cette campagne."
            )
            add()

    add(
        "**Réserve :** la différence entre profils normalisés "
        "n'est pas strictement monotone entre toutes les "
        "résolutions. La stabilité observée ne démontre pas "
        "la validité physique indépendante de Q."
    )
    add()

    add(
        "Cette campagne comprend trois résolutions : 7 200, "
        "14 400 et 28 800 points. La résolution de 57 600 points "
        "appartient à l'audit distinct de représentabilité."
    )
    add()

    # ---------------------------------------------------------
    # Représentabilité
    # ---------------------------------------------------------

    representability = loaded["representability"]["report"]

    rep_records = get_records(
        representability,
        "results",
    )

    rep_records.sort(
        key=lambda item: (
            as_float(item.get("resolution"))
            if as_float(item.get("resolution")) is not None
            else -1
        )
    )

    section("5. Représentabilité radiale")

    rep_rows = []

    for record in rep_records:
        rep_rows.append([
            get_value(record, "resolution", default="—"),
            get_value(record, "nonrepresentable_points", default="—"),
            percent(record.get("nonrepresentable_fraction")),
            get_value(record, "plateau_steps", default="—"),
            get_value(record, "transitions_count", default="—"),
            fmt_exp(record.get("wronskian_relative_drift")),
        ])

    add(markdown_table(
        [
            "Résolution",
            "Points non représentables",
            "Proportion",
            "Pas de plateau",
            "Transitions",
            "Dérive Wronskien",
        ],
        rep_rows,
    ))
    add()

    add(
        f"Cette campagne distincte comporte "
        f"**{len(rep_records)} résolutions**."
    )
    add()

    add(
        "La coordonnée logarithmique z conserve l'ordre "
        "de l'inversion lorsque r perd sa résolution en float64. "
        "Le calcul de Delta doit être effectué à partir des offsets :"
    )
    add()
    add(r"\[\Delta=-\epsilon_-\epsilon_+.\]")
    add()

    if rep_records:
        final_record = rep_records[-1]
        transitions = final_record.get("transitions", [])

        if isinstance(transitions, list) and transitions:
            add(
                "### Transitions de la résolution la plus élevée"
            )
            add()

            transition_rows = []

            for index, item in enumerate(transitions, start=1):
                if not isinstance(item, dict):
                    continue

                sign_before = get_value(
                    item,
                    "sign_before",
                    default="?",
                )

                sign_after = get_value(
                    item,
                    "sign_after",
                    default="?",
                )

                zone = get_value(
                    item,
                    "zone",
                    "classification",
                    default="—",
                )

                plateau = get_value(
                    item,
                    "plateau_bracket",
                    "on_r_plateau",
                    default="—",
                )

                transition_rows.append([
                    get_value(item, "number", default=index),
                    f"{sign_before} → {sign_after}",
                    fmt(item.get("log10_eps_minus")),
                    fmt(item.get("r_star")),
                    zone,
                    plateau,
                ])

            add(markdown_table(
                [
                    "N°",
                    "Changement de signe",
                    "log10(epsilon-)",
                    "r*",
                    "Zone",
                    "Plateau",
                ],
                transition_rows,
            ))
            add()

    add(
        "**Réserve :** le rapport agrégé initial contient "
        "une incohérence dans le compteur des transitions "
        "avant la zone non représentable. Les classifications "
        "détaillées doivent être considérées séparément de "
        "ce compteur agrégé."
    )
    add()

    # ---------------------------------------------------------
    # Opérateur radial
    # ---------------------------------------------------------

    operator = loaded["operator_terms"]["report"]

    section("6. Conditionnement de l'opérateur radial")

    add(
        "Nombre de transitions examinées : "
        f"**{get_value(operator, 'transition_count', default='—')}**."
    )
    add()

    add(
        "Le rapport de compensation utilisé pour deux "
        "contributions T1 et T2 est :"
    )
    add()
    add(r"\[C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.\]")
    add()

    operator_counts = operator.get(
        "transition_counts",
        {},
    )

    if isinstance(operator_counts, dict):
        add(markdown_table(
            ["Classification", "Nombre"],
            [
                [name, value]
                for name, value in operator_counts.items()
            ],
        ))
        add()

    add(
        "Différence absolue maximale de reconstruction de Q : "
        f"**{fmt_exp(operator.get('q_reconstruction_max_abs_difference'))}**."
    )
    add()

    add(
        "Différence relative maximale de reconstruction de Q : "
        f"**{fmt_exp(operator.get('q_reconstruction_max_relative_difference'))}**."
    )
    add()

    add(
        "Cette reconstruction vérifie la fidélité de la "
        "transcription du calcul existant. Elle ne constitue "
        "pas une validation indépendante de la formule physique."
    )
    add()

    # ---------------------------------------------------------
    # Identité du courant
    # ---------------------------------------------------------

    current_report = loaded["current_identity"]["report"]
    current = current_report.get("current", {})
    counts = current_report.get("transition_counts", {})

    section("7. Identité et conservation du courant radial")

    add(r"\[J=\operatorname{Im}(\psi^*\psi').\]")
    add()

    current_rows = [
        ["Courant médian", fmt(current.get("median"), 15)],
        ["Courant moyen", fmt(current.get("mean"), 15)],
        ["Courant minimal", fmt(current.get("minimum"), 15)],
        ["Courant maximal", fmt(current.get("maximum"), 15)],
        [
            "Écart relatif maximal à la médiane",
            fmt(current.get("max_relative_deviation_from_median"), 12),
        ],
        [
            "Étendue relative",
            fmt(current.get("relative_range"), 12),
        ],
    ]

    add(markdown_table(
        ["Mesure", "Valeur"],
        current_rows,
    ))
    add()

    if isinstance(counts, dict):
        add("Nombre de transitions selon la formulation :")
        add()

        add(markdown_table(
            ["Formulation", "Transitions"],
            [
                [name, value]
                for name, value in counts.items()
            ],
        ))
        add()

    add(
        "**Anomalie de métadonnées :** le champ `r_plateau` "
        "du rapport historique de cet audit ne classifie pas "
        "correctement l'égalité des rayons adjacents. Il ne doit "
        "pas être utilisé seul pour déterminer les transitions "
        "situées sur un plateau."
    )
    add()

    # ---------------------------------------------------------
    # Courant initial
    # ---------------------------------------------------------

    initial_report = loaded["initial_current"]["report"]
    initial_current = initial_report.get("current", {})
    initial_counts = initial_report.get(
        "transition_counts",
        {},
    )

    section("8. Courant initial analytique")

    initial_rows = [
        ["k+", fmt(initial_current.get("k_plus"), 15)],
        [
            "Courant initial analytique",
            fmt(initial_current.get("analytic_initial"), 15),
        ],
        [
            "Premier échantillon intégré",
            fmt(initial_current.get("integrated_first_sample"), 15),
        ],
        [
            "Courant médian intégré",
            fmt(initial_current.get("integrated_median"), 15),
        ],
        [
            "Courant moyen intégré",
            fmt(initial_current.get("integrated_mean"), 15),
        ],
        [
            "Différence absolue médiane",
            fmt(initial_current.get("median_absolute_difference"), 12),
        ],
        [
            "Déviation relative maximale",
            fmt(initial_current.get("max_relative_deviation_from_initial"), 12),
        ],
    ]

    add(markdown_table(
        ["Mesure", "Valeur"],
        initial_rows,
    ))
    add()

    if isinstance(initial_counts, dict):
        add("Transitions par formulation :")
        add()

        add(markdown_table(
            ["Formulation", "Transitions"],
            [
                [name, value]
                for name, value in initial_counts.items()
            ],
        ))
        add()

    add(
        "Cet audit fournit une comparaison avec un courant "
        "initial analytique. Il doit être privilégié pour "
        "l'interprétation des classifications détaillées "
        "de plateau lorsque le rapport historique d'identité "
        "du courant est concerné."
    )
    add()

    # ---------------------------------------------------------
    # Frontière initiale
    # ---------------------------------------------------------

    boundary = loaded["initial_boundary"]["report"]
    cases = boundary.get("cases", {})

    section("9. Sensibilité à la frontière initiale")

    boundary_rows = []

    if isinstance(cases, dict):
        ordered_cases = sorted(
            cases.items(),
            key=lambda pair: (
                as_float(pair[0])
                if as_float(pair[0]) is not None
                else 0
            ),
            reverse=True,
        )

        for start, case in ordered_cases:
            profile = case.get(
                "profile_comparison_to_reference",
                {},
            )

            transitions = case.get("transitions", [])

            boundary_rows.append([
                start,
                case.get("points", "—"),
                len(transitions) if isinstance(transitions, list) else "—",
                fmt_exp(case.get("current_relative_max_drift")),
                fmt(profile.get("relative_median")),
                fmt(profile.get("relative_p95")),
                fmt(profile.get("rms_difference_normalized")),
            ])

    if boundary_rows:
        add(markdown_table(
            [
                "Départ r*",
                "Points",
                "Transitions",
                "Dérive relative du courant",
                "Écart médian relatif",
                "Écart p95 relatif",
                "RMS normalisé",
            ],
            boundary_rows,
        ))
        add()

    boundary_parameters = boundary.get(
        "parameters",
        {},
    )

    common_interval = boundary_parameters.get(
        "common_interval",
    )

    if isinstance(common_interval, list) and len(common_interval) >= 2:
        add(
            "Intervalle commun de comparaison : "
            f"{common_interval[0]} à {common_interval[1]}."
        )
        add()

    add(
        "Cette expérience étudie la sensibilité aux conditions "
        "imposées à une frontière initiale située à distance finie. "
        "Elle ne démontre pas à elle seule une condition "
        "asymptotique exacte."
    )
    add()

    # ---------------------------------------------------------
    # Conclusions
    # ---------------------------------------------------------

    section("10. Conclusions numériques")

    add(
        "Les six audits documentent plusieurs propriétés "
        "numériques de la configuration de référence."
    )
    add()

    add(
        f"1. Le raffinement du maillage comprend "
        f"{len(grid_runs)} résolutions distinctes."
    )

    add(
        f"2. L'audit de représentabilité comprend "
        f"{len(rep_records)} résolutions distinctes."
    )

    add(
        "3. Les positions des transitions sont comparées "
        "entre les résolutions de la campagne de raffinement."
    )

    add(
        "4. La perte de distinction numérique de r est "
        "documentée séparément de l'évolution de la coordonnée z."
    )

    add(
        "5. Le calcul de Delta utilise les offsets afin "
        "d'éviter une soustraction directe de rayons devenus "
        "indistinguables en float64."
    )

    add(
        "6. La conservation du courant est examinée dans "
        "l'audit d'identité et dans l'audit de courant initial."
    )

    add(
        "7. La sensibilité à la frontière initiale est "
        "étudiée pour trois positions de départ."
    )

    add()

    # ---------------------------------------------------------
    # Limites scientifiques
    # ---------------------------------------------------------

    section("11. Limites scientifiques")

    add(
        "La dérivation physique de W, la définition complète "
        "du champ, la transformation radiale et l'opérateur "
        "retenu nécessitent une validation indépendante."
    )
    add()

    add(
        "Les transitions 7 et 8 se situent dans la région "
        "où r n'est plus représentable distinctement en float64. "
        "Leur stabilité dans d'autres coordonnées ne suffit "
        "pas à valider indépendamment l'opérateur radial."
    )
    add()

    add(
        "Une formulation de l'opérateur directement en "
        "coordonnée logarithmique z reste à dériver et à "
        "comparer au calcul actuel."
    )
    add()

    add(
        "Une seule configuration de spin, de fréquence et "
        "de mode est documentée ici. Les transitions observées "
        "ne constituent pas une loi universelle démontrée."
    )
    add()

    add(
        "La reconstruction numérique de Q à partir de ses "
        "propres termes n'est pas un test indépendant de "
        "sa validité physique."
    )
    add()

    # ---------------------------------------------------------
    # Anomalies
    # ---------------------------------------------------------

    section("12. Anomalies et précautions de lecture")

    add(
        "Le rapport agrégé de représentabilité contient "
        "une incohérence dans le compteur des transitions "
        "avant la zone non représentable."
    )
    add()

    add(
        "Le rapport historique de l'identité du courant "
        "comporte une classification erronée dans le champ "
        "`r_plateau`. Les classifications détaillées des "
        "audits distincts doivent être utilisées avec prudence."
    )
    add()

    add(
        "Les scripts d'audit ont des versions locales dont "
        "les empreintes SHA-256 diffèrent de celles des scripts "
        "de l'archive initiale. Le présent générateur inventorie "
        "les versions effectivement présentes dans le dépôt."
    )
    add()

    # ---------------------------------------------------------
    # Statut final
    # ---------------------------------------------------------

    section("13. Statut final")

    scientific_validation = grid.get(
        "scientific_validation"
    )

    if scientific_validation is False:
        add(
            "**Le rapport de raffinement indique explicitement "
            "`scientific_validation: false`.**"
        )
        add()

    add(
        "**Reproductibilité numérique exploratoire étayée "
        "pour une configuration Kerr de référence.**"
    )
    add()

    add(
        "Les résultats soutiennent la stabilité numérique "
        "de plusieurs propriétés dans les campagnes effectuées. "
        "La limite de représentabilité de r, le conditionnement "
        "de l'opérateur et sa validité physique indépendante "
        "restent à examiner."
    )
    add()

    add(
        "Ce dossier ne constitue ni une validation physique "
        "de Q, ni une loi asymptotique universelle, ni une "
        "validation TRL 4."
    )
    add()

    add("---")
    add()

    add(
        "*Document généré automatiquement par "
        "`experiments/cauchy_validation/"
        "build_cauchy_numerical_validation.py`.*"
    )

    return "\n".join(parts) + "\n"


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Génère la synthèse numérique Cauchy/Kerr "
            "à partir des six audits."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Chemin du Markdown produit.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Autorise le remplacement du fichier de sortie.",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Contrôle les sources sans produire de Markdown.",
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]

    loaded, inventory, problems = build_dataset_inventory(root)

    problems.extend(
        validate_report_structures(loaded)
    )

    print("=== INVENTAIRE DES SIX AUDITS ===")
    print(f"Rapports chargés : {len(loaded)} / 6")
    print(f"Fichiers inventoriés : {len(inventory)}")

    if problems:
        print()

        for problem in problems:
            print("[ERREUR]", problem, file=sys.stderr)

        print()
        print("OPÉRATION ANNULÉE.")
        return 2

    for key, item in loaded.items():
        print(
            f"[OK] {key} — "
            f"{item['csv_info']['rows']} lignes CSV — "
            f"JSON et CSV valides"
        )

    if args.check_only:
        print()
        print("CONTRÔLE TERMINÉ : aucune sortie produite.")
        return 0

    output = args.output

    if output is None:
        output = root / OUTPUT_RELATIVE

    elif not output.is_absolute():
        output = root / output

    output = output.resolve()

    if output.exists() and not args.overwrite:
        print()
        print(
            f"Destination déjà existante : {output}",
            file=sys.stderr,
        )
        print(
            "Utiliser un autre nom avec --output pour créer "
            "un aperçu sans écraser le document existant.",
            file=sys.stderr,
        )
        print(
            "Ne pas utiliser --overwrite avant vérification.",
            file=sys.stderr,
        )
        return 3

    document = build_document(
        loaded,
        inventory,
    )

    try:
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = output.with_name(
            output.name + ".tmp"
        )

        with temporary.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as handle:
            handle.write(document)
            handle.flush()

        temporary.replace(output)

    except FileExistsError:
        print(
            "Fichier temporaire déjà présent. "
            "Aucun remplacement effectué.",
            file=sys.stderr,
        )
        return 4

    except OSError as exc:
        print(
            f"Erreur d'écriture : {exc}",
            file=sys.stderr,
        )
        return 5

    print()
    print("=== SYNTHÈSE GÉNÉRÉE ===")
    print("Fichier :", output)
    print("Caractères :", len(document))
    print("SHA-256 :", sha256_file(output))
    print("Audits utilisés :", len(loaded))
    print("Rapports JSON lus :", len(loaded))
    print("CSV contrôlés :", len(loaded))
    print("GÉNÉRATION TERMINÉE")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
