
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Générateur de synthèse scientifique Cauchy/Kerr.

Lit six rapports JSON et six fichiers CSV.
Vérifie leur présence, leur structure et leur intégrité.
Calcule les empreintes SHA-256.
Produit une synthèse Markdown en français.

Aucune dépendance externe supplémentaire.
Aucune modification des données sources.

Sortie par défaut :
docs/validation/cauchy_numerical_validation.generated.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# =====================================================================
# CONFIGURATION
# =====================================================================

DATE_TAG = "2026-12-10"

EXPERIMENT_DIR = Path(
    "experiments",
    "cauchy_validation",
)

AUDIT_DIR = EXPERIMENT_DIR / "audits"

RESULTS_DIR = (
    EXPERIMENT_DIR
    / "results"
    / DATE_TAG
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


# =====================================================================
# INTÉGRITÉ DES FICHIERS
# =====================================================================

def sha256_file(path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """Charge un JSON et vérifie le type de sa racine."""

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"JSON racine invalide : {path}"
        )

    return data


def inspect_csv(path: Path) -> dict[str, Any]:
    """Vérifie automatiquement la structure du CSV."""

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError(
            f"En-tête CSV absent : {path}"
        )

    if len(fields) != len(set(fields)):
        raise ValueError(
            f"Colonnes CSV dupliquées : {path}"
        )

    if not rows:
        raise ValueError(
            f"CSV vide : {path}"
        )

    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(
                f"Nombre de colonnes incohérent dans "
                f"{path}, ligne {row_number}."
            )

    return {
        "rows": len(rows),
        "columns": len(fields),
        "fields": fields,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


# =====================================================================
# CHARGEMENT DES SIX ENSEMBLES
# =====================================================================

def build_dataset_inventory(
    root: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[str],
]:
    """
    Charge les six ensembles de données.

    Structure attendue :

    experiments/
        cauchy_validation/
            audits/
            results/
                2026-12-10/
                    grid_refinement/
                    representability/
                    operator_terms/
                    current_identity/
                    initial_current/
                    initial_boundary/
    """

    loaded: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    problems: list[str] = []

    for key, spec in DATASETS.items():

        audit_path = (
            root
            / AUDIT_DIR
            / spec["audit"]
        )

        source_dir = (
            root
            / RESULTS_DIR
            / spec["directory"]
        )

        report_path = source_dir / spec["json"]
        csv_path = source_dir / spec["csv"]

        required_files = [
            audit_path,
            report_path,
            csv_path,
        ]

        missing = [
            path
            for path in required_files
            if not path.is_file()
        ]

        if missing:
            for path in missing:
                problems.append(
                    f"{key} : fichier absent : {path}"
                )
            continue

        try:
            report = load_json(report_path)
            csv_info = inspect_csv(csv_path)

            audit_hash = sha256_file(audit_path)
            json_hash = sha256_file(report_path)

            loaded[key] = {
                "report": report,
                "audit_path": audit_path,
                "json_path": report_path,
                "csv_path": csv_path,
                "source_dir": source_dir,
                "json_sha256": json_hash,
                "csv_info": csv_info,
            }

            inventory.extend([
                {
                    "name": spec["audit"],
                    "path": audit_path.relative_to(root).as_posix(),
                    "size": audit_path.stat().st_size,
                    "sha256": audit_hash,
                    "type": "Script Python",
                },
                {
                    "name": spec["json"],
                    "path": report_path.relative_to(root).as_posix(),
                    "size": report_path.stat().st_size,
                    "sha256": json_hash,
                    "type": "Rapport JSON",
                },
                {
                    "name": spec["csv"],
                    "path": csv_path.relative_to(root).as_posix(),
                    "size": csv_info["size"],
                    "sha256": csv_info["sha256"],
                    "type": "Données CSV",
                },
            ])

        except (
            OSError,
            ValueError,
            TypeError,
            csv.Error,
        ) as exc:
            problems.append(
                f"{key} : {type(exc).__name__}: {exc}"
            )

    return loaded, inventory, problems


# =====================================================================
# OUTILS DE FORMATAGE
# =====================================================================

def finite(value: Any) -> float | None:
    """Retourne un nombre fini ou None."""

    try:
        number = float(value)
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return None

    if not math.isfinite(number):
        return None

    return number


def fmt(value: Any, digits: int = 6) -> str:
    """Formate une valeur sans afficher NaN ou Infinity."""

    if value is None:
        return "—"

    number = finite(value)

    if number is None:
        if isinstance(value, str):
            return value
        return "—"

    return f"{number:.{digits}g}"


def scientific(value: Any) -> str:
    """Notation scientifique."""

    number = finite(value)

    if number is None:
        return "—"

    return f"{number:.6e}"


def percent(value: Any, digits: int = 5) -> str:
    """Convertit une fraction en pourcentage."""

    number = finite(value)

    if number is None:
        return "—"

    return f"{number * 100:.{digits}g} %"


def get_value(
    data: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    """Retourne la première valeur non nulle."""

    for key in keys:
        if key in data and data[key] is not None:
            return data[key]

    return default


def get_list(
    data: dict[str, Any],
    key: str,
) -> list[dict[str, Any]]:
    """Extrait une liste d'objets JSON."""

    records = data.get(key, [])

    if isinstance(records, list):
        return [
            item
            for item in records
            if isinstance(item, dict)
        ]

    if isinstance(records, dict):
        return [
            item
            for item in records.values()
            if isinstance(item, dict)
        ]

    return []


def markdown_table(
    headers: list[str],
    rows: list[list[Any]],
) -> str:
    """Construit un tableau Markdown."""

    if not headers:
        raise ValueError(
            "Un tableau Markdown doit avoir des colonnes."
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:

        if len(row) != len(headers):
            raise ValueError(
                "Une ligne ne correspond pas au nombre de colonnes."
            )

        values = [
            str(value)
            .replace("|", "\\|")
            .replace("\n", " ")
            .replace("\r", " ")
            for value in row
        ]

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def resolution_key(record: dict[str, Any]) -> float:
    """Clé numérique pour trier les résolutions."""

    value = finite(record.get("resolution"))

    return value if value is not None else -math.inf


# =====================================================================
# DOCUMENT MARKDOWN
# =====================================================================

def build_document(
    loaded: dict[str, dict[str, Any]],
    inventory: list[dict[str, Any]],
) -> str:

    generated = datetime.now(timezone.utc).isoformat()

    parts: list[str] = []

    def add(value: str = "") -> None:
        parts.append(value)

    # -----------------------------------------------------------------
    # EN-TÊTE
    # -----------------------------------------------------------------

    add(
        "# KNO — Validation numérique exploratoire "
        "du profil de Cauchy en géométrie de Kerr"
    )
    add()

    add(f"**Date des expériences :** {DATE_TAG}")
    add(f"**Document généré en UTC :** {generated}")
    add("**Statut :** reproductibilité numérique exploratoire")
    add("**Configuration de référence :** Kerr, M = 1, a = 0,5")
    add()

    add("---")
    add()

    # -----------------------------------------------------------------
    # 1. OBJET
    # -----------------------------------------------------------------

    add("## 1. Objet")
    add()

    add(
        "Cette synthèse est construite à partir des six rapports JSON "
        "et des six fichiers CSV des audits. Les valeurs numériques "
        "proviennent des fichiers chargés par le générateur."
    )
    add()

    add("L'équation radiale étudiée est :")
    add()
    add(r"\[\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.\]")
    add()

    add(
        "Le profil étudié utilise la transformation "
        r"$R_{\mathrm{amp}}=|\psi|/\sqrt{r^2+a^2}$ "
        "et l'opérateur radial retenu dans le modèle."
    )
    add()

    add(
        "**Limite fondamentale :** la reproductibilité numérique "
        "ne constitue pas, à elle seule, une validation physique "
        "de la construction de Q."
    )
    add()

    # -----------------------------------------------------------------
    # 2. INVENTAIRE
    # -----------------------------------------------------------------

    add("## 2. Inventaire et provenance")
    add()

    add(
        "Les empreintes SHA-256 identifient les fichiers effectivement "
        "utilisés au moment de la génération."
    )
    add()

    inventory_rows = [
        [
            item["type"],
            item["name"],
            f"{item['size']:,}".replace(",", " "),
            item["sha256"][:16] + "...",
        ]
        for item in inventory
    ]

    add(markdown_table(
        ["Type", "Fichier", "Octets", "SHA-256 abrégé"],
        inventory_rows,
    ))
    add()

    add(
        "Les CSV sont conservés comme données de traçabilité. "
        "Le générateur les lit automatiquement. Il n'est pas "
        "nécessaire de les ouvrir pour consulter les résultats."
    )
    add()

    # -----------------------------------------------------------------
    # 3. CONFIGURATION
    # -----------------------------------------------------------------

    initial_report = loaded["initial_current"]["report"]
    parameters = initial_report.get("parameters", {})

    add("## 3. Configuration de référence")
    add()

    parameter_rows = [
        ["Masse Kerr M", get_value(parameters, "M", default=1)],
        ["Paramètre de spin a", get_value(parameters, "a", default=0.5)],
        ["Fréquence omega", get_value(parameters, "omega", default=0.8)],
        ["Nombre angulaire l", get_value(parameters, "l", default=1)],
        ["Nombre azimutal m", get_value(parameters, "m", default=1)],
        ["Masse modale mu", get_value(parameters, "mu", default=0)],
        ["Points", get_value(parameters, "points", default=57600)],
        ["Tolérance relative", get_value(parameters, "rtol", default=1e-11)],
        ["Tolérance absolue", get_value(parameters, "atol", default=1e-13)],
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

    # -----------------------------------------------------------------
    # 4. RAFFINEMENT DU MAILLAGE
    # -----------------------------------------------------------------

    grid = loaded["grid_refinement"]["report"]
    grid_runs = get_list(grid, "runs")

    add("## 4. Raffinement du maillage")
    add()

    add(
        "Cette campagne est distincte de la campagne de "
        "représentabilité présentée à la section 5."
    )
    add()

    add(
        "Indicateur de validation scientifique enregistré dans "
        f"le rapport source : **{grid.get('scientific_validation', 'non renseigné')}**."
    )
    add()

    if grid_runs:

        grid_runs.sort(key=resolution_key)

        grid_rows = []

        for run in grid_runs:
            grid_rows.append([
                get_value(run, "resolution", default="—"),
                get_value(run, "positive_q_points", default="—"),
                get_value(run, "negative_q_points", default="—"),
                get_value(run, "transition_count", default="—"),
                scientific(
                    run.get("wronskian_relative_drift")
                ),
            ])

        add(markdown_table(
            [
                "Résolution",
                "Q positif",
                "Q négatif",
                "Transitions",
                "Dérive relative du wronskien",
            ],
            grid_rows,
        ))
        add()

        # -------------------------------------------------------------
        # Déplacements entre résolutions
        # -------------------------------------------------------------

        add("### Déplacements entre résolutions")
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
                differences = []

            delta_r_values = []
            delta_log_values = []

            for item in differences:

                if not isinstance(item, dict):
                    continue

                delta_r = finite(
                    item.get("delta_r_star")
                )

                delta_log = finite(
                    item.get("delta_log10_eps")
                )

                if delta_r is not None:
                    delta_r_values.append(abs(delta_r))

                if delta_log is not None:
                    delta_log_values.append(abs(delta_log))

            if not delta_r_values or not delta_log_values:
                continue

            same_signs = (
                bool(differences)
                and all(
                    isinstance(item, dict)
                    and item.get("same_signs") is True
                    for item in differences
                )
            )

            displacement_rows.append([
                (
                    f"{previous.get('resolution', '—')} "
                    f"→ {current.get('resolution', '—')}"
                ),
                scientific(max(delta_r_values)),
                scientific(max(delta_log_values)),
                "Oui" if same_signs else "Non",
            ])

        if displacement_rows:

            add(markdown_table(
                [
                    "Comparaison",
                    "Écart maximal en r*",
                    "Écart maximal en log10(epsilon)",
                    "Orientations conservées",
                ],
                displacement_rows,
            ))
            add()

        # -------------------------------------------------------------
        # Comparaison des profils normalisés
        # -------------------------------------------------------------

        add("### Profils normalisés")
        add()

        profile_rows = []

        for run in grid_runs:
            profile_rows.append([
                get_value(run, "resolution", default="—"),
                scientific(
                    run.get(
                        "normalized_profile_max_difference_from_7200"
                    )
                ),
                scientific(
                    run.get(
                        "normalized_profile_rms_difference_from_7200"
                    )
                ),
            ])

        add(markdown_table(
            [
                "Résolution",
                "Écart maximal au profil de référence",
                "Écart RMS",
            ],
            profile_rows,
        ))
        add()

        if all(
            run.get("z_strictly_decreasing") is True
            for run in grid_runs
        ):
            add(
                "La coordonnée logarithmique z reste strictement "
                "décroissante dans les calculs de cette campagne."
            )
            add()

        counts = [
            run.get("transition_count")
            for run in grid_runs
        ]

        if counts and all(count == counts[0] for count in counts):
            add(
                f"Le même nombre de transitions ({counts[0]}) "
                f"est retrouvé aux {len(grid_runs)} résolutions "
                "de cette campagne."
            )
            add()

        add(
            "Cette campagne comporte trois résolutions : "
            "7 200, 14 400 et 28 800 points."
        )
        add()

        add(
            "**Interprétation :** les déplacements interpolés et "
            "les différences de profils documentent la stabilité "
            "numérique dans les résolutions testées. L'écart maximal "
            "du profil normalisé n'est pas strictement monotone. "
            "Ces résultats ne valident pas indépendamment la "
            "formule physique de Q."
        )

    else:
        add(
            "Aucune liste de calculs exploitable n'a été trouvée "
            "sous la clé runs."
        )

    add()

    # -----------------------------------------------------------------
    # 5. REPRÉSENTABILITÉ RADIALE
    # -----------------------------------------------------------------

    rep = loaded["representability"]["report"]
    rep_records = get_list(rep, "results")

    rep_records.sort(key=resolution_key)

    add("## 5. Représentabilité radiale")
    add()

    resolutions = rep.get("resolutions", [])

    if resolutions:
        add(
            "Résolutions enregistrées : "
            + ", ".join(str(value) for value in resolutions)
            + "."
        )
        add()

    rep_rows = []

    for record in rep_records:
        rep_rows.append([
            get_value(record, "resolution", default="—"),
            get_value(record, "nonrepresentable_points", default="—"),
            percent(record.get("nonrepresentable_fraction")),
            get_value(record, "plateau_steps", default="—"),
            get_value(record, "transitions_count", default="—"),
        ])

    if rep_rows:
        add(markdown_table(
            [
                "Résolution",
                "Points non représentables",
                "Proportion",
                "Pas de plateau",
                "Transitions",
            ],
            rep_rows,
        ))
        add()

    add(
        "La coordonnée logarithmique z conserve l'ordre de "
        "l'inversion lorsque r atteint sa limite de résolution "
        "en float64. Le calcul de Delta utilise les offsets :"
    )
    add()

    add(r"\[\Delta=-\epsilon_-\epsilon_+.\]")
    add()

    # -------------------------------------------------------------
    # Classification détaillée de la résolution maximale
    # -------------------------------------------------------------

    if rep_records:

        final_record = max(
            rep_records,
            key=resolution_key,
        )

        transitions = final_record.get(
            "transitions",
            [],
        )

        if isinstance(transitions, list) and transitions:

            rows = []

            for item in transitions:

                if not isinstance(item, dict):
                    continue

                rows.append([
                    get_value(item, "number", default="—"),
                    (
                        str(get_value(item, "sign_before", default="?"))
                        + " → "
                        + str(get_value(item, "sign_after", default="?"))
                    ),
                    fmt(item.get("log10_eps_minus")),
                    fmt(item.get("r_star")),
                    get_value(item, "zone", default="—"),
                    get_value(item, "plateau_bracket", default=False),
                ])

            if rows:

                add(
                    "### Classification détaillée à la résolution "
                    f"{final_record.get('resolution', 'maximale')}"
                )
                add()

                add(markdown_table(
                    [
                        "N°",
                        "Signe",
                        "log10(epsilon-)",
                        "r*",
                        "Zone",
                        "Plateau",
                    ],
                    rows,
                ))
                add()

                zone_counts = Counter(
                    item.get("zone")
                    for item in transitions
                    if isinstance(item, dict)
                )

                add("Répartition des classifications détaillées :")
                add()

                zone_rows = [
                    [zone, count]
                    for zone, count in sorted(zone_counts.items())
                ]

                if zone_rows:
                    add(markdown_table(
                        ["Classification", "Nombre de transitions"],
                        zone_rows,
                    ))
                    add()

    # -------------------------------------------------------------
    # Anomalie du compteur agrégé
    # -------------------------------------------------------------

    if rep_records:

        aggregate_count = final_record.get(
            "transitions_before_nonrepresentable_zone"
        )

        detailed_before = zone_counts.get(
            "avant_la_zone_non_representable",
            0,
        )

        detailed_plateau_before = zone_counts.get(
            "plateau_r_avant_zone_non_representable",
            0,
        )

        add("### Cohérence des métadonnées")
        add()

        add(
            "Le compteur agrégé `transitions_before_nonrepresentable_zone` "
            f"indique **{aggregate_count}**, alors que les classifications "
            "détaillées donnent :"
        )
        add()

        add(
            f"- {detailed_before} transitions classées "
            "`avant_la_zone_non_representable`."
        )

        add(
            f"- {detailed_plateau_before} transition(s) classée(s) "
            "`plateau_r_avant_zone_non_representable`."
        )

        add(
            f"- {zone_counts.get('zone_non_representable', 0)} "
            "transition(s) classée(s) dans la zone non représentable."
        )
        add()

        add(
            "Les valeurs agrégées et les classifications détaillées "
            "sont conservées distinctement. Les classifications "
            "individuelles doivent être privilégiées pour "
            "l'interprétation des transitions."
        )
        add()

    # -----------------------------------------------------------------
    # 6. CONDITIONNEMENT DE L'OPÉRATEUR
    # -----------------------------------------------------------------

    operator = loaded["operator_terms"]["report"]

    add("## 6. Conditionnement de l'opérateur radial")
    add()

    add(
        "Nombre de transitions examinées : "
        f"{get_value(operator, 'transition_count', default='—')}."
    )
    add()

    operator_counts = operator.get("transition_counts", {})

    if isinstance(operator_counts, dict) and operator_counts:

        operator_rows = [
            [name, value]
            for name, value in operator_counts.items()
        ]

        add(markdown_table(
            ["Classification", "Nombre"],
            operator_rows,
        ))
        add()

    add(
        "Le rapport de compensation des contributions T1 et T2 "
        "est défini par :"
    )
    add()

    add(r"\[C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.\]")
    add()

    add(
        "Une valeur faible indique une forte compensation "
        "numérique entre les deux termes."
    )
    add()

    q_abs = get_value(
        operator,
        "q_reconstruction_max_abs_difference",
    )

    q_rel = get_value(
        operator,
        "q_reconstruction_max_relative_difference",
    )

    add(
        "Écart absolu maximal de reconstruction de Q : "
        f"{fmt(q_abs, 12)}."
    )

    add(
        "Écart relatif maximal de reconstruction de Q : "
        f"{fmt(q_rel, 12)}."
    )
    add()

    add(
        "La reconstruction vérifie la fidélité de la transcription "
        "numérique du calcul utilisé. Elle ne constitue pas une "
        "validation indépendante de la formule physique."
    )
    add()

    # -----------------------------------------------------------------
    # 7. IDENTITÉ ET CONSERVATION DU COURANT
    # -----------------------------------------------------------------

    current_report = loaded["current_identity"]["report"]

    current = current_report.get("current", {})

    current_counts = current_report.get(
        "transition_counts",
        {},
    )

    second_comparison = current_report.get(
        "second_derivative_comparison",
        {},
    )

    q_comparison = current_report.get(
        "Q_comparison",
        {},
    )

    add("## 7. Identité et conservation du courant")
    add()

    add(r"\[J=\operatorname{Im}(\psi^*\psi').\]")
    add()

    add(markdown_table(
        ["Mesure", "Valeur"],
        [
            ["Courant médian", fmt(current.get("median"), 15)],
            ["Courant moyen", fmt(current.get("mean"), 15)],
            ["Courant minimal", fmt(current.get("minimum"), 15)],
            ["Courant maximal", fmt(current.get("maximum"), 15)],
            [
                "Déviation relative maximale",
                fmt(
                    current.get(
                        "max_relative_deviation_from_median"
                    ),
                    12,
                ),
            ],
            [
                "Étendue relative du courant",
                fmt(current.get("relative_range"), 12),
            ],
        ],
    ))
    add()

    direct_local = second_comparison.get(
        "direct_vs_local_current",
        {},
    )

    direct_median = second_comparison.get(
        "direct_vs_median_current",
        {},
    )

    add("### Comparaison des dérivées secondes")
    add()

    add(markdown_table(
        ["Mesure", "Courant local", "Courant médian"],
        [
            [
                "Écart absolu maximal",
                fmt(direct_local.get("max_absolute_difference")),
                fmt(direct_median.get("max_absolute_difference")),
            ],
            [
                "Écart RMS",
                fmt(direct_local.get("rms_absolute_difference")),
                fmt(direct_median.get("rms_absolute_difference")),
            ],
            [
                "Erreur relative médiane",
                fmt(direct_local.get("relative_error_median")),
                fmt(direct_median.get("relative_error_median")),
            ],
            [
                "Erreur relative maximale",
                fmt(direct_local.get("relative_error_max")),
                fmt(direct_median.get("relative_error_max")),
            ],
        ],
    ))
    add()

    local_q = q_comparison.get(
        "reference_vs_local_current",
        {},
    )

    median_q = q_comparison.get(
        "reference_vs_median_current",
        {},
    )

    add("### Comparaison des profils Q")
    add()

    add(markdown_table(
        ["Mesure", "Courant local", "Courant médian"],
        [
            [
                "Erreur relative médiane",
                fmt(local_q.get("relative_error_median")),
                fmt(median_q.get("relative_error_median")),
            ],
            [
                "Erreur relative p95",
                fmt(local_q.get("relative_error_p95")),
                fmt(median_q.get("relative_error_p95")),
            ],
            [
                "Erreur relative maximale",
                fmt(local_q.get("relative_error_max")),
                fmt(median_q.get("relative_error_max")),
            ],
        ],
    ))
    add()

    if isinstance(current_counts, dict) and current_counts:

        add("Nombre de transitions par formulation :")
        add()

        add(markdown_table(
            ["Formulation", "Transitions"],
            [
                [name, count]
                for name, count in current_counts.items()
            ],
        ))
        add()

    add(
        "L'équivalence observée entre les formulations utilisant "
        "le courant est un résultat numérique de cette simulation. "
        "Elle ne constitue pas une validation physique indépendante "
        "du profil Q."
    )
    add()

    # -----------------------------------------------------------------
    # 8. COURANT INITIAL ANALYTIQUE
    # -----------------------------------------------------------------

    initial = loaded["initial_current"]["report"]

    initial_current = initial.get("current", {})

    initial_counts = initial.get(
        "transition_counts",
        {},
    )

    initial_q = initial.get(
        "Q_metrics",
        {},
    )

    add("## 8. Courant initial analytique")
    add()

    add(markdown_table(
        ["Mesure", "Valeur"],
        [
            ["k+", fmt(initial_current.get("k_plus"), 15)],
            [
                "Courant initial analytique",
                fmt(initial_current.get("analytic_initial"), 15),
            ],
            [
                "Premier point intégré",
                fmt(initial_current.get("integrated_first_sample"), 15),
            ],
            [
                "Courant médian intégré",
                fmt(initial_current.get("integrated_median"), 15),
            ],
            [
                "Écart absolu initial / premier point",
                fmt(
                    initial_current.get(
                        "initial_absolute_difference"
                    ),
                    12,
                ),
            ],
            [
                "Écart absolu médiane / initial",
                fmt(
                    initial_current.get(
                        "median_absolute_difference"
                    ),
                    12,
                ),
            ],
            [
                "Déviation relative maximale",
                fmt(
                    initial_current.get(
                        "max_relative_deviation_from_initial"
                    ),
                    12,
                ),
            ],
        ],
    ))
    add()

    add("### Comparaison des profils Q")
    add()

    initial_rows = []

    for method, metrics in initial_q.items():

        if not isinstance(metrics, dict):
            continue

        initial_rows.append([
            method,
            fmt(metrics.get("relative_median")),
            fmt(metrics.get("relative_p95")),
            fmt(metrics.get("relative_max")),
        ])

    if initial_rows:

        add(markdown_table(
            [
                "Comparaison",
                "Erreur médiane",
                "Erreur p95",
                "Erreur maximale",
            ],
            initial_rows,
        ))
        add()

    if isinstance(initial_counts, dict) and initial_counts:

        add("Transitions par formulation :")
        add()

        add(markdown_table(
            ["Formulation", "Transitions"],
            [
                [name, count]
                for name, count in initial_counts.items()
            ],
        ))
        add()

    add(
        "La concordance du courant initial et du premier point "
        "intégré documente la cohérence de la condition initiale "
        "dans le calcul considéré."
    )
    add()

    # -----------------------------------------------------------------
    # 9. SENSIBILITÉ À LA FRONTIÈRE INITIALE
    # -----------------------------------------------------------------

    boundary = loaded["initial_boundary"]["report"]

    cases = boundary.get("cases", {})

    boundary_positions = boundary.get(
        "position_comparisons",
        [],
    )

    add("## 9. Sensibilité à la frontière initiale")
    add()

    add(
        "Intervalle commun : "
        f"{fmt(boundary.get('parameters', {}).get('common_interval', [None, None])[0])}"
        " à "
        f"{fmt(boundary.get('parameters', {}).get('common_interval', [None, None])[1])} "
        "en r*."
    )
    add()

    boundary_rows = []

    if isinstance(cases, dict):

        sorted_cases = sorted(
            cases.items(),
            key=lambda item: float(item[0]),
        )

        for start, case in sorted_cases:

            if not isinstance(case, dict):
                continue

            profile = case.get(
                "profile_comparison_to_reference",
                {},
            )

            if not isinstance(profile, dict):
                profile = {}

            transitions = case.get("transitions", [])

            if not isinstance(transitions, list):
                transitions = []

            boundary_rows.append([
                start,
                case.get("points", "—"),
                len(transitions),
                fmt(
                    case.get("current_relative_max_drift"),
                    10,
                ),
                fmt(profile.get("relative_median"), 8),
                fmt(profile.get("relative_p95"), 8),
                fmt(
                    profile.get(
                        "rms_difference_normalized"
                    ),
                    8,
                ),
            ])

    if boundary_rows:

        add(markdown_table(
            [
                "Départ r*",
                "Points",
                "Transitions",
                "Dérive du courant",
                "Écart médian",
                "Écart p95",
                "RMS normalisé",
            ],
            boundary_rows,
        ))
        add()

    # -------------------------------------------------------------
    # Déplacements des transitions
    # -------------------------------------------------------------

    if isinstance(boundary_positions, list) and boundary_positions:

        grouped_positions: dict[float, list[dict[str, Any]]] = {}

        for item in boundary_positions:

            if not isinstance(item, dict):
                continue

            start = finite(item.get("start"))

            if start is None:
                continue

            grouped_positions.setdefault(start, []).append(item)

        position_rows = []

        for start in sorted(grouped_positions):

            records = grouped_positions[start]

            delta_r = [
                abs(value)
                for item in records
                if (
                    value := finite(
                        item.get("delta_r_star")
                    )
                ) is not None
            ]

            delta_log = [
                abs(value)
                for item in records
                if (
                    value := finite(
                        item.get("delta_log10_eps_minus")
                    )
                ) is not None
            ]

            position_rows.append([
                fmt(start),
                scientific(max(delta_r)) if delta_r else "—",
                scientific(max(delta_log)) if delta_log else "—",
            ])

        if position_rows:

            add("### Déplacements maximaux par rapport au départ de référence")
            add()

            add(markdown_table(
                [
                    "Départ comparé",
                    "Déplacement maximal en r*",
                    "Déplacement maximal en log10(epsilon-)",
                ],
                position_rows,
            ))
            add()

    add(
        "Cette expérience évalue la sensibilité numérique à la "
        "position finie où la condition asymptotique entrante "
        "est imposée. Elle ne démontre pas à elle seule la "
        "validité physique du potentiel radial."
    )
    add()

    # -----------------------------------------------------------------
    # 10. SYNTHÈSE DES RÉSULTATS
    # -----------------------------------------------------------------

    add("## 10. Synthèse des résultats numériques")
    add()

    add(
        "Les six campagnes documentent plusieurs propriétés "
        "numériques distinctes :"
    )
    add()

    add(
        "1. Le raffinement du maillage examine la stabilité "
        "des transitions aux résolutions 7 200, 14 400 et 28 800."
    )

    add(
        "2. L'étude de représentabilité examine séparément "
        "quatre résolutions, jusqu'à 57 600 points."
    )

    add(
        "3. L'étude de l'opérateur compare les contributions "
        "numériques et la reconstruction de Q."
    )

    add(
        "4. L'identité du courant compare plusieurs formulations "
        "de la dérivée seconde de l'amplitude."
    )

    add(
        "5. Le courant initial analytique est comparé au courant "
        "produit par l'intégration."
    )

    add(
        "6. La frontière initiale est déplacée afin d'évaluer "
        "la sensibilité des résultats sur un intervalle commun."
    )

    add()

    add(
        "Ces éléments constituent une documentation de "
        "reproductibilité numérique pour la configuration étudiée."
    )
    add()

    # -----------------------------------------------------------------
    # 11. LIMITES SCIENTIFIQUES
    # -----------------------------------------------------------------

    add("## 11. Limites scientifiques")
    add()

    add(
        "La dérivation physique de W, la définition complète du champ, "
        "la transformation radiale et l'opérateur retenu nécessitent "
        "une validation indépendante."
    )
    add()

    add(
        "Les transitions situées dans la région où r n'est plus "
        "représentable distinctement en float64 doivent être "
        "interprétées en tenant compte de cette limite de précision. "
        "Leur stabilité en z et en r* ne suffit pas à valider "
        "indépendamment l'opérateur radial."
    )
    add()

    add(
        "Une formulation de l'opérateur directement en coordonnée "
        "logarithmique z reste à dériver et à comparer au calcul actuel."
    )
    add()

    add(
        "Une seule configuration de spin, de fréquence et de mode "
        "est documentée dans ce dossier. Les transitions observées "
        "ne constituent pas une loi universelle démontrée."
    )
    add()

    # -----------------------------------------------------------------
    # 12. ANOMALIES DE MÉTADONNÉES
    # -----------------------------------------------------------------

    add("## 12. Anomalies de métadonnées")
    add()

    add(
        "Le rapport agrégé de représentabilité comporte une "
        "incohérence entre le compteur des transitions avant "
        "la zone non représentable et les classifications "
        "individuelles détaillées."
    )
    add()

    add(
        "Le champ `r_plateau` du rapport historique de l'audit "
        "d'identité du courant indique une valeur incohérente "
        "pour les transitions. Le code original ne vérifiait pas "
        "correctement l'égalité entre les deux rayons adjacents."
    )
    add()

    add(
        "Les rapports historiques sont conservés sans modification. "
        "Les corrections apportées aux scripts d'audit doivent "
        "être distinguées des résultats historiques déjà enregistrés."
    )
    add()

    add(
        "La concordance de reconstruction de Q dans l'audit "
        "de l'opérateur constitue une vérification numérique "
        "interne, et non une validation indépendante de la formule."
    )
    add()

    # -----------------------------------------------------------------
    # 13. STATUT FINAL
    # -----------------------------------------------------------------

    add("## 13. Statut final")
    add()

    add(
        "**Reproductibilité numérique exploratoire étayée "
        "pour une configuration Kerr de référence.**"
    )
    add()

    add(
        "Le dossier documente le comportement du maillage, "
        "la représentabilité radiale, le conditionnement "
        "de l'opérateur, l'identité du courant et la sensibilité "
        "aux conditions initiales."
    )
    add()

    add(
        "La validité physique indépendante de la construction "
        "de Q, le traitement de la région de perte de représentabilité "
        "et la généralisation à d'autres configurations restent "
        "à examiner."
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


# =====================================================================
# PROGRAMME PRINCIPAL
# =====================================================================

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
        help="Chemin du Markdown généré.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Autorise le remplacement du fichier de sortie "
            "après vérification."
        ),
    )

    args = parser.parse_args()

    # Fichier :
    # <racine>/experiments/cauchy_validation/build_...py
    #
    # parents[2] correspond à la racine du dépôt.

    root = Path(__file__).resolve().parents[2]

    print("=== INVENTAIRE DES DONNÉES ===")

    loaded, inventory, problems = build_dataset_inventory(root)

    print(f"Audits chargés : {len(loaded)} / 6")
    print(f"Fichiers inventoriés : {len(inventory)}")

    if problems:

        for problem in problems:
            print(
                "[ERREUR]",
                problem,
                file=sys.stderr,
            )

        print(
            "Génération annulée : données manquantes "
            "ou invalides.",
            file=sys.stderr,
        )

        return 2

    if len(loaded) != len(DATASETS):

        print(
            "Génération annulée : les six ensembles "
            "ne sont pas disponibles.",
            file=sys.stderr,
        )

        return 2

    if len(inventory) != 18:

        print(
            "Génération annulée : l'inventaire ne contient "
            "pas les 18 fichiers attendus.",
            file=sys.stderr,
        )

        return 2

    # -----------------------------------------------------------------
    # DESTINATION
    # -----------------------------------------------------------------

    output = args.output

    if output is None:

        output = (
            root
            / "docs"
            / "validation"
            / "cauchy_numerical_validation.generated.md"
        )

    elif not output.is_absolute():

        output = root / output

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = output.resolve()

    if output.exists() and not args.overwrite:

        print(
            f"Destination existante : {output}",
            file=sys.stderr,
        )

        print(
            "Utiliser --overwrite seulement après sauvegarde.",
            file=sys.stderr,
        )

        return 3

    # -----------------------------------------------------------------
    # CONSTRUCTION DU DOCUMENT
    # -----------------------------------------------------------------

    document = build_document(
        loaded,
        inventory,
    )

    # -----------------------------------------------------------------
    # ÉCRITURE ATOMIQUE
    # -----------------------------------------------------------------

    temporary: Path | None = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=output.name + ".",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as handle:

            temporary = Path(handle.name)

            handle.write(document)
            handle.flush()

        temporary.replace(output)
        temporary = None

    finally:

        if (
            temporary is not None
            and temporary.exists()
        ):
            temporary.unlink()

    # -----------------------------------------------------------------
    # BILAN
    # -----------------------------------------------------------------

    print()
    print("=== SYNTHÈSE GÉNÉRÉE ===")
    print("Fichier :", output)
    print("Caractères :", len(document))
    print("SHA-256 :", sha256_file(output))
    print("Audits utilisés :", len(loaded))
    print("Rapports JSON lus :", len(loaded))
    print("CSV lus :", len(loaded))
    print("Fichiers inventoriés :", len(inventory))
    print("GÉNÉRATION TERMINÉE")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
