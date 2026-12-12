
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Générateur de synthèse scientifique Cauchy/Kerr.

Lit six rapports JSON et six fichiers CSV.
Vérifie leur présence, leur lisibilité et leur structure minimale.
Calcule les empreintes SHA-256 des fichiers utilisés.
Produit une synthèse Markdown lisible en français.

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

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

DATE_TAG = "2026-12-10"

EXPERIMENT_RELATIVE = Path(
    "experiments",
    "cauchy_validation",
)

AUDIT_RELATIVE = EXPERIMENT_RELATIVE / "audits"

DATASETS = {
    "grid_refinement": {
        "title": "Raffinement du maillage",
        "source": (
            "results_cauchy_grid_refinement/"
            "20261210T181001Z"
        ),
        "json": "grid_refinement_report.json",
        "csv": "grid_refinement_transitions.csv",
        "audit": "audit_cauchy_grid_refinement.py",
    },
    "representability": {
        "title": "Représentabilité radiale",
        "source": (
            "results_cauchy_representability_refinement/"
            "20261210T215628Z"
        ),
        "json": "representability_refinement_report.json",
        "csv": "representability_transitions.csv",
        "audit": "audit_cauchy_representability_refinement.py",
    },
    "operator_terms": {
        "title": "Décomposition de l'opérateur radial",
        "source": (
            "results_cauchy_operator_terms/"
            "20261210T221504Z"
        ),
        "json": "operator_terms_report.json",
        "csv": "operator_terms_endpoints.csv",
        "audit": "audit_cauchy_operator_terms.py",
    },
    "current_identity": {
        "title": "Identité du courant",
        "source": (
            "results_cauchy_current_identity/"
            "20261210T221830Z"
        ),
        "json": "current_identity_report.json",
        "csv": "current_identity_transitions.csv",
        "audit": "audit_cauchy_current_identity.py",
    },
    "initial_current": {
        "title": "Courant initial analytique",
        "source": (
            "results_cauchy_initial_current/"
            "20261210T225055Z"
        ),
        "json": "initial_current_report.json",
        "csv": "initial_current_transitions.csv",
        "audit": "audit_cauchy_initial_current.py",
    },
    "initial_boundary": {
        "title": "Sensibilité à la frontière initiale",
        "source": (
            "results_cauchy_initial_boundary/"
            "20261210T225319Z"
        ),
        "json": "initial_boundary_report.json",
        "csv": "initial_boundary_transitions.csv",
        "audit": "audit_cauchy_initial_boundary.py",
    },
}


# ---------------------------------------------------------------------
# INTÉGRITÉ ET LECTURE DES FICHIERS
# ---------------------------------------------------------------------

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
    """Charge un JSON et vérifie que sa racine est un objet."""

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
    """
    Vérifie la présence d'un en-tête et d'au moins une ligne.

    Les CSV sont lus automatiquement. Ils ne sont pas destinés
    à une inspection manuelle pour consulter les conclusions.
    """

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

    if any(None in row for row in rows):
        raise ValueError(
            f"Nombre de colonnes incohérent dans le CSV : {path}"
        )

    return {
        "rows": len(rows),
        "columns": len(fields),
        "fields": fields,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


# ---------------------------------------------------------------------
# LOCALISATION DES RÉSULTATS
# ---------------------------------------------------------------------

def dataset_directory_candidates(
    root: Path,
    spec: dict[str, Any],
) -> list[Path]:
    """
    Construit les emplacements possibles des résultats.

    Les scripts d'audit écrivent leurs résultats relativement
    à leur propre dossier. D'autres exports peuvent être rangés
    dans le dossier partagé results/2026-12-10.

    Aucun emplacement n'est choisi arbitrairement :
    une ambiguïté entraîne un arrêt explicite.
    """

    source = Path(spec["source"])

    candidates = [
        root / source,
        root / AUDIT_RELATIVE / source,
        root / EXPERIMENT_RELATIVE / source,
        root / EXPERIMENT_RELATIVE / "results" / DATE_TAG,
    ]

    # Élimination des doublons sans modifier l'ordre.
    unique = []
    seen = set()

    for candidate in candidates:
        resolved = candidate.resolve()

        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)

    return unique


def locate_dataset_directory(
    root: Path,
    key: str,
    spec: dict[str, Any],
) -> tuple[Path | None, list[Path]]:
    """
    Localise un dossier contenant le JSON et le CSV attendus.

    Retourne :
        (dossier, candidats examinés)

    Si plusieurs dossiers contiennent simultanément le JSON
    et le CSV, retourne None : la sélection serait ambiguë.
    """

    candidates = dataset_directory_candidates(
        root,
        spec,
    )

    valid_directories = []

    for directory in candidates:
        json_path = directory / spec["json"]
        csv_path = directory / spec["csv"]

        if (
            json_path.is_file()
            and csv_path.is_file()
        ):
            valid_directories.append(directory)

    if len(valid_directories) == 1:
        return valid_directories[0], candidates

    return None, candidates


# ---------------------------------------------------------------------
# INVENTAIRE DES SIX AUDITS
# ---------------------------------------------------------------------

def build_dataset_inventory(
    root: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[str],
]:
    """
    Charge les six ensembles de données.

    Chaque ensemble exige :
        - son script Python ;
        - son rapport JSON ;
        - son fichier CSV.
    """

    loaded: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    problems: list[str] = []

    audit_dir = root / AUDIT_RELATIVE

    for key, spec in DATASETS.items():
        audit_path = audit_dir / spec["audit"]

        if not audit_path.is_file():
            problems.append(
                f"Script d'audit absent : {audit_path}"
            )
            continue

        source_dir, candidates = locate_dataset_directory(
            root,
            key,
            spec,
        )

        if source_dir is None:
            matching_candidates = [
                str(directory)
                for directory in candidates
                if directory.is_dir()
            ]

            if matching_candidates:
                problems.append(
                    f"{key} : aucun emplacement unique contenant "
                    f"le JSON et le CSV attendus. "
                    f"Dossiers examinés : {matching_candidates}"
                )
            else:
                problems.append(
                    f"{key} : rapport JSON et CSV introuvables. "
                    f"Emplacements examinés : "
                    f"{[str(path) for path in candidates]}"
                )

            continue

        report_path = source_dir / spec["json"]
        csv_path = source_dir / spec["csv"]

        try:
            report = load_json(report_path)
            csv_info = inspect_csv(csv_path)

            audit_hash = sha256_file(audit_path)
            json_hash = sha256_file(report_path)

            loaded[key] = {
                "report": report,
                "json_path": report_path,
                "csv_path": csv_path,
                "audit_path": audit_path,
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


# ---------------------------------------------------------------------
# FORMATAGE ET EXTRACTION
# ---------------------------------------------------------------------

def finite(value: Any) -> float | None:
    """Convertit une valeur en nombre fini, sinon retourne None."""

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
    """Formate une valeur numérique sans afficher NaN ou Infinity."""

    if value is None:
        return "—"

    number = finite(value)

    if number is None:
        return str(value) if isinstance(value, str) else "—"

    return f"{number:.{digits}g}"


def scientific(value: Any) -> str:
    """Formate une valeur en notation scientifique."""

    number = finite(value)

    if number is None:
        return "—"

    return f"{number:.6e}"


def percent(value: Any, digits: int = 5) -> str:
    """Formate une fraction en pourcentage."""

    number = finite(value)

    if number is None:
        return "—"

    return f"{number * 100:.{digits}g} %"


def get_value(
    data: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    """Retourne la première valeur non nulle parmi les clés."""

    for key in keys:
        if key in data and data[key] is not None:
            return data[key]

    return default


def get_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrait les enregistrements depuis results."""

    records = report.get("results", [])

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


def get_run_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrait les calculs depuis runs."""

    records = report.get("runs", [])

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


def resolution_sort_key(record: dict[str, Any]) -> float:
    """Clé de tri numérique des résolutions."""

    value = finite(record.get("resolution"))

    if value is None:
        return -math.inf

    return value


def markdown_table(
    headers: list[str],
    rows: list[list[Any]],
) -> str:
    """Construit un tableau Markdown avec échappement des séparateurs."""

    if not headers:
        raise ValueError(
            "Un tableau Markdown doit avoir au moins une colonne."
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        if len(row) != len(headers):
            raise ValueError(
                "Une ligne de tableau ne correspond pas "
                "au nombre de colonnes."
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


# ---------------------------------------------------------------------
# GÉNÉRATION DU DOCUMENT
# ---------------------------------------------------------------------

def build_document(
    root: Path,
    loaded: dict[str, dict[str, Any]],
    inventory: list[dict[str, Any]],
) -> str:
    """Construit le rapport Markdown à partir des données chargées."""

    generated = datetime.now(timezone.utc).isoformat()

    parts: list[str] = []

    def add(value: str = "") -> None:
        parts.append(value)

    # ---------------------------------------------------------
    # En-tête
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # 1. Objet
    # ---------------------------------------------------------

    add("## 1. Objet")
    add()

    add(
        "Cette synthèse est générée à partir des six rapports JSON "
        "et des six fichiers CSV des audits. Les tableaux ci-dessous "
        "sont construits depuis les fichiers effectivement chargés."
    )
    add()

    add("L'équation radiale étudiée est :")
    add()
    add(r"\[\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.\]")
    add()

    add(
        "Le profil construit utilise la transformation "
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

    # ---------------------------------------------------------
    # 2. Inventaire
    # ---------------------------------------------------------

    add("## 2. Inventaire et provenance des fichiers")
    add()

    add(
        "Les empreintes SHA-256 identifient les fichiers présents "
        "au moment de la génération. Elles permettent de comparer "
        "ultérieurement les versions utilisées."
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
        "Ils sont lus automatiquement par ce générateur ; "
        "il n'est pas nécessaire de les ouvrir pour consulter "
        "les conclusions."
    )
    add()

    # ---------------------------------------------------------
    # 3. Configuration
    # ---------------------------------------------------------

    initial_report = loaded["initial_current"]["report"]
    parameters = initial_report.get("parameters", {})

    add("## 3. Configuration de référence")
    add()

    parameter_rows = [
        [
            "Masse Kerr M",
            get_value(parameters, "M", default=1),
        ],
        [
            "Paramètre de spin a",
            get_value(parameters, "a", default=0.5),
        ],
        [
            "Fréquence omega",
            get_value(parameters, "omega", default=0.8),
        ],
        [
            "Nombre angulaire l",
            get_value(parameters, "l", default=1),
        ],
        [
            "Nombre azimutal m",
            get_value(parameters, "m", default=1),
        ],
        [
            "Masse modale mu",
            get_value(parameters, "mu", default=0),
        ],
        [
            "Points",
            get_value(parameters, "points", default=57600),
        ],
        [
            "Tolérance relative",
            get_value(parameters, "rtol", default=1e-11),
        ],
        [
            "Tolérance absolue",
            get_value(parameters, "atol", default=1e-13),
        ],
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
    # 4. Raffinement du maillage
    # ---------------------------------------------------------

    grid = loaded["grid_refinement"]["report"]
    grid_runs = get_run_records(grid)

    add("## 4. Raffinement de la résolution spatiale")
    add()

    if grid_runs:
        add("### Résultats par résolution")
        add()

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

        # -----------------------------------------------------
        # Déplacements entre résolutions
        # -----------------------------------------------------

        add("### Déplacements entre les résolutions")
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

                delta_r = finite(item.get("delta_r_star"))
                delta_log = finite(item.get("delta_log10_eps"))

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
                    "Écart absolu maximal en r*",
                    "Écart absolu maximal en log10(epsilon)",
                    "Orientations conservées",
                ],
                displacement_rows,
            ))
            add()

        # -----------------------------------------------------
        # Profils normalisés
        # -----------------------------------------------------

        add("### Comparaison des profils normalisés")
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

        # -----------------------------------------------------
        # Vérifications complémentaires
        # -----------------------------------------------------

        if all(
            run.get("z_strictly_decreasing") is True
            for run in grid_runs
        ):
            add(
                "La coordonnée logarithmique z reste strictement "
                "décroissante dans tous les calculs de cette campagne."
            )
            add()

        counts = [
            run.get("transition_count")
            for run in grid_runs
        ]

        if counts and all(
            count == counts[0]
            for count in counts
        ):
            add(
                f"Les {counts[0]} transitions sont retrouvées "
                f"à chacune des {len(grid_runs)} résolutions "
                "de cette campagne."
            )
            add()

        if len(displacement_rows) >= 2:
            first_max = finite(displacement_rows[0][1])
            second_max = finite(displacement_rows[1][1])

            if (
                first_max is not None
                and second_max is not None
                and second_max < first_max
            ):
                add(
                    "Le déplacement maximal des positions interpolées "
                    "en r* diminue entre les deux derniers "
                    "raffinements successifs."
                )
                add()

        add(
            "La dérive relative du wronskien est rapportée "
            "pour chaque résolution dans le tableau précédent."
        )
        add()

        add(
            "Cette campagne contient trois résolutions : "
            "7 200, 14 400 et 28 800 points."
        )
        add()

        add(
            "**Interprétation :** ces comparaisons documentent "
            "la stabilité numérique des transitions dans les "
            "résolutions testées. L'écart du profil normalisé "
            "n'est pas strictement monotone entre les trois "
            "résolutions. Ce test ne constitue pas une validation "
            "physique indépendante de l'opérateur Q."
        )

    else:
        add(
            "Le rapport de raffinement ne contient pas de liste "
            "de calculs exploitable sous la clé runs."
        )

    add()

    # ---------------------------------------------------------
    # 5. Représentabilité radiale
    # ---------------------------------------------------------

    rep = loaded["representability"]["report"]
    rep_records = get_records(rep)

    add("## 5. Représentabilité radiale")
    add()

    rep_rows = []

    for record in rep_records:
        rep_rows.append([
            get_value(record, "resolution", default="—"),
            get_value(record, "nonrepresentable_points", default="—"),
            percent(
                record.get("nonrepresentable_fraction"),
            ),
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
    else:
        add(
            "Les détails sont conservés dans le rapport JSON "
            "de représentabilité."
        )

    add()

    add(
        "La coordonnée logarithmique z conserve l'ordre de "
        "l'inversion lorsque r perd sa résolution en float64. "
        "Le calcul de Delta doit utiliser les offsets :"
    )
    add()

    add(r"\[\Delta=-\epsilon_-\epsilon_+.\]")
    add()

    # ---------------------------------------------------------
    # Transitions détaillées de la résolution maximale
    # ---------------------------------------------------------

    if rep_records:
        records_with_resolution = [
            item
            for item in rep_records
            if finite(item.get("resolution")) is not None
        ]

        if records_with_resolution:
            final_record = max(
                records_with_resolution,
                key=resolution_sort_key,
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
                        fmt(
                            get_value(
                                item,
                                "log10_eps_minus",
                            )
                        ),
                        fmt(
                            get_value(
                                item,
                                "r_star",
                            )
                        ),
                        get_value(
                            item,
                            "zone",
                            "classification",
                            default="—",
                        ),
                        get_value(
                            item,
                            "plateau_bracket",
                            default=False,
                        ),
                    ])

                if rows:
                    add(
                        "### Classification détaillée "
                        "des transitions à la résolution maximale"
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

    add(
        "**Réserve :** le rapport agrégé initial comportait "
        "une incohérence dans le compteur des transitions "
        "avant la zone non représentable. Les classifications "
        "détaillées doivent être privilégiées."
    )
    add()

    add(
        "Cette campagne comporte quatre résolutions distinctes "
        "de celles utilisées dans le raffinement de maillage "
        "présenté à la section 4."
    )
    add()

    # ---------------------------------------------------------
    # 6. Opérateur radial
    # ---------------------------------------------------------

    operator = loaded["operator_terms"]["report"]

    add("## 6. Conditionnement de l'opérateur radial")
    add()

    add(
        "Nombre de transitions examinées : "
        f"{get_value(operator, 'transition_count', default='—')}."
    )
    add()

    add(
        "Le rapport de compensation utilisé pour deux contributions "
        "T1 et T2 est :"
    )
    add()

    add(r"\[C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.\]")
    add()

    add(
        "Une valeur faible indique une compensation importante. "
        "Les valeurs détaillées aux deux extrémités de chaque "
        "intervalle sont conservées dans le rapport JSON et le CSV."
    )
    add()

    q_difference = get_value(
        operator,
        "q_reconstruction_max_abs_difference",
    )

    if q_difference is not None:
        add(
            "Écart absolu maximal de reproduction de Q : "
            f"{fmt(q_difference, 12)}."
        )
        add()

    add(
        "Cette reproduction vérifie la fidélité de la transcription "
        "du calcul existant ; elle ne constitue pas une validation "
        "indépendante de la formule physique."
    )
    add()

    # ---------------------------------------------------------
    # 7. Conservation du courant
    # ---------------------------------------------------------

    current_report = loaded["current_identity"]["report"]
    current = current_report.get("current", {})
    counts = current_report.get("transition_counts", {})

    add("## 7. Conservation du courant radial")
    add()

    add(r"\[J=\operatorname{Im}(\psi^*\psi').\]")
    add()

    add(markdown_table(
        ["Mesure", "Valeur"],
        [
            [
                "Courant médian",
                fmt(current.get("median"), 15),
            ],
            [
                "Courant moyen",
                fmt(current.get("mean"), 15),
            ],
            [
                "Courant minimal",
                fmt(current.get("minimum"), 15),
            ],
            [
                "Courant maximal",
                fmt(current.get("maximum"), 15),
            ],
            [
                "Déviation relative maximale",
                fmt(
                    current.get(
                        "max_relative_deviation_from_median"
                    ),
                    8,
                ),
            ],
        ],
    ))
    add()

    if isinstance(counts, dict) and counts:
        add("Transitions par formulation :")
        add()

        rows = [
            [method, count]
            for method, count in counts.items()
        ]

        add(markdown_table(
            ["Formulation", "Transitions"],
            rows,
        ))
        add()

    # ---------------------------------------------------------
    # 8. Courant initial analytique
    # ---------------------------------------------------------

    initial = loaded["initial_current"]["report"]
    initial_current = initial.get("current", {})
    initial_counts = initial.get("transition_counts", {})

    add("## 8. Courant initial analytique")
    add()

    add(markdown_table(
        ["Mesure", "Valeur"],
        [
            [
                "k+",
                fmt(initial_current.get("k_plus"), 15),
            ],
            [
                "Courant initial analytique",
                fmt(initial_current.get("analytic_initial"), 15),
            ],
            [
                "Premier point intégré",
                fmt(initial_current.get("integrated_first_sample"), 15),
            ],
            [
                "Courant médian",
                fmt(initial_current.get("integrated_median"), 15),
            ],
            [
                "Écart médiane / initial",
                fmt(
                    initial_current.get(
                        "median_absolute_difference"
                    ),
                    8,
                ),
            ],
            [
                "Déviation relative maximale",
                fmt(
                    initial_current.get(
                        "max_relative_deviation_from_initial"
                    ),
                    8,
                ),
            ],
        ],
    ))
    add()

    if isinstance(initial_counts, dict) and initial_counts:
        add(markdown_table(
            ["Formulation", "Transitions"],
            [
                [name, count]
                for name, count in initial_counts.items()
            ],
        ))
        add()

    # ---------------------------------------------------------
    # 9. Sensibilité à la frontière initiale
    # ---------------------------------------------------------

    boundary = loaded["initial_boundary"]["report"]
    cases = boundary.get("cases", {})

    add("## 9. Sensibilité à la frontière initiale")
    add()

    rows = []

    if isinstance(cases, dict):
        for start, case in cases.items():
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

            rows.append([
                start,
                case.get("points", "—"),
                len(transitions),
                fmt(
                    case.get(
                        "current_relative_max_drift"
                    ),
                    8,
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

    if rows:
        add(markdown_table(
            [
                "Départ r*",
                "Points",
                "Transitions",
                "Dérive courant",
                "Écart médian",
                "Écart p95",
                "RMS normalisé",
            ],
            rows,
        ))
    else:
        add(
            "Aucun cas exploitable n'est disponible "
            "dans le rapport de frontière initiale."
        )

    add()

    add(
        "Les différences de profils et les déplacements des "
        "transitions sont évalués sur l'intervalle commun. "
        "Ces résultats concernent la position finie où la "
        "condition asymptotique entrante est imposée."
    )
    add()

    # ---------------------------------------------------------
    # 10. Conclusions numériques
    # ---------------------------------------------------------

    add("## 10. Conclusions numériques")
    add()

    add(
        "Pour la configuration de référence, les six audits "
        "documentent plusieurs aspects complémentaires."
    )
    add()

    # Raffinement
    add("### Raffinement du maillage")
    add()

    if grid_runs:
        grid_counts = [
            run.get("transition_count")
            for run in grid_runs
        ]

        if (
            grid_counts
            and all(
                count == grid_counts[0]
                for count in grid_counts
            )
        ):
            add(
                f"Le même nombre de transitions "
                f"({grid_counts[0]}) est retrouvé dans les "
                f"{len(grid_runs)} résolutions du raffinement."
            )
        else:
            add(
                "Le nombre de transitions est rapporté séparément "
                "pour chaque résolution dans la section 4."
            )

        add()

        add(
            "Les déplacements des positions interpolées et "
            "les différences de profils sont quantifiés "
            "dans les tableaux de la section 4."
        )
        add()

    # Représentabilité
    add("### Représentabilité")
    add()

    if rep_records:
        rep_counts = [
            record.get("transitions_count")
            for record in rep_records
        ]

        if (
            rep_counts
            and all(
                count == rep_counts[0]
                for count in rep_counts
            )
        ):
            add(
                f"Le nombre de transitions rapporté "
                f"({rep_counts[0]}) reste identique dans les "
                f"{len(rep_records)} résolutions de cette campagne."
            )
        else:
            add(
                "Les nombres de transitions et les points "
                "non représentables sont détaillés à la section 5."
            )

        add()

    # Courant
    add("### Courant")
    add()

    max_deviation = finite(
        current.get("max_relative_deviation_from_median")
    )

    if max_deviation is not None:
        add(
            "La déviation relative maximale du courant par "
            f"rapport à sa médiane est de {scientific(max_deviation)}."
        )
        add()

    initial_deviation = finite(
        initial_current.get(
            "max_relative_deviation_from_initial"
        )
    )

    if initial_deviation is not None:
        add(
            "La déviation relative maximale du courant intégré "
            "par rapport à sa valeur initiale analytique est de "
            f"{scientific(initial_deviation)}."
        )
        add()

    # Frontière initiale
    add("### Frontière initiale")
    add()

    boundary_positions = boundary.get(
        "position_comparisons",
        [],
    )

    if isinstance(boundary_positions, list) and boundary_positions:
        add(
            "Les déplacements des transitions entre les positions "
            "initiales testées sont enregistrés dans le rapport "
            "JSON et les résultats correspondants."
        )
        add()
    else:
        add(
            "La comparaison des profils sur l'intervalle commun "
            "est présentée à la section 9."
        )
        add()

    # ---------------------------------------------------------
    # 11. Limites scientifiques
    # ---------------------------------------------------------

    add("## 11. Limites scientifiques")
    add()

    add(
        "La dérivation physique de W, la définition complète "
        "du champ, la transformation radiale et l'opérateur "
        "retenu nécessitent une validation indépendante."
    )
    add()

    add(
        "Les transitions situées dans la région où r n'est plus "
        "représentable distinctement en float64 doivent être "
        "interprétées avec cette limite de précision à l'esprit. "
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
        "Une seule configuration de spin, fréquence et mode "
        "est documentée ici. Les transitions observées ne "
        "constituent pas une loi universelle démontrée."
    )
    add()

    # ---------------------------------------------------------
    # 12. Anomalies de métadonnées
    # ---------------------------------------------------------

    add("## 12. Anomalies de métadonnées")
    add()

    add(
        "Le rapport agrégé initial de représentabilité comporte "
        "une incohérence avec les classifications détaillées. "
        "Le compteur agrégé ne doit donc pas être interprété "
        "sans examiner les transitions individuelles."
    )
    add()

    add(
        "Le champ `r_plateau` d'une première version de l'audit "
        "d'identité du courant ne testait pas correctement "
        "l'égalité entre deux rayons adjacents. La correction "
        "du script doit être distinguée des résultats historiques "
        "produits par cette première version."
    )
    add()

    add(
        "Les rapports historiques sont conservés comme données "
        "de traçabilité. Leur contenu n'est pas réécrit "
        "par ce générateur."
    )
    add()

    # ---------------------------------------------------------
    # 13. Statut final
    # ---------------------------------------------------------

    add("## 13. Statut final")
    add()

    add(
        "**Reproductibilité numérique exploratoire étayée "
        "pour une configuration Kerr de référence.**"
    )
    add()

    add(
        "Les audits documentent le raffinement du maillage, "
        "la représentabilité radiale, le conditionnement "
        "de l'opérateur, l'identité du courant et la sensibilité "
        "à la condition initiale."
    )
    add()

    add(
        "La limite de représentabilité de r, le conditionnement "
        "de l'opérateur et sa validité physique indépendante "
        "restent à examiner."
    )
    add()

    add(
        "Ce dossier ne constitue ni une validation physique de Q, "
        "ni une loi asymptotique universelle, ni une validation TRL 4."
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


# ---------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ---------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Génère la synthèse numérique Cauchy/Kerr "
            "à partir des audits."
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

    # Le fichier se trouve sous :
    # <racine>/experiments/cauchy_validation/
    # parents[2] correspond donc à la racine du dépôt.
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
            "Génération annulée : données manquantes, ambiguës "
            "ou invalides.",
            file=sys.stderr,
        )

        return 2

    if len(loaded) != len(DATASETS):
        print(
            "Génération annulée : les six ensembles "
            "de données ne sont pas disponibles.",
            file=sys.stderr,
        )

        return 2

    # ---------------------------------------------------------
    # Destination
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # Construction du document
    # ---------------------------------------------------------

    document = build_document(
        root,
        loaded,
        inventory,
    )

    temporary: Path | None = None

    try:
        # Utilise un nom temporaire unique.
        # Un fichier temporaire préexistant n'est jamais supprimé.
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

    # ---------------------------------------------------------
    # Bilan
    # ---------------------------------------------------------

    print()
    print("=== SYNTHÈSE GÉNÉRÉE ===")
    print("Fichier :", output)
    print("Caractères :", len(document))
    print("SHA-256 :", sha256_file(output))
    print("Audits utilisés :", len(loaded))
    print("Résultats JSON lus :", len(loaded))
    print("CSV lus :", len(loaded))
    print("GÉNÉRATION TERMINÉE")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
