
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO — Contrôle d'intégrité du lot Cauchy de 21 fichiers.

Vérifie :
    - les 2 documents Markdown ;
    - les 6 scripts d'audit ;
    - le générateur de synthèse ;
    - les 6 rapports JSON ;
    - les 6 fichiers CSV.

Contrôle séparément :
    1. le dossier extrait KNO_CAUCHY_21_FICHIERS ;
    2. le dépôt local KNO-REPOSITORY-WIN.

Vérifications :
    - présence des fichiers ;
    - taille et empreinte SHA-256 ;
    - syntaxe Python par AST, sans exécution ;
    - validité JSON ;
    - structure CSV ;
    - encodage UTF-8 des documents Markdown.

Ce script est en lecture seule.
Il ne copie, ne déplace, ne supprime et ne modifie aucun fichier.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


# =====================================================================
# CONFIGURATION
# =====================================================================

EXPECTED_SOURCE_DIR = "KNO_CAUCHY_21_FICHIERS"

EXPECTED_FILES = [
    # ---------------------------------------------------------
    # DOCUMENTS MARKDOWN : 2
    # ---------------------------------------------------------

    (
        "docs/validation/cauchy_numerical_validation.md",
        "markdown",
    ),
    (
        "docs/validation/cauchy_numerical_validation.generated.md",
        "markdown",
    ),

    # ---------------------------------------------------------
    # SCRIPTS D'AUDIT : 6
    # ---------------------------------------------------------

    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_grid_refinement.py",
        "python",
    ),
    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_representability_refinement.py",
        "python",
    ),
    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_operator_terms.py",
        "python",
    ),
    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_current_identity.py",
        "python",
    ),
    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_initial_current.py",
        "python",
    ),
    (
        "experiments/cauchy_validation/audits/"
        "audit_cauchy_initial_boundary.py",
        "python",
    ),

    # ---------------------------------------------------------
    # GÉNÉRATEUR : 1
    # ---------------------------------------------------------

    (
        "experiments/cauchy_validation/"
        "build_cauchy_numerical_validation.py",
        "python",
    ),

    # ---------------------------------------------------------
    # RAPPORTS ET DONNÉES JSON / CSV : 12
    # ---------------------------------------------------------

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "grid_refinement/grid_refinement_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "grid_refinement/grid_refinement_transitions.csv",
        "csv",
    ),

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "representability/representability_refinement_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "representability/representability_transitions.csv",
        "csv",
    ),

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "operator_terms/operator_terms_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "operator_terms/operator_terms_endpoints.csv",
        "csv",
    ),

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "current_identity/current_identity_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "current_identity/current_identity_transitions.csv",
        "csv",
    ),

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "initial_current/initial_current_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "initial_current/initial_current_transitions.csv",
        "csv",
    ),

    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "initial_boundary/initial_boundary_report.json",
        "json",
    ),
    (
        "experiments/cauchy_validation/results/2026-12-10/"
        "initial_boundary/initial_boundary_transitions.csv",
        "csv",
    ),
]


# =====================================================================
# STRUCTURE DES RÉSULTATS
# =====================================================================

@dataclass
class FileResult:
    relative_path: str
    file_type: str
    status: str
    size: int | None = None
    sha256: str | None = None
    detail: str = ""


# =====================================================================
# EMPREINTES
# =====================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# =====================================================================
# VALIDATION DES FORMATS
# =====================================================================

def validate_python(path: Path) -> str:
    """
    Analyse la syntaxe Python sans importer ni exécuter le script.
    """

    source = path.read_text(encoding="utf-8-sig")

    ast.parse(
        source,
        filename=str(path),
    )

    return "Syntaxe Python valide (AST)."


def reject_nonstandard_json_constant(value: str):
    raise ValueError(
        f"Constante JSON non standard interdite : {value}"
    )


def validate_json(path: Path) -> str:
    """Vérifie la syntaxe JSON et le type de la racine."""

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:
        data = json.load(
            handle,
            parse_constant=reject_nonstandard_json_constant,
        )

    if not isinstance(data, dict):
        raise ValueError(
            "La racine JSON doit être un objet."
        )

    return f"JSON valide, {len(data)} clés de premier niveau."


def validate_csv(path: Path) -> str:
    """Vérifie l'en-tête et la cohérence des colonnes CSV."""

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.reader(handle)

        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("CSV vide.")

        if not header:
            raise ValueError("En-tête CSV absent.")

        if any(not column.strip() for column in header):
            raise ValueError("Nom de colonne CSV vide.")

        if len(header) != len(set(header)):
            raise ValueError("Colonnes CSV dupliquées.")

        row_count = 0

        for line_number, row in enumerate(reader, start=2):

            if len(row) != len(header):
                raise ValueError(
                    f"Ligne {line_number} : "
                    f"{len(row)} colonnes au lieu de {len(header)}."
                )

            row_count += 1

    if row_count == 0:
        raise ValueError("CSV sans ligne de données.")

    return (
        f"CSV valide, {row_count} lignes de données, "
        f"{len(header)} colonnes."
    )


def validate_markdown(path: Path) -> str:
    """Vérifie le décodage UTF-8 et le contenu du Markdown."""

    content = path.read_text(
        encoding="utf-8-sig",
    )

    if not content.strip():
        raise ValueError("Document Markdown vide.")

    return (
        f"Markdown UTF-8 valide, "
        f"{len(content)} caractères."
    )


VALIDATORS: dict[str, Callable[[Path], str]] = {
    "python": validate_python,
    "json": validate_json,
    "csv": validate_csv,
    "markdown": validate_markdown,
}


# =====================================================================
# CONTRÔLE D'UN FICHIER
# =====================================================================

def inspect_file(
    root: Path,
    relative_path: str,
    file_type: str,
) -> FileResult:

    path = root / Path(relative_path)

    if not path.is_file():
        return FileResult(
            relative_path=relative_path,
            file_type=file_type,
            status="ABSENT",
            detail="Fichier introuvable.",
        )

    try:
        size = path.stat().st_size

        if size == 0:
            return FileResult(
                relative_path=relative_path,
                file_type=file_type,
                status="INVALIDE",
                size=0,
                detail="Fichier vide.",
            )

        digest = sha256_file(path)
        detail = VALIDATORS[file_type](path)

        return FileResult(
            relative_path=relative_path,
            file_type=file_type,
            status="VALIDE",
            size=size,
            sha256=digest,
            detail=detail,
        )

    except (
        OSError,
        UnicodeError,
        SyntaxError,
        ValueError,
        TypeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exc:

        return FileResult(
            relative_path=relative_path,
            file_type=file_type,
            status="INVALIDE",
            size=path.stat().st_size if path.exists() else None,
            detail=f"{type(exc).__name__} : {exc}",
        )


# =====================================================================
# CONTRÔLE D'UN ENSEMBLE
# =====================================================================

def inspect_root(
    label: str,
    root: Path,
) -> list[FileResult]:

    print()
    print("=" * 76)
    print(f"CONTRÔLE : {label}")
    print("=" * 76)
    print("Racine :", root)
    print()

    results = []

    for relative_path, file_type in EXPECTED_FILES:

        result = inspect_file(
            root,
            relative_path,
            file_type,
        )

        results.append(result)

        symbol = {
            "VALIDE": "[OK]",
            "ABSENT": "[ABSENT]",
            "INVALIDE": "[ERREUR]",
        }.get(result.status, "[?]")

        print(
            f"{symbol:10} {relative_path}"
        )

        if result.status == "VALIDE":
            print(
                f"           {result.size:,} octets | "
                f"SHA-256 : {result.sha256[:16]}..."
            )
            print(
                f"           {result.detail}"
            )
        else:
            print(
                f"           {result.detail}"
            )

    valid = sum(
        item.status == "VALIDE"
        for item in results
    )

    absent = sum(
        item.status == "ABSENT"
        for item in results
    )

    invalid = sum(
        item.status == "INVALIDE"
        for item in results
    )

    print()
    print("-" * 76)
    print(f"Fichiers attendus : {len(EXPECTED_FILES)}")
    print(f"Valides           : {valid}")
    print(f"Absents           : {absent}")
    print(f"Invalides         : {invalid}")
    print("-" * 76)

    return results


# =====================================================================
# SYNTHÈSE
# =====================================================================

def summarize(
    source_results: list[FileResult],
    target_results: list[FileResult],
) -> int:

    print()
    print("=" * 76)
    print("BILAN GLOBAL DU LOT CAUCHY")
    print("=" * 76)

    source_ok = all(
        item.status == "VALIDE"
        for item in source_results
    )

    target_ok = all(
        item.status == "VALIDE"
        for item in target_results
    )

    print(
        "Archive extraite :",
        "INTÉGRITÉ VALIDÉE" if source_ok else "CONTRÔLE INCOMPLET",
    )

    print(
        "Dépôt local      :",
        "21 FICHIERS VALIDÉS" if target_ok else "TRANSFERT INCOMPLET",
    )

    print()

    if source_ok and target_ok:

        print(
            "RÉSULTAT : les 21 fichiers sont présents "
            "et structurellement valides dans les deux emplacements."
        )

        print(
            "Les empreintes SHA-256 sont disponibles pour "
            "une comparaison ou une traçabilité ultérieure."
        )

        return 0

    if not source_ok:

        print(
            "RÉSULTAT : l'archive extraite présente des fichiers "
            "absents ou invalides."
        )

        return 1

    print(
        "RÉSULTAT : l'archive est valide, mais le dépôt local "
        "ne contient pas encore les 21 fichiers valides."
    )

    return 2


# =====================================================================
# PROGRAMME PRINCIPAL
# =====================================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Contrôle en lecture seule des 21 fichiers "
            "du lot KNO Cauchy."
        )
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Dossier de l'archive extraite.",
    )

    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Racine du dépôt local à vérifier.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent

    source_root = (
        args.source
        if args.source is not None
        else script_dir / EXPECTED_SOURCE_DIR
    )

    target_root = (
        args.target
        if args.target is not None
        else script_dir
    )

    if not source_root.is_absolute():
        source_root = script_dir / source_root

    if not target_root.is_absolute():
        target_root = script_dir / target_root

    source_root = source_root.resolve()
    target_root = target_root.resolve()

    if not source_root.is_dir():

        print(
            "ERREUR : dossier source introuvable :",
            source_root,
            file=sys.stderr,
        )

        return 3

    if not target_root.is_dir():

        print(
            "ERREUR : dépôt cible introuvable :",
            target_root,
            file=sys.stderr,
        )

        return 3

    print()
    print("KNO — CONTRÔLE D'INTÉGRITÉ DES 21 FICHIERS")
    print("Mode : lecture seule")
    print("Aucune copie, suppression ou modification.")

    source_results = inspect_root(
        "ARCHIVE EXTRAITE",
        source_root,
    )

    target_results = inspect_root(
        "DÉPÔT LOCAL",
        target_root,
    )

    return summarize(
        source_results,
        target_results,
    )


if __name__ == "__main__":
    raise SystemExit(main())
