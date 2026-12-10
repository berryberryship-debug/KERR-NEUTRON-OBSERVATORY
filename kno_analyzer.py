
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO-AUTOBUILDER — Analyseur statique de dépôts Python.

Fonctions :
- Analyse AST sans importer ni exécuter le dépôt cible.
- Détection automatique des racines Python, notamment src/.
- Normalisation des noms de modules importables.
- Extraction des classes, fonctions et méthodes publiques.
- Inventaire des imports absolus et relatifs.
- Résolution des dépendances internes.
- Reconnaissance des namespace packages.
- Détection des imports internes non résolus.
- Détection des cycles de dépendances.
- Analyse indicative des tests.
- Détection des fonctions manifestement non implémentées.
- Rapports JSON et Markdown.

Conventions :
- Le chemin physique et le nom Python importable sont distincts.
- Les fichiers de tests sont inventoriés séparément.
- L'analyse statique ne prouve pas la validité physique
  ou scientifique du code.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys

from collections import defaultdict
from pathlib import Path
from typing import Any


VERSION = "3.0.0"

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "build",
    "dist",
    ".tox",
    ".nox",
    "kno_analysis_reports",
}

SKIP_FILES = {
    "setup.pyc",
}

STDLIB = set(getattr(sys, "stdlib_module_names", set()))

if not STDLIB:
    STDLIB = {
        "__future__", "abc", "argparse", "array", "ast",
        "asyncio", "base64", "collections", "concurrent",
        "contextlib", "copy", "csv", "dataclasses",
        "datetime", "decimal", "enum", "functools",
        "glob", "hashlib", "heapq", "inspect", "io",
        "itertools", "json", "logging", "math", "numbers",
        "operator", "os", "pathlib", "pickle", "random",
        "re", "shutil", "statistics", "string", "subprocess",
        "sys", "tempfile", "threading", "time", "tomllib",
        "traceback", "typing", "unittest", "urllib",
        "uuid", "warnings", "weakref", "xml", "zipfile",
    }


# ============================================================
# OUTILS GENERAUX
# ============================================================

def relative_path(path: Path, root: Path) -> str:
    """Retourne un chemin relatif portable."""

    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def read_text(path: Path) -> str:
    """Lit un fichier avec prise en charge du BOM UTF-8."""

    return path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )


def is_test_file(relative: Path) -> bool:
    """Reconnaît les fichiers de tests."""

    name = relative.name.lower()

    in_test_directory = any(
        part.lower() in {"tests", "test"}
        for part in relative.parts[:-1]
    )

    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or in_test_directory
    )


def is_stub(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    """
    Détecte les corps de fonctions manifestement non implémentés.

    Une fonction qui contient uniquement pass, ... ou raise
    NotImplementedError est considérée comme un squelette.
    """

    body = list(function.body)

    if body and isinstance(body[0], ast.Expr):
        value = body[0].value

        if isinstance(value, ast.Constant) and isinstance(
            value.value, str
        ):
            body = body[1:]

    if not body:
        return True

    if len(body) == 1:

        node = body[0]

        if isinstance(node, ast.Pass):
            return True

        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant):
                if node.value.value is Ellipsis:
                    return True

        if isinstance(node, ast.Raise):
            call = node.exc

            if isinstance(call, ast.Call):
                target = call.func

                if isinstance(target, ast.Name):
                    if target.id == "NotImplementedError":
                        return True

                if isinstance(target, ast.Attribute):
                    if target.attr == "NotImplementedError":
                        return True

    return False


def unparse(node: ast.AST | None) -> str:
    """Convertit un nœud AST en texte."""

    if node is None:
        return ""

    try:
        return ast.unparse(node)
    except Exception:
        return "?"


# ============================================================
# DETECTION DES RACINES PYTHON
# ============================================================

def detect_source_roots(root: Path) -> list[Path]:
    """
    Détecte les racines Python du dépôt.

    Priorité :
    1. src/ si ce répertoire contient des sources Python ;
    2. racine du dépôt.

    Le choix de src/ est volontairement explicite :
    le dossier doit exister et contenir des fichiers Python.
    """

    roots = []

    src = root / "src"

    if src.is_dir():

        has_python = any(
            src.rglob("*.py")
        )

        if has_python:
            roots.append(src)

    roots.append(root)

    return roots


def choose_source_root(
    path: Path,
    repository_root: Path,
    source_roots: list[Path],
) -> Path:
    """Choisit la racine Python la plus spécifique."""

    candidates = []

    for source_root in source_roots:

        try:
            path.relative_to(source_root)
            candidates.append(source_root)
        except ValueError:
            continue

    if not candidates:
        return repository_root

    return max(
        candidates,
        key=lambda item: len(item.parts),
    )


# ============================================================
# IDENTITE DES MODULES
# ============================================================

def module_parts(
    path: Path,
    root: Path,
    source_roots: list[Path] | None = None,
) -> tuple[list[str], bool]:
    """
    Retourne les composants du nom Python importable.

    Exemple :

        src/kno/spacetime/kerr_metric.py

    Devient :

        ["kno", "spacetime", "kerr_metric"]

    Le dossier src n'est pas un composant du package.
    """

    if source_roots is None:
        source_roots = detect_source_roots(root)

    source_root = choose_source_root(
        path,
        root,
        source_roots,
    )

    relative = path.relative_to(source_root).with_suffix("")

    parts = list(relative.parts)

    is_package = bool(
        parts and parts[-1] == "__init__"
    )

    if is_package:
        parts = parts[:-1]

    return parts, is_package


def module_name(
    path: Path,
    root: Path,
    source_roots: list[Path] | None = None,
) -> str:

    parts, _ = module_parts(
        path,
        root,
        source_roots,
    )

    return ".".join(parts) or "__root__"


# ============================================================
# EXTRACTION DES API
# ============================================================

def function_info(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, Any]:

    arguments = []

    for arg in node.args.posonlyargs:
        arguments.append(arg.arg)

    for arg in node.args.args:
        arguments.append(arg.arg)

    if node.args.vararg:
        arguments.append("*" + node.args.vararg.arg)

    for arg in node.args.kwonlyargs:
        arguments.append(arg.arg)

    if node.args.kwarg:
        arguments.append("**" + node.args.kwarg.arg)

    return {
        "name": node.name,
        "line": node.lineno,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "public": not node.name.startswith("_"),
        "arguments": arguments,
        "returns": unparse(node.returns),
        "decorators": [
            unparse(item)
            for item in node.decorator_list
        ],
        "skeleton": is_stub(node),
        "docstring": ast.get_docstring(node),
    }


def extract_api(tree: ast.Module) -> dict[str, Any]:

    functions = []
    classes = []
    constants = []

    for node in tree.body:

        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):

            functions.append(function_info(node))

        elif isinstance(node, ast.ClassDef):

            methods = []

            for member in node.body:

                if isinstance(
                    member,
                    (ast.FunctionDef, ast.AsyncFunctionDef),
                ):

                    methods.append(
                        function_info(member)
                    )

            classes.append({
                "name": node.name,
                "line": node.lineno,
                "public": not node.name.startswith("_"),
                "bases": [
                    unparse(base)
                    for base in node.bases
                ],
                "decorators": [
                    unparse(item)
                    for item in node.decorator_list
                ],
                "methods": methods,
                "docstring": ast.get_docstring(node),
            })

        elif isinstance(node, ast.Assign):

            for target in node.targets:

                if isinstance(target, ast.Name):
                    constants.append({
                        "name": target.id,
                        "line": node.lineno,
                        "public": not target.id.startswith("_"),
                    })

        elif isinstance(node, ast.AnnAssign):

            if isinstance(node.target, ast.Name):
                constants.append({
                    "name": node.target.id,
                    "line": node.lineno,
                    "public": not node.target.id.startswith("_"),
                })

    return {
        "functions": functions,
        "classes": classes,
        "constants": constants,
    }


# ============================================================
# EXTRACTION DES IMPORTS
# ============================================================

def extract_imports(tree: ast.Module) -> list[dict[str, Any]]:

    imports = []

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            for alias in node.names:

                imports.append({
                    "kind": "import",
                    "module": alias.name,
                    "names": [],
                    "level": 0,
                    "line": node.lineno,
                    "alias": alias.asname,
                })

        elif isinstance(node, ast.ImportFrom):

            imports.append({
                "kind": "from",
                "module": node.module or "",
                "names": [
                    alias.name
                    for alias in node.names
                ],
                "level": node.level,
                "line": node.lineno,
                "alias": None,
            })

    return sorted(
        imports,
        key=lambda item: (
            item["line"],
            item["module"],
        ),
    )


# ============================================================
# INVENTAIRE DES FICHIERS
# ============================================================

def collect_python_files(root: Path) -> list[Path]:

    files = []

    for current, directories, filenames in os.walk(root):

        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in SKIP_DIRS
        )

        for filename in filenames:

            if not filename.endswith(".py"):
                continue

            if filename in SKIP_FILES:
                continue

            files.append(
                Path(current) / filename
            )

    return sorted(files)


def analyze(
    root: Path,
) -> tuple[dict, list, list]:
    """
    Analyse tous les fichiers Python du dépôt.

    Aucun module du dépôt cible n'est importé ou exécuté.
    """

    root = root.resolve()

    source_roots = detect_source_roots(root)

    modules = {}
    syntax_errors = []
    test_files = []

    python_files = collect_python_files(root)

    for path in python_files:

        relative = path.relative_to(root)

        parts, is_package = module_parts(
            path,
            root,
            source_roots,
        )

        name = ".".join(parts) or "__root__"

        is_test = is_test_file(relative)

        try:
            source = read_text(path)

            tree = ast.parse(
                source,
                filename=str(path),
            )

        except SyntaxError as exc:

            syntax_errors.append({
                "file": relative.as_posix(),
                "error": (
                    f"ligne {exc.lineno}: {exc.msg}"
                ),
                "line": exc.lineno,
                "column": exc.offset,
            })

            continue

        except (OSError, UnicodeError) as exc:

            syntax_errors.append({
                "file": relative.as_posix(),
                "error": str(exc),
                "line": None,
                "column": None,
            })

            continue

        api = extract_api(tree)
        imports = extract_imports(tree)

        if is_test:

            test_files.append({
                "file": relative.as_posix(),
                "module": name,
                "imports": imports,
                "functions": api["functions"],
                "classes": api["classes"],
            })

        modules[name] = {
            "file": relative.as_posix(),
            "parts": parts,
            "is_package": is_package,
            "kind": (
                "test"
                if is_test
                else "module"
            ),
            "imports": imports,
            "functions": api["functions"],
            "classes": api["classes"],
            "constants": api["constants"],
        }

    return modules, syntax_errors, test_files


# ============================================================
# CLASSIFICATION DES IMPORTS
# ============================================================

def classify_import(
    top_level: str,
    repository_roots: set[str],
) -> str:

    if top_level in STDLIB:
        return "stdlib"

    if top_level in repository_roots:
        return "unresolved_internal"

    return "third_party"


# ============================================================
# RESOLUTION DES DEPENDANCES
# ============================================================

def resolve_dependencies(
    modules: dict,
) -> tuple[list, dict, list]:
    """
    Résout les imports internes.

    Les imports relatifs sont calculés selon le contexte
    package/module du fichier source.

    Les namespace packages sont reconnus même sans
    fichier __init__.py.
    """

    index = set(modules)

    namespace_packages = set()

    for name in index:

        if name == "__root__":
            continue

        parts = name.split(".")

        for depth in range(1, len(parts)):
            namespace_packages.add(
                ".".join(parts[:depth])
            )

    repository_roots = {
        name.split(".")[0]
        for name in index
        if name != "__root__"
    }

    repository_roots.update(
        name.split(".")[0]
        for name in namespace_packages
    )

    edges = set()
    external = defaultdict(set)
    unresolved = []

    for source_name, source_info in modules.items():

        source_parts = source_info["parts"]
        is_package = source_info["is_package"]

        for imported in source_info["imports"]:

            level = imported["level"]
            imported_module = imported["module"]
            imported_names = imported["names"]

            candidate = ""
            top_level = None
            targets = set()
            namespace_resolved = False

            # ------------------------------------------------
            # IMPORT RELATIF
            # ------------------------------------------------

            if level:

                base = (
                    list(source_parts)
                    if is_package
                    else source_parts[:-1]
                )

                cut = level - 1

                if cut > len(base):

                    unresolved.append({
                        "source": source_name,
                        "import": (
                            "." * level + imported_module
                        ),
                        "line": imported["line"],
                    })

                    continue

                if cut:
                    base = base[:-cut]

                candidate_parts = list(base)

                if imported_module:
                    candidate_parts.extend(
                        imported_module.split(".")
                    )

                candidate = ".".join(candidate_parts)

            # ------------------------------------------------
            # IMPORT ABSOLU
            # ------------------------------------------------

            else:

                candidate = imported_module

                if candidate:
                    top_level = candidate.split(".")[0]

            # ------------------------------------------------
            # FROM ... IMPORT ...
            # ------------------------------------------------

            if imported["kind"] == "from":

                if candidate in index:
                    targets.add(candidate)

                elif candidate in namespace_packages:
                    namespace_resolved = True

                for imported_name in imported_names:

                    if imported_name == "*":
                        continue

                    submodule = (
                        f"{candidate}.{imported_name}"
                        if candidate
                        else imported_name
                    )

                    if submodule in index:
                        targets.add(submodule)

                    elif submodule in namespace_packages:
                        namespace_resolved = True

            # ------------------------------------------------
            # IMPORT DIRECT
            # ------------------------------------------------

            else:

                if candidate in index:
                    targets.add(candidate)

                elif candidate in namespace_packages:
                    namespace_resolved = True

            targets.discard(source_name)

            # ------------------------------------------------
            # ENREGISTREMENT
            # ------------------------------------------------

            if targets:

                for target in targets:
                    edges.add(
                        (source_name, target)
                    )

            elif namespace_resolved:
                continue

            elif top_level is not None:

                classification = classify_import(
                    top_level,
                    repository_roots,
                )

                if classification == "unresolved_internal":

                    unresolved.append({
                        "source": source_name,
                        "import": candidate,
                        "line": imported["line"],
                    })

                else:

                    external[classification].add(
                        top_level
                    )

            else:

                unresolved.append({
                    "source": source_name,
                    "import": (
                        "." * level + imported_module
                    ),
                    "line": imported["line"],
                })

    resolved_edges = [
        {
            "from": source,
            "to": target,
        }
        for source, target in sorted(edges)
    ]

    external_result = {
        category: sorted(names)
        for category, names in sorted(external.items())
    }

    unique_unresolved = []
    seen = set()

    for item in unresolved:

        key = (
            item["source"],
            item["import"],
            item["line"],
        )

        if key not in seen:
            seen.add(key)
            unique_unresolved.append(item)

    return (
        resolved_edges,
        external_result,
        unique_unresolved,
    )


# ============================================================
# DETECTION DES CYCLES
# ============================================================

def find_cycles(
    modules: dict,
    edges: list,
) -> list:
    """
    Détecte les cycles de dépendances avec Tarjan.

    L'algorithme est itératif pour éviter de modifier
    la limite globale de récursion Python.
    """

    graph = {
        name: []
        for name in modules
    }

    for edge in edges:

        source = edge["from"]
        target = edge["to"]

        if source in graph and target in graph:
            graph[source].append(target)

    for name in graph:
        graph[name] = sorted(set(graph[name]))

    index_counter = 0
    indices = {}
    lowlinks = {}
    stack = []
    on_stack = set()
    components = []

    for start in sorted(graph):

        if start in indices:
            continue

        frames = [
            (start, iter(graph[start]), None)
        ]

        while frames:

            node, children, parent = frames[-1]

            if node not in indices:

                indices[node] = index_counter
                lowlinks[node] = index_counter
                index_counter += 1

                stack.append(node)
                on_stack.add(node)

            try:
                child = next(children)

            except StopIteration:

                frames.pop()

                if parent is not None:
                    lowlinks[parent] = min(
                        lowlinks[parent],
                        lowlinks[node],
                    )

                if lowlinks[node] == indices[node]:

                    component = []

                    while stack:

                        member = stack.pop()
                        on_stack.remove(member)
                        component.append(member)

                        if member == node:
                            break

                    if len(component) > 1:
                        components.append(
                            sorted(component)
                        )

                    elif node in graph[node]:
                        components.append([node])

                continue

            if child not in indices:

                frames.append((
                    child,
                    iter(graph[child]),
                    node,
                ))

            elif child in on_stack:

                lowlinks[node] = min(
                    lowlinks[node],
                    indices[child],
                )

    return sorted(
        components,
        key=lambda component: tuple(component),
    )


# ============================================================
# ANALYSE DES TESTS
# ============================================================

def analyze_tests(
    test_files: list,
    modules: dict,
) -> dict:

    test_imports = set()
    tested_modules = set()

    for test in test_files:

        for imported in test["imports"]:

            module = imported["module"]

            if module:
                test_imports.add(module)

            for name in imported["names"]:

                if name != "*":
                    test_imports.add(
                        f"{module}.{name}"
                        if module
                        else name
                    )

    module_names = set(modules)

    for imported in test_imports:

        if imported in module_names:
            tested_modules.add(imported)
            continue

        candidates = [
            name
            for name in module_names
            if imported.startswith(name + ".")
        ]

        if candidates:
            tested_modules.add(
                max(candidates, key=len)
            )

    production_modules = {
        name
        for name, info in modules.items()
        if info["kind"] == "module"
    }

    return {
        "test_file_count": len(test_files),
        "test_files": [
            item["file"]
            for item in test_files
        ],
        "modules_referenced_by_test_imports": sorted(
            tested_modules
        ),
        "modules_without_detected_test_import": sorted(
            production_modules - tested_modules
        ),
        "note": (
            "Analyse indicative des imports. "
            "Elle ne prouve pas qu'une fonction est testée "
            "ni que les tests réussissent."
        ),
    }


# ============================================================
# DETECTION DES SQUELETTES
# ============================================================

def detect_skeletons(modules: dict) -> list:

    skeletons = []

    for name, info in modules.items():

        functions = []

        for function in info["functions"]:

            if function["skeleton"]:
                functions.append(function["name"])

        for cls in info["classes"]:

            for method in cls["methods"]:

                if method["skeleton"]:
                    functions.append(
                        f"{cls['name']}.{method['name']}"
                    )

        if functions:

            skeletons.append({
                "module": name,
                "file": info["file"],
                "functions": sorted(functions),
            })

    return skeletons


# ============================================================
# MODULES ISOLES
# ============================================================

def detect_isolated_modules(
    modules: dict,
    edges: list,
) -> list:

    connected = set()

    for edge in edges:
        connected.add(edge["from"])
        connected.add(edge["to"])

    return sorted(
        name
        for name, info in modules.items()
        if info["kind"] == "module"
        and name not in connected
    )


# ============================================================
# CONSTRUCTION DU RAPPORT
# ============================================================

def build_report(root: Path) -> dict:

    root = root.resolve()

    modules, syntax_errors, test_files = analyze(root)

    edges, external, unresolved = resolve_dependencies(
        modules
    )

    cycles = find_cycles(
        modules,
        edges,
    )

    isolated = detect_isolated_modules(
        modules,
        edges,
    )

    skeletons = detect_skeletons(modules)

    tests = analyze_tests(
        test_files,
        modules,
    )

    return {
        "analyzer_version": VERSION,
        "root": str(root),
        "module_count": len(modules),
        "syntax_errors": syntax_errors,
        "modules": modules,
        "edges": edges,
        "external_imports": external,
        "unresolved_internal_imports": unresolved,
        "isolated_modules": isolated,
        "cycles": cycles,
        "skeleton_modules": skeletons,
        "tests": tests,
    }


# ============================================================
# RAPPORT MARKDOWN
# ============================================================

def create_markdown(report: dict) -> str:

    lines = []

    lines.append("# KNO — Analyse statique")
    lines.append("")
    lines.append(
        f"Version analyseur : {report['analyzer_version']}"
    )
    lines.append(f"Dépôt : `{report['root']}`")
    lines.append("")
    lines.append("## Synthèse")
    lines.append("")
    lines.append(
        f"- Modules : {report['module_count']}"
    )
    lines.append(
        f"- Erreurs syntaxiques : "
        f"{len(report['syntax_errors'])}"
    )
    lines.append(
        f"- Dépendances internes : "
        f"{len(report['edges'])}"
    )
    lines.append(
        f"- Imports non résolus : "
        f"{len(report['unresolved_internal_imports'])}"
    )
    lines.append(
        f"- Modules isolés : "
        f"{len(report['isolated_modules'])}"
    )
    lines.append(
        f"- Cycles : {len(report['cycles'])}"
    )
    lines.append(
        f"- Modules avec squelettes : "
        f"{len(report['skeleton_modules'])}"
    )
    lines.append("")

    lines.append("## Erreurs syntaxiques")
    lines.append("")

    if report["syntax_errors"]:

        for error in report["syntax_errors"]:

            lines.append(
                f"- `{error['file']}` : {error['error']}"
            )

    else:
        lines.append("Aucune erreur détectée.")

    lines.append("")
    lines.append("## Dépendances internes")
    lines.append("")

    for edge in report["edges"]:

        lines.append(
            f"- `{edge['from']}` → `{edge['to']}`"
        )

    if not report["edges"]:
        lines.append("Aucune arête interne détectée.")

    lines.append("")
    lines.append("## Imports internes non résolus")
    lines.append("")

    for item in report["unresolved_internal_imports"]:

        lines.append(
            f"- `{item['source']}` → "
            f"`{item['import']}` "
            f"(ligne {item['line']})"
        )

    if not report["unresolved_internal_imports"]:
        lines.append("Aucun.")

    lines.append("")
    lines.append("## Imports externes")
    lines.append("")

    for category, names in report["external_imports"].items():

        lines.append(f"### {category}")
        lines.append("")

        for name in names:
            lines.append(f"- `{name}`")

        lines.append("")

    lines.append("## Modules isolés")
    lines.append("")

    for name in report["isolated_modules"]:
        lines.append(f"- `{name}`")

    if not report["isolated_modules"]:
        lines.append("Aucun.")

    lines.append("")
    lines.append("## Cycles")
    lines.append("")

    for cycle in report["cycles"]:
        lines.append(
            "- " + " → ".join(
                f"`{name}`"
                for name in cycle
            )
        )

    if not report["cycles"]:
        lines.append("Aucun cycle détecté.")

    lines.append("")
    lines.append("## Squelettes")
    lines.append("")

    for item in report["skeleton_modules"]:

        lines.append(
            f"- `{item['module']}` : "
            + ", ".join(item["functions"])
        )

    if not report["skeleton_modules"]:
        lines.append("Aucun squelette détecté.")

    lines.append("")
    lines.append("## Tests")
    lines.append("")

    tests = report["tests"]

    lines.append(
        f"- Fichiers de tests : {tests['test_file_count']}"
    )

    lines.append(
        "- Modules référencés : "
        f"{len(tests['modules_referenced_by_test_imports'])}"
    )

    lines.append(
        "- Modules sans import de test détecté : "
        f"{len(tests['modules_without_detected_test_import'])}"
    )

    lines.append("")
    lines.append(f"> {tests['note']}")
    lines.append("")

    return "\n".join(lines)


# ============================================================
# ECRITURE DES RAPPORTS
# ============================================================

def write_reports(
    report: dict,
    output_dir: Path,
) -> tuple[Path, Path]:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = output_dir / "kno_analysis.json"
    markdown_path = output_dir / "kno_analysis.md"

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    markdown_path.write_text(
        create_markdown(report),
        encoding="utf-8",
    )

    return json_path, markdown_path


# ============================================================
# AFFICHAGE
# ============================================================

def print_summary(
    report: dict,
    json_path: Path,
    markdown_path: Path,
) -> None:

    print()
    print("=== ANALYSE STATIQUE KNO ===")
    print(f"Dépôt : {report['root']}")
    print(f"Modules : {report['module_count']}")
    print(
        "Erreurs syntaxiques : "
        f"{len(report['syntax_errors'])}"
    )
    print(
        "Arêtes internes : "
        f"{len(report['edges'])}"
    )
    print(
        "Imports internes non résolus : "
        f"{len(report['unresolved_internal_imports'])}"
    )
    print(
        "Modules isolés : "
        f"{len(report['isolated_modules'])}"
    )
    print(
        "Cycles : "
        f"{len(report['cycles'])}"
    )
    print(
        "Modules squelettes : "
        f"{len(report['skeleton_modules'])}"
    )

    print()
    print(f"JSON : {json_path}")
    print(f"Markdown : {markdown_path}")


# ============================================================
# INTERFACE CLI
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Analyseur statique AST du KERR-NEUTRON-OBSERVATORY"
        )
    )

    parser.add_argument(
        "path",
        nargs="?",
        help="Racine du dépôt à analyser",
    )

    parser.add_argument(
        "--root",
        dest="root_option",
        help="Racine du dépôt à analyser",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Répertoire de sortie des rapports",
    )

    parser.add_argument(
        "--out",
        default=None,
        help="Chemin explicite du rapport JSON",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )

    args = parser.parse_args()

    selected_root = (
        args.root_option
        or args.path
        or "."
    )

    root = Path(selected_root).expanduser().resolve()

    if not root.exists():
        parser.error(
            f"Le dépôt n'existe pas : {root}"
        )

    if not root.is_dir():
        parser.error(
            f"La racine n'est pas un dossier : {root}"
        )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root / "kno_analysis_reports"
    )

    try:

        report = build_report(root)

        json_path, markdown_path = write_reports(
            report,
            output_dir,
        )

        if args.out:

            custom_json = Path(args.out).expanduser().resolve()

            custom_json.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            custom_json.write_text(
                json.dumps(
                    report,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            json_path = custom_json

        print_summary(
            report,
            json_path,
            markdown_path,
        )

        return (
            1
            if report["syntax_errors"]
            else 0
        )

    except KeyboardInterrupt:

        print("\nAnalyse interrompue.")
        return 130

    except Exception as exc:

        print(
            f"\n[ERREUR ANALYSEUR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(main())
