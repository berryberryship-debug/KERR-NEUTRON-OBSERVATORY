
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KNO-AUTOBUILDER
===============

Orchestrateur local de génération, d'analyse et de validation Python.

Architecture :
    1. Analyse statique du dépôt par kno_analyzer.py.
    2. Lecture et normalisation du rapport JSON.
    3. Construction du contexte technique.
    4. Génération de code via Ollama.
    5. Extraction et validation syntaxique.
    6. Sauvegarde contrôlée dans workspace/proposals.
    7. Exécution facultative des tests.
    8. Journalisation JSONL.

Sécurité :
    - Aucun module du dépôt cible n'est importé pour l'analyse.
    - L'analyse AST ne lance pas le code analysé.
    - Les propositions sont sauvegardées dans workspace/proposals.
    - Aucun fichier existant n'est écrasé.
    - Les tests ne sont lancés que sur demande explicite.
    - Le code candidat est exécuté pendant les tests.
    - Cette exécution n'est PAS un bac à sable sécurisé.

Dépendances :
    - Python 3.10+
    - Ollama installé localement
    - Un modèle disponible dans Ollama
    - kno_analyzer.py à la racine du projet

Exemple :
    python kno_autobuilder.py --analyze-only

    python kno_autobuilder.py "Créer une fonction addition"

    python kno_autobuilder.py "Créer une fonction addition" --save

    python kno_autobuilder.py "Créer une fonction addition" --save --run-tests
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

VERSION = "1.0.0"

DEFAULT_MODEL = "qwen2.5-coder:7b"

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"

PROJECT_DIR = Path(__file__).resolve().parent

WORKSPACE_DIR = PROJECT_DIR / "workspace"

PROPOSALS_DIR = WORKSPACE_DIR / "proposals"

TESTS_DIR = WORKSPACE_DIR / "tests"

REPORTS_DIR = PROJECT_DIR / "kno_analysis_reports"

ANALYZER_FILE = PROJECT_DIR / "kno_analyzer.py"

JSON_REPORT = REPORTS_DIR / "kno_analysis.json"

LOG_FILE = WORKSPACE_DIR / "autobuilder_log.jsonl"

OLLAMA_TIMEOUT = 300

ANALYSIS_TIMEOUT = 120

TEST_TIMEOUT = 90

MAX_CONTEXT_CHARS = 25000

MAX_GENERATED_CHARS = 500000


# ============================================================
# EXCEPTIONS
# ============================================================

class AutobuilderError(Exception):
    """Erreur générale de l'AUTOBUILDER."""


class AnalyzerError(AutobuilderError):
    """Erreur pendant l'analyse du dépôt."""


class OllamaError(AutobuilderError):
    """Erreur de communication avec Ollama."""


class ValidationError(AutobuilderError):
    """Erreur de validation du code généré."""


class ProposalError(AutobuilderError):
    """Erreur de sauvegarde d'une proposition."""


class TestExecutionError(AutobuilderError):
    """Erreur pendant l'exécution des tests."""


# ============================================================
# OUTILS GÉNÉRAUX
# ============================================================

def utc_timestamp() -> str:
    """Retourne un horodatage UTC ISO 8601."""

    return datetime.now(timezone.utc).isoformat()


def ensure_directories() -> None:
    """Crée les répertoires de travail nécessaires."""

    for directory in (
        WORKSPACE_DIR,
        PROPOSALS_DIR,
        TESTS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def relative_path(path: Path) -> str:
    """Retourne un chemin relatif au projet lorsque possible."""

    try:
        return str(path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(path.resolve())


def log_event(event: dict[str, Any]) -> None:
    """Ajoute un événement au journal JSONL."""

    ensure_directories()

    record = {
        "timestamp": utc_timestamp(),
        "version": VERSION,
        **event,
    }

    try:
        with LOG_FILE.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )

    except OSError as error:
        print(
            f"[AVERTISSEMENT] Journalisation impossible : {error}",
            file=sys.stderr,
        )


def read_json(path: Path) -> dict[str, Any]:
    """Lit un document JSON."""

    try:
        with path.open("r", encoding="utf-8") as file:
            result = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        raise AutobuilderError(
            f"Lecture JSON impossible : {path} : {error}"
        ) from error

    if not isinstance(result, dict):
        raise AutobuilderError(
            f"Le document JSON doit contenir un objet : {path}"
        )

    return result


# ============================================================
# ANALYSE DU DÉPÔT
# ============================================================

def run_analyzer(
    root: Path,
    timeout: int = ANALYSIS_TIMEOUT,
) -> dict[str, Any]:
    """
    Exécute l'analyseur AST indépendant.

    L'analyseur inspecte les fichiers Python sans les importer
    ni les exécuter.
    """

    analyzer = root / "kno_analyzer.py"

    if not analyzer.is_file():
        raise AnalyzerError(
            f"Analyseur introuvable : {analyzer}"
        )

    output_dir = root / "kno_analysis_reports"

    command = [
        sys.executable,
        str(analyzer),
        "--root",
        str(root),
        "--output-dir",
        str(output_dir),
    ]

    try:
        result = subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            check=False,
        )

    except subprocess.TimeoutExpired as error:
        raise AnalyzerError(
            "Délai d'analyse dépassé."
        ) from error

    except OSError as error:
        raise AnalyzerError(
            f"Impossible de lancer l'analyseur : {error}"
        ) from error

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr, file=sys.stderr)

    report_path = output_dir / "kno_analysis.json"

    if not report_path.is_file():
        raise AnalyzerError(
            "Le rapport JSON n'a pas été produit."
        )

    report = read_json(report_path)

    if result.returncode != 0:
        raise AnalyzerError(
            f"L'analyseur a retourné le code {result.returncode}."
        )

    return report


# ============================================================
# NORMALISATION DES CONNAISSANCES DU DÉPÔT
# ============================================================

class RepositoryKnowledge:
    """
    Modèle normalisé des connaissances du dépôt.

    Compatible avec le véritable schéma produit par
    kno_analyzer.py.

    Ne dépend pas du schéma historique incompatible de
    repository_knowledge.py.
    """

    def __init__(self, report: dict[str, Any]) -> None:

        self.root = report.get("root", "")

        raw_modules = report.get("modules", {})

        self.modules = (
            raw_modules
            if isinstance(raw_modules, dict)
            else {}
        )

        self.edges = report.get("edges", [])

        self.syntax_errors = report.get(
            "syntax_errors",
            [],
        )

        self.unresolved_imports = report.get(
            "unresolved_internal_imports",
            [],
        )

        self.cycles = report.get("cycles", [])

        self.isolated_modules = report.get(
            "isolated_modules",
            [],
        )

        self.skeleton_modules = report.get(
            "skeleton_modules",
            [],
        )

        self.tests = report.get("tests", {})

        self.external_imports = report.get(
            "external_imports",
            {},
        )

    @property
    def module_count(self) -> int:
        return len(self.modules)

    def module_names(self) -> list[str]:
        return sorted(self.modules)

    def inventory(self) -> list[dict[str, Any]]:

        result = []

        for name, info in sorted(self.modules.items()):

            api = info.get("api", {})

            result.append({
                "name": name,
                "file": info.get("file", ""),
                "kind": info.get("kind", "unknown"),
                "package": info.get("is_package", False),
                "functions": [
                    function.get("name")
                    for function in api.get("functions", [])
                ],
                "classes": [
                    class_info.get("name")
                    for class_info in api.get("classes", [])
                ],
                "imports": [
                    item.get("module", "")
                    for item in info.get("imports", [])
                ],
            })

        return result

    def summary(self) -> dict[str, Any]:

        kinds = Counter(
            info.get("kind", "unknown")
            for info in self.modules.values()
        )

        return {
            "root": self.root,
            "module_count": self.module_count,
            "module_types": dict(kinds),
            "internal_dependencies": len(self.edges),
            "syntax_errors": len(self.syntax_errors),
            "unresolved_imports": len(self.unresolved_imports),
            "cycles": len(self.cycles),
            "isolated_modules": len(self.isolated_modules),
            "skeleton_modules": len(self.skeleton_modules),
            "test_files": len(
                self.tests.get("test_files", [])
            ),
        }

    def build_context(self) -> str:
        """Construit un contexte technique destiné au modèle."""

        context = {
            "project_root": self.root,
            "summary": self.summary(),
            "modules": self.inventory(),
            "dependencies": self.edges,
            "unresolved_imports": self.unresolved_imports,
            "cycles": self.cycles,
            "skeleton_modules": self.skeleton_modules,
            "tests": self.tests,
            "external_imports": self.external_imports,
        }

        serialized = json.dumps(
            context,
            ensure_ascii=False,
            indent=2,
        )

        if len(serialized) > MAX_CONTEXT_CHARS:
            serialized = (
                serialized[:MAX_CONTEXT_CHARS]
                + "\n[CONTEXTE TRONQUÉ]"
            )

        return serialized


# ============================================================
# CLIENT OLLAMA
# ============================================================

SYSTEM_PROMPT = """
Tu es le moteur de génération Python du projet KNO-AUTOBUILDER.

Règles :

1. Produire du Python réellement exploitable.
2. Respecter les modules, noms et conventions existants.
3. Ne pas inventer des fonctions déjà présentes.
4. Ne pas prétendre qu'un test a été exécuté.
5. Ne pas affirmer qu'une fonctionnalité existe si le contexte
   ne le démontre pas.
6. Préserver les interfaces publiques existantes.
7. Préférer une implémentation complète aux pseudocodes.
8. Ajouter des contrôles d'erreurs lorsque nécessaires.
9. Ne pas remplacer silencieusement des composants existants.
10. Signaler les hypothèses techniques importantes.

Le code demandé doit être fourni dans un bloc Python complet.

Ne pas inclure de texte avant ou après le bloc de code
lorsqu'un fichier Python est demandé.
""".strip()


def ask_ollama(
    prompt: str,
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_OLLAMA_URL,
    timeout: int = OLLAMA_TIMEOUT,
) -> str:
    """Envoie une requête au serveur Ollama local."""

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,
        },
    }

    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:

            raw = response.read().decode("utf-8")

    except urllib.error.HTTPError as error:

        detail = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise OllamaError(
            f"Erreur HTTP Ollama {error.code} : {detail}"
        ) from error

    except urllib.error.URLError as error:

        raise OllamaError(
            f"Ollama inaccessible : {error.reason}"
        ) from error

    except TimeoutError as error:

        raise OllamaError(
            "Délai de réponse Ollama dépassé."
        ) from error

    try:
        result = json.loads(raw)

    except json.JSONDecodeError as error:
        raise OllamaError(
            "Réponse JSON Ollama invalide."
        ) from error

    message = result.get("message", {})

    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        raise OllamaError(
            "Ollama n'a retourné aucun contenu exploitable."
        )

    if len(content) > MAX_GENERATED_CHARS:
        raise OllamaError(
            "Réponse générée trop volumineuse."
        )

    return content


# ============================================================
# EXTRACTION DU CODE PYTHON
# ============================================================

def extract_python_code(response: str) -> str:
    """
    Extrait le code Python d'une réponse du modèle.

    Accepte :
        ```python
        ...
        ```

    Si plusieurs blocs Python existent, les refuse afin
    d'éviter une fusion arbitraire de fichiers distincts.
    """

    pattern = re.compile(
        r"```(?:python|py)\s*\n(.*?)```",
        flags=re.IGNORECASE | re.DOTALL,
    )

    blocks = pattern.findall(response)

    if len(blocks) > 1:
        raise ValidationError(
            "Plusieurs blocs Python détectés. "
            "Une seule proposition par génération est acceptée."
        )

    if len(blocks) == 1:
        code = blocks[0].strip()

    else:
        code = response.strip()

        if code.startswith("```"):
            raise ValidationError(
                "Bloc de code clôturé mais langage non reconnu."
            )

    if not code:
        raise ValidationError(
            "Aucun code Python détecté."
        )

    return code + "\n"


# ============================================================
# VALIDATION DU CODE
# ============================================================

def validate_python(code: str) -> dict[str, Any]:
    """
    Vérifie la syntaxe et la compilabilité du code.

    Cette fonction ne l'exécute pas.
    """

    if not code.strip():
        raise ValidationError(
            "Le code est vide."
        )

    if len(code) > MAX_GENERATED_CHARS:
        raise ValidationError(
            "Le code dépasse la taille maximale autorisée."
        )

    try:
        tree = ast.parse(
            code,
            filename="<kno-proposal>",
        )

        compile(
            tree,
            "<kno-proposal>",
            "exec",
        )

    except SyntaxError as error:

        raise ValidationError(
            f"Erreur syntaxique ligne {error.lineno} : "
            f"{error.msg}"
        ) from error

    functions = [
        node.name
        for node in tree.body
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        )
    ]

    classes = [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]

    imports = []

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            imports.extend(
                alias.name
                for alias in node.names
            )

        elif isinstance(node, ast.ImportFrom):

            imports.append(node.module or "")

    return {
        "valid": True,
        "lines": len(code.splitlines()),
        "functions": functions,
        "classes": classes,
        "imports": sorted(set(imports)),
    }


# ============================================================
# SAUVEGARDE DES PROPOSITIONS
# ============================================================

def sanitize_filename(value: str) -> str:
    """Nettoie un nom de fichier."""

    value = Path(value).name

    value = re.sub(
        r"[^a-zA-Z0-9_.-]+",
        "_",
        value,
    )

    value = value.strip("._")

    if not value:
        raise ProposalError(
            "Nom de fichier invalide."
        )

    if not value.endswith(".py"):
        value += ".py"

    return value


def automatic_filename() -> str:
    """Produit un nom unique basé sur la date et l'heure UTC."""

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    return f"proposal_{stamp}.py"


def save_proposal(
    code: str,
    filename: str | None = None,
) -> Path:
    """
    Sauvegarde une proposition exclusivement dans proposals.

    L'ouverture en mode x interdit tout écrasement.
    """

    ensure_directories()

    selected_name = sanitize_filename(
        filename or automatic_filename()
    )

    destination = PROPOSALS_DIR / selected_name

    try:
        resolved_parent = destination.parent.resolve()
        resolved_root = PROPOSALS_DIR.resolve()

        if resolved_parent != resolved_root:
            raise ProposalError(
                "Destination extérieure au répertoire proposals."
            )

        with destination.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as file:

            file.write(code)

    except FileExistsError as error:

        raise ProposalError(
            f"La proposition existe déjà : {destination.name}"
        ) from error

    except OSError as error:

        raise ProposalError(
            f"Écriture impossible : {error}"
        ) from error

    return destination.resolve()


# ============================================================
# EXÉCUTION DES TESTS
# ============================================================

def run_tests(
    proposal_path: Path,
    timeout: int = TEST_TIMEOUT,
) -> dict[str, Any]:
    """
    Lance les tests du workspace en transmettant explicitement
    KNO_PROPOSAL_PATH au processus Python.

    ATTENTION :
    Les tests et le code candidat sont réellement exécutés.
    Cette procédure ne constitue pas un bac à sable.
    """

    proposal = proposal_path.resolve()
    proposals_root = PROPOSALS_DIR.resolve()

    try:
        proposal.relative_to(proposals_root)

    except ValueError as error:

        raise TestExecutionError(
            "La proposition doit se trouver dans workspace/proposals."
        ) from error

    if not proposal.is_file():
        raise TestExecutionError(
            "Le fichier candidat n'existe pas."
        )

    if not TESTS_DIR.is_dir():
        raise TestExecutionError(
            "Le répertoire workspace/tests est absent."
        )

    test_files = list(
        TESTS_DIR.glob("test_*.py")
    )

    if not test_files:
        raise TestExecutionError(
            "Aucun fichier test_*.py trouvé."
        )

    environment = os.environ.copy()

    environment["KNO_PROPOSAL_PATH"] = str(proposal)

    previous_pythonpath = environment.get(
        "PYTHONPATH",
        "",
    )

    paths = [
        str(PROJECT_DIR),
        previous_pythonpath,
    ]

    environment["PYTHONPATH"] = os.pathsep.join(
        item
        for item in paths
        if item
    )

    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(TESTS_DIR),
        "-p",
        "test_*.py",
        "-v",
    ]

    started = datetime.now(timezone.utc)

    try:
        result = subprocess.run(
            command,
            cwd=str(PROJECT_DIR),
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            check=False,
        )

    except subprocess.TimeoutExpired as error:

        raise TestExecutionError(
            f"Tests interrompus après {timeout} secondes."
        ) from error

    except OSError as error:

        raise TestExecutionError(
            f"Impossible de lancer les tests : {error}"
        ) from error

    duration = (
        datetime.now(timezone.utc) - started
    ).total_seconds()

    output = (
        (result.stdout or "")
        + "\n"
        + (result.stderr or "")
    )

    report = {
        "success": result.returncode == 0,
        "returncode": result.returncode,
        "duration_seconds": round(duration, 3),
        "proposal": str(proposal),
        "test_files": [
            path.name
            for path in test_files
        ],
        "stdout": result.stdout or "",
        "stderr": result.stderr or "",
        "output": output,
    }

    return report


# ============================================================
# CONSTRUCTION DU PROMPT
# ============================================================

def build_generation_prompt(
    request: str,
    knowledge: RepositoryKnowledge,
) -> str:
    """Construit le prompt avec le contexte réel du dépôt."""

    return f"""
DEMANDE DE DÉVELOPPEMENT
========================

{request}


CONTEXTE TECHNIQUE DU DÉPÔT
===========================

{knowledge.build_context()}


CONSIGNES DE DÉVELOPPEMENT
==========================

- Respecter l'architecture réellement recensée.
- Réutiliser les interfaces existantes lorsqu'elles conviennent.
- Ne pas inventer des modules ou fonctions déjà présents.
- Signaler les dépendances nouvelles.
- Ne pas remplacer une API existante sans nécessité.
- Fournir un fichier Python complet.
- Inclure les validations d'entrée nécessaires.
- Ajouter les docstrings utiles.
- Préserver les conventions du projet.
- Ne pas prétendre que le code a été testé.
""".strip()


# ============================================================
# PIPELINE CENTRAL
# ============================================================

def generate_proposal(
    request: str,
    knowledge: RepositoryKnowledge,
    model: str,
    endpoint: str,
) -> tuple[str, dict[str, Any]]:
    """Génère et valide une proposition Python."""

    prompt = build_generation_prompt(
        request,
        knowledge,
    )

    response = ask_ollama(
        prompt=prompt,
        model=model,
        endpoint=endpoint,
    )

    code = extract_python_code(response)

    validation = validate_python(code)

    return code, validation


# ============================================================
# AFFICHAGE
# ============================================================

def print_analysis_summary(
    knowledge: RepositoryKnowledge,
) -> None:

    summary = knowledge.summary()

    print("\n=== CONNAISSANCE DU DÉPÔT ===")

    for key, value in summary.items():
        print(f"{key} : {value}")

    print("\n=== MODULES RECENSÉS ===")

    for item in knowledge.inventory():

        print(
            f"- {item['name']} "
            f"[{item['kind']}] "
            f"({item['file']})"
        )


def print_validation(
    validation: dict[str, Any],
) -> None:

    print("\n=== VALIDATION STATIQUE ===")

    print(f"Syntaxe valide : {validation['valid']}")
    print(f"Lignes : {validation['lines']}")
    print(f"Fonctions : {validation['functions']}")
    print(f"Classes : {validation['classes']}")
    print(f"Imports : {validation['imports']}")


# ============================================================
# ARGUMENTS CLI
# ============================================================

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "KNO-AUTOBUILDER : génération et validation "
            "locale de code Python."
        )
    )

    parser.add_argument(
        "prompt",
        nargs="*",
        help="Demande de génération Python.",
    )

    parser.add_argument(
        "--root",
        default=str(PROJECT_DIR),
        help="Racine du dépôt à analyser.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Modèle Ollama.",
    )

    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help="URL du serveur Ollama.",
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="Sauvegarder la proposition.",
    )

    parser.add_argument(
        "--save-as",
        default=None,
        help="Nom du fichier de proposition.",
    )

    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Exécuter les tests sur la proposition sauvegardée.",
    )

    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Analyser le dépôt sans générer de code.",
    )

    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Utiliser le rapport JSON existant.",
    )

    parser.add_argument(
        "--analysis-timeout",
        type=int,
        default=ANALYSIS_TIMEOUT,
    )

    parser.add_argument(
        "--test-timeout",
        type=int,
        default=TEST_TIMEOUT,
    )

    parser.add_argument(
        "--ollama-timeout",
        type=int,
        default=OLLAMA_TIMEOUT,
    )

    return parser.parse_args()


# ============================================================
# POINT D'ENTRÉE
# ============================================================

def main() -> int:

    args = parse_arguments()

    root = Path(args.root).expanduser().resolve()

    if not root.is_dir():
        print(
            f"[ERREUR] Dépôt inexistant : {root}",
            file=sys.stderr,
        )
        return 2

    if args.run_tests and not (
        args.save or args.save_as
    ):
        print(
            "[ERREUR] --run-tests exige --save ou --save-as.",
            file=sys.stderr,
        )
        return 2

    if args.save_as and not args.save:
        args.save = True

    try:

        ensure_directories()

        print("\nKNO-AUTOBUILDER")
        print(f"Version : {VERSION}")
        print(f"Dépôt : {root}")

        # ----------------------------------------------------
        # 1. ANALYSE DU DÉPÔT
        # ----------------------------------------------------

        if args.no_analysis:

            report_path = (
                root
                / "kno_analysis_reports"
                / "kno_analysis.json"
            )

            if not report_path.is_file():
                raise AnalyzerError(
                    "Aucun rapport existant. "
                    "Relancer sans --no-analysis."
                )

            report = read_json(report_path)

        else:

            report = run_analyzer(
                root,
                timeout=args.analysis_timeout,
            )

        knowledge = RepositoryKnowledge(report)

        print_analysis_summary(knowledge)

        log_event({
            "event": "repository_analysis",
            "root": str(root),
            "module_count": knowledge.module_count,
            "syntax_errors": len(knowledge.syntax_errors),
        })

        if args.analyze_only:
            print("\n[OK] Analyse terminée.")
            return 0

        # ----------------------------------------------------
        # 2. DEMANDE UTILISATEUR
        # ----------------------------------------------------

        request_text = " ".join(
            args.prompt
        ).strip()

        if not request_text:

            print(
                "\nDécris le composant Python à produire :"
            )

            request_text = input("> ").strip()

        if not request_text:
            raise AutobuilderError(
                "Aucune demande de génération fournie."
            )

        # ----------------------------------------------------
        # 3. GÉNÉRATION
        # ----------------------------------------------------

        print("\n=== GÉNÉRATION OLLAMA ===")
        print(f"Modèle : {args.model}")

        code, validation = generate_proposal(
            request=request_text,
            knowledge=knowledge,
            model=args.model,
            endpoint=args.ollama_url,
        )

        print_validation(validation)

        log_event({
            "event": "generation",
            "model": args.model,
            "request": request_text,
            "validation": validation,
        })

        # ----------------------------------------------------
        # 4. SAUVEGARDE
        # ----------------------------------------------------

        proposal_path = None

        if args.save:

            proposal_path = save_proposal(
                code,
                filename=args.save_as,
            )

            print("\n=== PROPOSITION SAUVEGARDÉE ===")
            print(proposal_path)

            log_event({
                "event": "proposal_saved",
                "proposal": str(proposal_path),
                "lines": validation["lines"],
            })

        else:

            print("\n=== CODE GÉNÉRÉ ===")
            print(code)

            print(
                "\n[INFO] Proposition non sauvegardée. "
                "Utiliser --save pour la conserver."
            )

        # ----------------------------------------------------
        # 5. TESTS FACULTATIFS
        # ----------------------------------------------------

        if args.run_tests:

            if proposal_path is None:
                raise TestExecutionError(
                    "Aucune proposition sauvegardée."
                )

            print("\n=== EXÉCUTION DES TESTS ===")

            test_report = run_tests(
                proposal_path,
                timeout=args.test_timeout,
            )

            print(test_report["output"])

            print(
                "\nDurée : "
                f"{test_report['duration_seconds']} s"
            )

            print(
                "Résultat : "
                + (
                    "SUCCÈS"
                    if test_report["success"]
                    else "ÉCHEC"
                )
            )

            log_event({
                "event": "tests_executed",
                "proposal": str(proposal_path),
                "success": test_report["success"],
                "returncode": test_report["returncode"],
                "duration_seconds": (
                    test_report["duration_seconds"]
                ),
                "test_files": test_report["test_files"],
            })

            if not test_report["success"]:
                return 1

        print("\n[AUTOBUILDER] Opération terminée.")

        return 0

    except KeyboardInterrupt:

        print(
            "\n[INTERRUPTION] Opération interrompue.",
            file=sys.stderr,
        )

        log_event({
            "event": "interrupted",
        })

        return 130

    except AutobuilderError as error:

        print(
            f"\n[ERREUR] {error}",
            file=sys.stderr,
        )

        log_event({
            "event": "error",
            "error_type": type(error).__name__,
            "message": str(error),
        })

        return 1

    except Exception as error:

        print(
            f"\n[ERREUR INATTENDUE] {type(error).__name__}: {error}",
            file=sys.stderr,
        )

        log_event({
            "event": "unexpected_error",
            "error_type": type(error).__name__,
            "message": str(error),
        })

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
