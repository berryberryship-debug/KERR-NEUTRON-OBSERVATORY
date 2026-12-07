
    grouped: Dict[str, Dict[str, List[float]]] = {}

    for record in successful:
        key = (
            f"chi={record.spin_ratio:.8g}"
            f"|rmax={record.r_star_max:.8g}"
            f"|tail={record.tail_fraction:.8g}"
        )

        grouped[key] = {
            "slope": (
                [record.slope]
                if record.slope is not None
                else []
            ),
            "r2": (
                [record.r2]
                if record.r2 is not None
                else []
            ),
        }

    summary["successful_case_values"] = grouped

    return summary


# ============================================================================
# EMPREINTE DES SOURCES
# ============================================================================

def source_sha256(module: Any) -> Optional[str]:
    """
    Calcule l'empreinte SHA-256 du fichier source d'un module.

    Si le fichier n'est pas accessible, retourne None.
    Aucun chemin n'est inventé.
    """

    try:
        source_path = getattr(module, "__file__", None)

        if source_path is None:
            return None

        path = Path(source_path)

        if not path.is_file():
            return None

        digest = hashlib.sha256()

        with path.open("rb") as source_file:
            for chunk in iter(
                lambda: source_file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    except (OSError, TypeError, ValueError):
        return None


def collect_environment_metadata(
    config: ExperimentConfig,
) -> Dict[str, Any]:
    """
    Collecte les informations d'environnement disponibles.

    Les versions des dépendances ne sont pas devinées :
    elles sont recherchées dans les métadonnées réellement installées.
    """

    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = None

    try:
        import kerr_radial
        kerr_hash = source_sha256(kerr_radial)
    except Exception:
        kerr_hash = None

    try:
        import integrate_modes
        integrate_hash = source_sha256(integrate_modes)
    except Exception:
        integrate_hash = None

    return {
        "experiment_version": SCRIPT_VERSION,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "source_sha256": {
            "kerr_radial": kerr_hash,
            "integrate_modes": integrate_hash,
        },
        "configuration": json_safe(asdict(config)),
        "conventions": {
            "spin_parameter": "chi = a/M",
            "dimensional_kerr_parameter": "a = chi * M",
            "r_star_grid_orientation": "strictly increasing",
            "tail_fraction": (
                "fraction passed unchanged to "
                "estimate_cauchy_divergence_slope"
            ),
        },
        "methodological_limits": [
            "A high R2 does not establish an asymptotic power law.",
            "This experiment is not a resolution convergence study.",
            "The physical validity of the radial equation is not "
            "established by this script.",
            "The Carter separation constant may use an approximation "
            "implemented in kerr_radial.py.",
            "The Wronskian drift is reported without imposing "
            "an arbitrary acceptance threshold.",
            "Non-finite profile values are counted and not silently "
            "replaced.",
        ],
    }


# ============================================================================
# CONTRÔLE DES COLLISIONS DE FICHIERS
# ============================================================================

def expected_output_paths(
    output_dir: Path,
) -> Tuple[Path, Path, Path]:
    return (
        output_dir / CSV_FILENAME,
        output_dir / JSON_FILENAME,
        output_dir / LOG_FILENAME,
    )


def check_output_policy(
    config: ExperimentConfig,
) -> None:
    """
    Vérifie la politique d'écrasement avant l'exécution.

    Si overwrite=False, aucun des fichiers attendus ne doit déjà exister.
    Le contrôle est effectué avant l'ouverture du journal.
    """

    output_dir = config.output_dir

    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(
            f"Le chemin de sortie n'est pas un répertoire : {output_dir}"
        )

    if config.overwrite:
        return

    collisions = [
        path
        for path in expected_output_paths(output_dir)
        if path.exists()
    ]

    if collisions:
        names = ", ".join(str(path) for path in collisions)

        raise FileExistsError(
            "Écrasement interdit : les fichiers suivants existent déjà : "
            + names
        )


# ============================================================================
# EXPORT ATOMIQUE
# ============================================================================

def atomic_write_text(
    destination: Path,
    content: str,
    overwrite: bool,
) -> None:
    """
    Écrit un fichier texte par remplacement atomique.

    Le fichier temporaire est créé dans le même répertoire afin que
    os.replace() opère sur le même système de fichiers.

    Si overwrite=False, un fichier apparu entre le contrôle préalable
    et l'export provoque un échec plutôt qu'un écrasement.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Le fichier existe déjà : {destination}"
        )

    temporary = destination.with_name(
        destination.name + f".tmp.{os.getpid()}"
    )

    try:

        with temporary.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Le fichier existe déjà : {destination}"
            )

        os.replace(
            temporary,
            destination,
        )

    finally:

        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def export_csv(
    records: Sequence[ExperimentRecord],
    destination: Path,
    overwrite: bool = True,
) -> None:
    """Exporte les enregistrements complets en CSV."""

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Le fichier CSV existe déjà : {destination}"
        )

    fieldnames = list(
        ExperimentRecord.__dataclass_fields__.keys()
    )

    from io import StringIO

    buffer = StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames,
        extrasaction="raise",
    )

    writer.writeheader()

    for record in records:
        row = asdict(record)

        writer.writerow({
            key: (
                json.dumps(
                    json_safe(value),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                if isinstance(value, (dict, list, tuple))
                else value
            )
            for key, value in row.items()
        })

    atomic_write_text(
        destination,
        buffer.getvalue(),
        overwrite=overwrite,
    )


def export_json(
    metadata: Dict[str, Any],
    destination: Path,
    overwrite: bool = True,
) -> None:
    """Exporte les métadonnées et les résultats en JSON."""

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Le fichier JSON existe déjà : {destination}"
        )

    content = json.dumps(
        json_safe(metadata),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )

    atomic_write_text(
        destination,
        content + "\n",
        overwrite=overwrite,
    )


# ============================================================================
# AFFICHAGE DES RÉSULTATS
# ============================================================================

def print_results_table(
    records: Sequence[ExperimentRecord],
) -> None:
    """Affiche une table synthétique sans masquer les échecs."""

    headers = (
        "chi",
        "a",
        "r*max",
        "tail",
        "slope",
        "R2",
        "n",
        "Wronsk.",
        "status",
    )

    rows = []

    for record in records:

        rows.append((
            f"{record.spin_ratio:.4f}",
            f"{record.a_kerr:.5g}",
            f"{record.r_star_max:.5g}",
            f"{record.tail_fraction:.3f}",
            (
                f"{record.slope:+.7g}"
                if record.slope is not None
                else "—"
            ),
            (
                f"{record.r2:.6f}"
                if record.r2 is not None
                else "—"
            ),
            (
                str(record.n_points)
                if record.n_points is not None
                else "—"
            ),
            (
                f"{record.wronskian_drift:.3e}"
                if record.wronskian_drift is not None
                else "—"
            ),
            record.status,
        ))

    widths = [
        max(
            len(headers[index]),
            *(
                len(row[index])
                for row in rows
            ),
        )
        for index in range(len(headers))
    ]

    def format_row(row: Sequence[str]) -> str:
        return " | ".join(
            value.ljust(widths[index])
            for index, value in enumerate(row)
        )

    print()
    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))

    for row in rows:
        print(format_row(row))

    print()


def print_summary(
    summary: Dict[str, Any],
) -> None:
    """Affiche les statistiques descriptives."""

    print("=" * 72)
    print("SYNTHÈSE DE L'EXPÉRIENCE")
    print("=" * 72)

    print(
        f"Cas exécutés       : {summary['total_cases']}"
    )
    print(
        f"Cas réussis        : {summary['successful_cases']}"
    )
    print(
        f"Cas échoués        : {summary['failed_cases']}"
    )

    success_rate = summary["success_rate"]

    if success_rate is not None:
        print(
            f"Taux de réussite   : {100.0 * success_rate:.2f} %"
        )

    for key, label in (
        ("slope_statistics", "Pentes"),
        ("r2_statistics", "R²"),
        (
            "wronskian_drift_statistics",
            "Dérive du Wronskien",
        ),
        (
            "execution_time_statistics_seconds",
            "Durée d'exécution (s)",
        ),
    ):

        stats = summary.get(key)

        if stats is None:
            print(f"{label:<24}: aucune donnée")
            continue

        print(
            f"{label:<24}: "
            f"n={stats['count']}, "
            f"min={stats['minimum']:.6g}, "
            f"max={stats['maximum']:.6g}, "
            f"moyenne={stats['mean']:.6g}, "
            f"médiane={stats['median']:.6g}"
        )

    print("\nRépartition des statuts :")

    for status, count in sorted(
        summary["status_counts"].items()
    ):
        print(f"  {status:<32} {count}")

    print("=" * 72)


# ============================================================================
# ARGUMENTS CLI
# ============================================================================

def parse_arguments(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Étude de sensibilité de l'exposant de divergence "
            "de Cauchy dans le modèle radial Kerr."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_cauchy_slope"),
        help="Répertoire de sortie.",
    )

    parser.add_argument(
        "--r-star-min",
        type=float,
        default=DEFAULT_R_STAR_MIN,
        help="Borne inférieure de la coordonnée r*.",
    )

    parser.add_argument(
        "--points-per-unit",
        type=float,
        default=DEFAULT_POINTS_PER_UNIT,
        help="Nombre de points demandé par unité de r*.",
    )

    parser.add_argument(
        "--mass",
        type=float,
        default=1.0,
        help="Masse Kerr M, strictement positive.",
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Arrêter l'expérience au premier cas échoué.",
    )

    parser.add_argument(
        "--no-tracebacks",
        action="store_true",
        help="Ne pas conserver les tracebacks dans les résultats.",
    )

    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Refuser d'écraser des fichiers de sortie existants.",
    )

    return parser.parse_args(argv)


def config_from_arguments(
    args: argparse.Namespace,
) -> ExperimentConfig:

    return ExperimentConfig(
        spin_cases=DEFAULT_SPIN_CASES,
        tail_fractions=DEFAULT_TAIL_FRACTIONS,
        r_star_min=args.r_star_min,
        points_per_unit=args.points_per_unit,
        mass=args.mass,
        output_dir=args.output_dir,
        overwrite=not args.no_overwrite,
        fail_fast=args.fail_fast,
        save_tracebacks=not args.no_tracebacks,
    )


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    """
    Codes de retour :

        0 : tous les cas ont réussi.
        1 : au moins un cas a échoué.
        2 : configuration ou arguments invalides.
        3 : erreur d'export ou erreur générale.
    """

    try:

        args = parse_arguments(argv)
        config = config_from_arguments(args)

        validate_config(config)

        # Politique vérifiée avant l'ouverture du journal.
        check_output_policy(config)

        config.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger = configure_logging(
            config.output_dir
        )

        logger.info(
            "Configuration validée."
        )

        records = run_experiment(
            config,
            logger,
        )

        summary = build_summary(records)

        metadata = collect_environment_metadata(
            config
        )

        metadata["summary"] = summary

        metadata["records"] = [
            asdict(record)
            for record in records
        ]

        csv_path = (
            config.output_dir / CSV_FILENAME
        )

        json_path = (
            config.output_dir / JSON_FILENAME
        )

        export_csv(
            records,
            csv_path,
            overwrite=config.overwrite,
        )

        export_json(
            metadata,
            json_path,
            overwrite=config.overwrite,
        )

        print_results_table(records)
        print_summary(summary)

        print(
            f"\nCSV      : {csv_path.resolve()}"
        )
        print(
            f"JSON     : {json_path.resolve()}"
        )
        print(
            f"Journal  : "
            f"{(config.output_dir / LOG_FILENAME).resolve()}"
        )

        if summary["failed_cases"] > 0:
            return 1

        return 0

    except (TypeError, ValueError, FileExistsError,
            NotADirectoryError) as exc:

        print(
            f"ERREUR DE CONFIGURATION : {exc}",
            file=sys.stderr,
        )

        return 2

    except Exception as exc:

        print(
            f"ERREUR GÉNÉRALE : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        traceback.print_exc()

        return 3


if __name__ == "__main__":
    raise SystemExit(main())
