import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from kerr_radial import KerrParameters
from integrate_modes import (
    MODULE_VERSION,
    integrate_carter_radial,
    compute_conformal_factor_profile,
    scattering_quality_report,
)


RESOLUTIONS = (7200, 14400, 28800)


def locate_transitions(result, q):
    q = np.asarray(q, dtype=float)
    eps = np.asarray(result.eps_minus_grid, dtype=float)
    rs = np.asarray(result.r_star_grid, dtype=float)
    z = np.asarray(result.z_grid, dtype=float)

    roots = []

    for i in range(len(q) - 1):
        q0 = q[i]
        q1 = q[i + 1]

        if not (np.isfinite(q0) and np.isfinite(q1)):
            continue

        if np.signbit(q0) == np.signbit(q1):
            continue

        denominator = q1 - q0

        if denominator == 0.0:
            continue

        fraction = -q0 / denominator

        log_eps0 = np.log10(eps[i])
        log_eps1 = np.log10(eps[i + 1])

        roots.append({
            "sign_before": "+" if q0 > 0 else "-",
            "sign_after": "+" if q1 > 0 else "-",
            "log10_eps": float(
                log_eps0 + fraction * (log_eps1 - log_eps0)
            ),
            "r_star": float(
                rs[i] + fraction * (rs[i + 1] - rs[i])
            ),
            "z": float(
                z[i] + fraction * (z[i + 1] - z[i])
            ),
        })

    return roots


def main():
    params = KerrParameters(M=1.0, a=0.5)

    common_grid = np.linspace(-35.0, 10.0, 7200)

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_dir = (
        Path("results_cauchy_grid_refinement") / stamp
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    runs = []
    csv_rows = []

    print("=== RAFFINEMENT DU MAILLAGE ===")
    print("M=1 | a=0.5 | chi=0.5")
    print("omega=0.8 | l=1 | m=1 | mu=0")
    print("r* : -35 à 10")
    print("rtol=1e-11 | atol=1e-13")

    reference_profile = None
    previous_roots = None

    for n in RESOLUTIONS:
        print(f"\n=== RESOLUTION : {n} ===")

        started = time.perf_counter()

        result = integrate_carter_radial(
            params=params,
            omega=0.8,
            l=1,
            m=1,
            mu=0.0,
            r_star_min=-35.0,
            r_star_max=10.0,
            num_points=n,
            rtol=1e-11,
            atol=1e-13,
        )

        q, omega_sq = compute_conformal_factor_profile(result)

        q = np.asarray(q, dtype=float)

        if not np.all(np.isfinite(q)):
            raise RuntimeError(
                f"Profil Q non fini à la résolution {n}."
            )

        scale = float(np.max(np.abs(q)))

        if not np.isfinite(scale) or scale <= 0.0:
            raise RuntimeError("Échelle de normalisation Q invalide.")

        q_normalized = q / scale

        current_profile = np.interp(
            common_grid,
            result.r_star_grid,
            q_normalized,
        )

        roots = locate_transitions(result, q)

        quality = scattering_quality_report(result)

        z_ok = bool(
            result.z_grid is not None
            and np.all(np.isfinite(result.z_grid))
            and np.all(np.diff(result.z_grid) < 0.0)
        )

        elapsed = time.perf_counter() - started

        if reference_profile is None:
            reference_profile = current_profile.copy()
            max_difference = 0.0
            rms_difference = 0.0
        else:
            differences = current_profile - reference_profile

            max_difference = float(
                np.max(np.abs(differences))
            )

            rms_difference = float(
                np.sqrt(np.mean(differences**2))
            )

        root_differences = []

        if previous_roots is not None:
            if len(roots) == len(previous_roots):
                for index, (root, previous) in enumerate(
                    zip(roots, previous_roots), start=1
                ):
                    same_signs = (
                        root["sign_before"] == previous["sign_before"]
                        and root["sign_after"] == previous["sign_after"]
                    )

                    delta = {
                        "transition": index,
                        "same_signs": same_signs,
                        "delta_log10_eps": (
                            root["log10_eps"] - previous["log10_eps"]
                        ),
                        "delta_r_star": (
                            root["r_star"] - previous["r_star"]
                        ),
                    }

                    root_differences.append(delta)

                    print(
                        f"Transition {index}: "
                        f"delta log10(eps)={delta['delta_log10_eps']:+.9e} | "
                        f"delta r*={delta['delta_r_star']:+.9e}"
                    )
            else:
                print(
                    "ATTENTION : nombre de transitions différent "
                    "de la résolution précédente."
                )

        entry = {
            "resolution": n,
            "elapsed_seconds": elapsed,
            "positive_q_points": int(np.count_nonzero(q > 0.0)),
            "negative_q_points": int(np.count_nonzero(q < 0.0)),
            "transition_count": len(roots),
            "transitions": roots,
            "normalized_profile_max_difference_from_7200": (
                max_difference
            ),
            "normalized_profile_rms_difference_from_7200": (
                rms_difference
            ),
            "wronskian_relative_drift": quality.get(
                "wronskian_drift_relative"
            ),
            "high_quality": quality.get("is_high_quality"),
            "z_strictly_decreasing": z_ok,
            "r_non_strict_steps": result.r_grid_non_strict_steps,
            "r_nonrepresentable_points": (
                result.r_grid_nonrepresentable_points
            ),
            "root_differences_from_previous": root_differences,
        }

        runs.append(entry)

        print("Temps :", elapsed, "s")
        print("Q positifs :", entry["positive_q_points"])
        print("Q négatifs :", entry["negative_q_points"])
        print("Transitions :", len(roots))
        print("Wronskien relatif :", entry["wronskian_relative_drift"])
        print("Profil normalisé, écart maximal :", max_difference)
        print("Profil normalisé, écart RMS :", rms_difference)
        print("Monotonie z :", z_ok)

        for index, root in enumerate(roots, start=1):
            print(
                f"  {index:02d} | "
                f"{root['sign_before']} -> {root['sign_after']} | "
                f"log10(eps-)={root['log10_eps']:+.9f} | "
                f"r*={root['r_star']:+.9f}"
            )

            csv_rows.append({
                "resolution": n,
                "transition": index,
                "sign_before": root["sign_before"],
                "sign_after": root["sign_after"],
                "log10_eps": root["log10_eps"],
                "r_star": root["r_star"],
                "z": root["z"],
            })

        previous_roots = roots

    report = {
        "audit": "grid_refinement_zero_convergence",
        "scientific_validation": False,
        "module_version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "M": 1.0,
            "a": 0.5,
            "chi": 0.5,
            "omega": 0.8,
            "l": 1,
            "m": 1,
            "mu": 0.0,
            "r_star_min": -35.0,
            "r_star_max": 10.0,
            "rtol": 1e-11,
            "atol": 1e-13,
        },
        "runs": runs,
    }

    json_path = output_dir / "grid_refinement_report.json"
    csv_path = output_dir / "grid_refinement_transitions.csv"

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    fields = [
        "resolution",
        "transition",
        "sign_before",
        "sign_after",
        "log10_eps",
        "r_star",
        "z",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    counts = [
        item["transition_count"]
        for item in runs
    ]

    print("\n=== BILAN FINAL ===")
    print("Transitions :", counts)
    print("Nombre stable :", len(set(counts)) == 1)
    print("JSON :", json_path.resolve())
    print("CSV :", csv_path.resolve())
    print("\nRAFFINEMENT TERMINE")
    print("Les transitions interpolées restent des estimations numériques.")


if __name__ == "__main__":
    main()
