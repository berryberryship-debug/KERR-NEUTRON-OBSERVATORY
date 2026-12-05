
"""
reflected_signal_measurement.py

Integration d'un signal lumineux réfléchi dans la géométrie de Kerr.

Étapes :
1. Construction d'un rayon nul équatorial.
2. Propagation entrante jusqu'au rayon du miroir.
3. Interpolation de l'événement de réflexion.
4. Construction du référentiel ZAMO local.
5. Réflexion spéculaire locale.
6. Propagation sortante.
7. Mesure des fréquences à l'émission et à la réception.

Convention :
- Signature métrique (-,+,+,+).
- Coordonnées de Boyer-Lindquist (t,r,theta,phi).
- Quadrivecteurs contravariants.
- Le miroir est supposé comobile avec le ZAMO par défaut.

L'interpolation entre deux états de la trajectoire est linéaire.
La précision dépend donc notamment de max_step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kno.spacetime.kerr_metric import (
    KerrMetric,
    KerrParameters,
    outer_horizon_radius,
)

from kno.propagation.null_geodesics import (
    NullRay,
    make_ray_from_impact_parameter,
    integrate_null_geodesic,
)

from kno.experiments.reflected_signal import (
    ReflectionResult,
    kerr_radial_outward_unit_normal,
    specular_reflection,
)

from kno.experiments.redshift_measurement import (
    FrequencyMeasurement,
    RedshiftMeasurement,
    measure_frequency,
    measure_redshift,
)


class ReflectedSignalMeasurementError(RuntimeError):
    """Erreur de construction ou de mesure du signal réfléchi."""


@dataclass(frozen=True)
class ReflectedSignalResult:
    """Résultat complet d'une expérience de réflexion."""

    emission_state: np.ndarray
    reflection_state: np.ndarray
    reception_state: np.ndarray

    reflection: ReflectionResult

    emission_measurement: FrequencyMeasurement
    mirror_measurement: FrequencyMeasurement
    reception_measurement: FrequencyMeasurement

    redshift: RedshiftMeasurement

    incoming_affine_parameter: float
    outgoing_affine_parameter: float

    mirror_radius: float
    receiver_radius: float


def zamo_four_velocity(
    metric_covariant: np.ndarray,
) -> np.ndarray:
    """
    Construit la quadrivitesse du ZAMO.

    Omega_ZAMO = -g_tphi / g_phiphi

    u^mu = u^t (1, 0, 0, Omega_ZAMO)

    La normalisation impose g(u,u) = -1.
    """

    g = np.asarray(metric_covariant, dtype=float)

    if g.shape != (4, 4):
        raise ReflectedSignalMeasurementError(
            "La métrique doit avoir la forme (4,4)."
        )

    if not np.all(np.isfinite(g)):
        raise ReflectedSignalMeasurementError(
            "La métrique contient des valeurs non finies."
        )

    if not np.allclose(g, g.T, atol=1e-12, rtol=0.0):
        raise ReflectedSignalMeasurementError(
            "La métrique doit être symétrique."
        )

    g_phiphi = float(g[3, 3])

    if abs(g_phiphi) < 1e-14:
        raise ReflectedSignalMeasurementError(
            "g_phiphi est trop proche de zéro pour construire le ZAMO."
        )

    omega = -float(g[0, 3]) / g_phiphi

    norm_without_ut = (
        float(g[0, 0])
        + 2.0 * omega * float(g[0, 3])
        + omega**2 * g_phiphi
    )

    if not np.isfinite(norm_without_ut) or norm_without_ut >= 0.0:
        raise ReflectedSignalMeasurementError(
            "La ligne d'univers ZAMO n'est pas temporelle."
        )

    ut = 1.0 / np.sqrt(-norm_without_ut)

    velocity = np.array(
        [ut, 0.0, 0.0, ut * omega],
        dtype=float,
    )

    norm = float(velocity @ g @ velocity)

    if not np.isclose(norm, -1.0, atol=1e-10, rtol=1e-10):
        raise ReflectedSignalMeasurementError(
            f"Normalisation ZAMO incorrecte : {norm}."
        )

    return velocity


def _interpolate_radial_crossing(
    lambdas: np.ndarray,
    trajectory: np.ndarray,
    target_radius: float,
    *,
    direction: str,
) -> tuple[float, np.ndarray]:
    """
    Interpole le premier franchissement d'un rayon cible.

    direction :
        "inward"  : r décroissant.
        "outward" : r croissant.

    L'interpolation est linéaire entre deux états consécutifs.
    """

    if trajectory.ndim != 2 or trajectory.shape[1] != 8:
        raise ReflectedSignalMeasurementError(
            "La trajectoire doit avoir la forme (n,8)."
        )

    if lambdas.ndim != 1 or lambdas.size != trajectory.shape[0]:
        raise ReflectedSignalMeasurementError(
            "Dimensions incompatibles entre lambdas et trajectoire."
        )

    if trajectory.shape[0] < 2:
        raise ReflectedSignalMeasurementError(
            "La trajectoire ne contient pas assez d'états."
        )

    if direction not in ("inward", "outward"):
        raise ReflectedSignalMeasurementError(
            "direction doit être 'inward' ou 'outward'."
        )

    radii = trajectory[:, 1]

    for index in range(len(radii) - 1):
        r0 = float(radii[index])
        r1 = float(radii[index + 1])

        if direction == "inward":
            crossed = r0 >= target_radius and r1 <= target_radius
        else:
            crossed = r0 <= target_radius and r1 >= target_radius

        if not crossed:
            continue

        denominator = r1 - r0

        if abs(denominator) < 1e-15:
            continue

        fraction = (target_radius - r0) / denominator

        if not 0.0 <= fraction <= 1.0:
            continue

        state = (
            trajectory[index]
            + fraction * (
                trajectory[index + 1] - trajectory[index]
            )
        )

        affine = (
            lambdas[index]
            + fraction * (
                lambdas[index + 1] - lambdas[index]
            )
        )

        return float(affine), np.asarray(state, dtype=float)

    raise ReflectedSignalMeasurementError(
        f"Le rayon cible r={target_radius} n'a pas été franchi "
        f"dans la direction {direction}."
    )


def _metric_at(
    kerr_metric: KerrMetric,
    state: np.ndarray,
) -> np.ndarray:
    """Évalue la métrique de Kerr à partir d'un état."""

    r = float(state[1])
    theta = float(state[2])

    metric = np.asarray(
        kerr_metric.covariant(r, theta),
        dtype=float,
    )

    if metric.shape != (4, 4):
        raise ReflectedSignalMeasurementError(
            "KerrMetric.covariant() doit retourner une matrice 4x4."
        )

    return metric


def run_reflected_signal_measurement(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 200.0,
    r_mirror: float,
    r_receiver: float,
    energy: float = 1.0,
    theta: float = np.pi / 2.0,
    lambda_max: float = 800.0,
    max_step: float = 0.05,
    rtol: float = 1e-9,
    atol: float = 1e-10,
    reflection_tolerance: float = 1e-7,
    measurement_tolerance: float = 1e-6,
) -> ReflectedSignalResult:
    """
    Exécute une expérience complète émission-réflexion-réception.

    Le photon incident est construit par
    make_ray_from_impact_parameter().

    Le miroir est supposé comobile avec le ZAMO au point
    de réflexion.

    Le récepteur est également un ZAMO au point de réception.

    La trajectoire entrante doit franchir r_mirror.
    La trajectoire sortante doit franchir r_receiver.

    Paramètres
    ----------
    params:
        Paramètres de Kerr.

    impact_parameter:
        Paramètre d'impact b = Lz/E.

    r_start:
        Rayon initial du photon incident.

    r_mirror:
        Rayon de la surface réfléchissante.

    r_receiver:
        Rayon du récepteur extérieur.

    energy:
        Énergie initiale du photon utilisée pour construire le rayon.

    theta:
        Angle polaire. Le propagateur utilisé ici est équatorial.

    max_step:
        Pas maximal du paramètre affine.

    Retour
    ------
    ReflectedSignalResult
    """

    if not isinstance(params, KerrParameters):
        raise ReflectedSignalMeasurementError(
            "params doit être une instance de KerrParameters."
        )

    scalar_parameters = {
        "r_start": r_start,
        "r_mirror": r_mirror,
        "r_receiver": r_receiver,
        "energy": energy,
        "theta": theta,
        "lambda_max": lambda_max,
        "max_step": max_step,
        "rtol": rtol,
        "atol": atol,
        "reflection_tolerance": reflection_tolerance,
        "measurement_tolerance": measurement_tolerance,
    }

    for name, value in scalar_parameters.items():
        if not np.isfinite(value):
            raise ReflectedSignalMeasurementError(
                f"{name} doit être fini."
            )

    if r_start <= r_mirror:
        raise ReflectedSignalMeasurementError(
            "r_start doit être supérieur à r_mirror."
        )

    if r_receiver <= r_mirror:
        raise ReflectedSignalMeasurementError(
            "r_receiver doit être supérieur à r_mirror."
        )

    if energy <= 0.0 or lambda_max <= 0.0 or max_step <= 0.0:
        raise ReflectedSignalMeasurementError(
            "energy, lambda_max et max_step doivent être positifs."
        )

    if rtol <= 0.0 or atol <= 0.0:
        raise ReflectedSignalMeasurementError(
            "rtol et atol doivent être positifs."
        )

    if reflection_tolerance <= 0.0 or measurement_tolerance <= 0.0:
        raise ReflectedSignalMeasurementError(
            "Les tolérances doivent être positives."
        )

    if not np.isclose(theta, np.pi / 2.0, atol=1e-10):
        raise ReflectedSignalMeasurementError(
            "Le propagateur utilisé ici est spécialisé "
            "dans les rayons équatoriaux : theta doit être pi/2."
        )

    r_plus = float(outer_horizon_radius(params))

    if r_mirror <= r_plus:
        raise ReflectedSignalMeasurementError(
            "Le miroir doit être situé à l'extérieur de l'horizon."
        )

    if r_start <= r_plus or r_receiver <= r_plus:
        raise ReflectedSignalMeasurementError(
            "L'émission et la réception doivent être extérieures "
            "à l'horizon."
        )

    kerr_metric = KerrMetric(params)

    # ---------------------------------------------------------
    # 1. Construction du photon incident.
    # ---------------------------------------------------------

    initial_ray = make_ray_from_impact_parameter(
        params,
        impact_parameter,
        r_start=r_start,
        energy=energy,
        theta=theta,
    )

    initial_metric = _metric_at(
        kerr_metric,
        np.concatenate((
            initial_ray.position,
            initial_ray.wave_vector,
        )),
    )

    initial_zamo = zamo_four_velocity(initial_metric)

    emission_measurement = measure_frequency(
        initial_metric,
        initial_zamo,
        initial_ray.wave_vector,
        null_tolerance=measurement_tolerance,
    )

    # ---------------------------------------------------------
    # 2. Propagation entrante.
    # ---------------------------------------------------------

    incoming_lambdas, incoming_trajectory = integrate_null_geodesic(
        params,
        initial_ray,
        lambda_max=lambda_max,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        stop_at_horizon=True,
    )

    incoming_affine, reflection_state = _interpolate_radial_crossing(
        incoming_lambdas,
        incoming_trajectory,
        r_mirror,
        direction="inward",
    )

    reflection_metric = _metric_at(
        kerr_metric,
        reflection_state,
    )

    # ---------------------------------------------------------
    # 3. Construction du référentiel ZAMO au miroir.
    # ---------------------------------------------------------

    mirror_velocity = zamo_four_velocity(reflection_metric)

    mirror_normal = kerr_radial_outward_unit_normal(
        r_mirror,
        theta,
        params,
    )

    # ---------------------------------------------------------
    # 4. Mesure du photon incident au miroir.
    # ---------------------------------------------------------

    photon_in = reflection_state[4:8].copy()

    mirror_measurement = measure_frequency(
        reflection_metric,
        mirror_velocity,
        photon_in,
        null_tolerance=measurement_tolerance,
    )

    # ---------------------------------------------------------
    # 5. Réflexion spéculaire locale.
    # ---------------------------------------------------------

    reflection = specular_reflection(
        reflection_metric,
        photon_in,
        mirror_velocity,
        mirror_normal,
        tolerance=reflection_tolerance,
    )

    photon_out = reflection.photon_out.copy()

    if photon_out[1] <= 0.0:
        raise ReflectedSignalMeasurementError(
            "Après réflexion, le photon ne possède pas "
            "de composante radiale sortante."
        )

    # ---------------------------------------------------------
    # 6. Propagation sortante.
    # ---------------------------------------------------------

    reflected_ray = NullRay(
        position=reflection_state[:4].copy(),
        wave_vector=photon_out,
        affine_param=incoming_affine,
    )

    outgoing_lambdas, outgoing_trajectory = integrate_null_geodesic(
        params,
        reflected_ray,
        lambda_max=lambda_max,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        stop_at_horizon=True,
    )

    outgoing_affine, reception_state = _interpolate_radial_crossing(
        outgoing_lambdas,
        outgoing_trajectory,
        r_receiver,
        direction="outward",
    )

    reception_metric = _metric_at(
        kerr_metric,
        reception_state,
    )

    reception_zamo = zamo_four_velocity(reception_metric)

    # ---------------------------------------------------------
    # 7. Mesure de la fréquence reçue et redshift.
    # ---------------------------------------------------------

    reception_measurement = measure_frequency(
        reception_metric,
        reception_zamo,
        reception_state[4:8],
        null_tolerance=measurement_tolerance,
    )

    redshift = measure_redshift(
        initial_metric,
        initial_zamo,
        initial_ray.wave_vector,
        reception_metric,
        reception_zamo,
        reception_state[4:8],
        null_tolerance=measurement_tolerance,
    )

    return ReflectedSignalResult(
        emission_state=np.concatenate((
            initial_ray.position,
            initial_ray.wave_vector,
        )),
        reflection_state=reflection_state.copy(),
        reception_state=reception_state.copy(),
        reflection=reflection,
        emission_measurement=emission_measurement,
        mirror_measurement=mirror_measurement,
        reception_measurement=reception_measurement,
        redshift=redshift,
        incoming_affine_parameter=incoming_affine,
        outgoing_affine_parameter=outgoing_affine,
        mirror_radius=float(r_mirror),
        receiver_radius=float(r_receiver),
    )


def _self_test() -> None:
    """Vérification algébrique du référentiel ZAMO en Minkowski."""

    minkowski = np.diag([
        -1.0,
        1.0,
        1.0,
        1.0,
    ])

    velocity = zamo_four_velocity(minkowski)

    assert np.allclose(
        velocity,
        np.array([1.0, 0.0, 0.0, 0.0]),
        atol=1e-12,
    )

    assert np.isclose(
        velocity @ minkowski @ velocity,
        -1.0,
        atol=1e-12,
    )

    # Vérification d'un métrique stationnaire avec terme g_tphi.
    metric = np.array([
        [-0.8, 0.0, 0.0, -0.2],
        [0.0, 1.2, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [-0.2, 0.0, 0.0, 3.0],
    ])

    velocity = zamo_four_velocity(metric)

    assert np.isclose(
        velocity @ metric @ velocity,
        -1.0,
        atol=1e-12,
    )

    omega = -metric[0, 3] / metric[3, 3]

    assert np.isclose(
        velocity[3] / velocity[0],
        omega,
        atol=1e-12,
    )

    print("reflected_signal_measurement.py : self-test OK")


if __name__ == "__main__":
    _self_test()
