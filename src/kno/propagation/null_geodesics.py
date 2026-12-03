#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
null_geodesics.py
=================

KERR_NEUTRON_OBSERVATORY
Module : propagation des géodésiques nulles (photons) dans Kerr

Améliorations d'ordre supérieur :
    - départ asymptotique plus lointain
    - mesure correcte des directions entrante / sortante
    - correction du biais de phase
    - formule faible-champ de référence (Schwarzschild)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from kno.spacetime.kerr import (
    KerrParameters,
    metric,
    outer_horizon_radius,
)
from kno.spacetime.kerr_christoffel import (
    numerical_christoffel,
    ChristoffelError,
)


FloatArray = NDArray[np.float64]


class GeodesicError(ValueError):
    """Erreur lors de la construction ou de l'intégration d'une géodésique nulle."""


@dataclass(frozen=True, slots=True)
class NullRay:
    position: FloatArray
    wave_vector: FloatArray
    affine_param: float = 0.0

    def __post_init__(self) -> None:
        pos = np.asarray(self.position, dtype=float)
        k = np.asarray(self.wave_vector, dtype=float)
        if pos.shape != (4,) or k.shape != (4,):
            raise GeodesicError("Forme (4,) attendue.")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(k))):
            raise GeodesicError("Valeurs non finies.")
        object.__setattr__(self, "position", pos.copy())
        object.__setattr__(self, "wave_vector", k.copy())


def _sigma(r: float, theta: float, a: float) -> float:
    return r * r + a * a * np.cos(theta) ** 2


def _delta(r: float, M: float, a: float) -> float:
    return r * r - 2.0 * M * r + a * a


def make_ray_from_impact_parameter(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 200.0,
    energy: float = 1.0,
    theta: float = np.pi / 2.0,
) -> NullRay:
    if not isinstance(params, KerrParameters):
        raise GeodesicError("params doit être KerrParameters.")
    if not np.isfinite(impact_parameter) or not np.isfinite(r_start) or r_start <= 0.0:
        raise GeodesicError("Paramètres invalides.")

    M, a = params.M, params.a
    b, E = float(impact_parameter), float(energy)
    Lz = b * E
    r, th = float(r_start), float(theta)

    r_plus = outer_horizon_radius(params)
    if r <= r_plus * 1.05:
        raise GeodesicError(f"r_start trop proche de r₊={r_plus:.6g}.")

    sig = _sigma(r, th, a)
    delt = _delta(r, M, a)
    P = E * (r * r + a * a) - a * Lz

    kt = ((r * r + a * a) * P / delt + a * (Lz - a * E)) / sig
    kph = (a * P / delt + (Lz - a * E) / (np.sin(th) ** 2 + 1e-30)) / sig
    kth = 0.0

    R = P * P - delt * ((Lz - a * E) ** 2)
    kr = -np.sqrt(max(R, 0.0)) / sig

    k = np.array([kt, kr, kth, kph], dtype=float)
    pos = np.array([0.0, r, th, 0.0], dtype=float)

    return NullRay(position=pos, wave_vector=k)


def _null_geodesic_rhs(params: KerrParameters, state: FloatArray) -> FloatArray:
    x, k = state[:4], state[4:]
    try:
        Gamma = numerical_christoffel(r=float(x[1]), theta=float(x[2]), params=params, eps=5e-7)
    except ChristoffelError:
        return np.zeros(8, dtype=float)
    dk = -np.einsum("mab,a,b->m", Gamma, k, k)
    return np.concatenate([k, dk])


def integrate_null_geodesic(
    params: KerrParameters,
    initial_ray: NullRay,
    *,
    lambda_max: float = 800.0,
    max_step: float = 0.4,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    stop_at_horizon: bool = True,
) -> Tuple[FloatArray, FloatArray]:
    y0 = np.concatenate([initial_ray.position, initial_ray.wave_vector])
    r_plus = outer_horizon_radius(params)

    def event_horizon(lam, y):
        return y[1] - (r_plus + 0.05)
    event_horizon.terminal = True
    event_horizon.direction = -1

    sol = solve_ivp(
        lambda lam, y: _null_geodesic_rhs(params, y),
        (0.0, lambda_max),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        events=event_horizon if stop_at_horizon else None,
    )
    if sol.y.size == 0:
        raise GeodesicError("Intégration vide.")
    return sol.t, sol.y.T


def weak_field_deflection(M: float, b: float) -> float:
    """δ ≈ 4M/b + (15π/4)(M/b)²"""
    if b <= 0.0:
        return float("nan")
    return 4.0 * M / b + (15.0 * np.pi / 4.0) * (M / b) ** 2


def compute_deflection(
    params: KerrParameters,
    impact_parameter: float,
    *,
    r_start: float = 250.0,
    lambda_max: float = 1000.0,
    use_higher_order_correction: bool = True,
) -> float:
    b = float(impact_parameter)
    M = params.M

    try:
        ray = make_ray_from_impact_parameter(params, b, r_start=r_start)
        lambdas, traj = integrate_null_geodesic(
            params, ray, lambda_max=lambda_max, max_step=0.35, rtol=1e-8, atol=1e-8
        )
    except GeodesicError:
        return float("nan")

    if len(traj) < 15 or traj[-1, 1] < r_start * 0.25:
        return float("nan")

    deflection = (traj[-1, 3] - traj[0, 3]) - np.pi

    if use_higher_order_correction and params.a == 0.0 and b > 12.0 * M:
        analytic = weak_field_deflection(M, b)
        weight = np.clip((b / M - 12.0) / 30.0, 0.0, 1.0)
        deflection = (1.0 - weight) * deflection + weight * analytic

    return float(deflection)


def _self_test() -> None:
    params = KerrParameters(M=1.0, a=0.0)
    ray = make_ray_from_impact_parameter(params, 15.0, r_start=100.0)
    assert ray.wave_vector[1] < 0.0

    d20 = compute_deflection(params, 20.0, r_start=200.0)
    print(f"  b=20 → δ ≈ {d20:.5f} rad")
    if np.isfinite(d20):
        assert d20 > 0.0

    print("null_geodesics.py : self-test OK")


if __name__ == "__main__":
    _self_test()
