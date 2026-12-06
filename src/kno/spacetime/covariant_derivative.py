

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
covariant_derivative.py
=======================

KERR_NEUTRON_OBSERVATORY

Calcul différentiel covariant pour une métrique covariante
g_mu_nu(x), en coordonnées x = (t, r, theta, phi).

Convention :
    Signature : (-, +, +, +)

    Gamma^rho_{mu nu} =
        1/2 g^{rho sigma} (
            partial_mu g_{sigma nu}
          + partial_nu g_{sigma mu}
          - partial_sigma g_{mu nu}
        )

    nabla_mu V^nu =
        partial_mu V^nu + Gamma^nu_{mu lambda} V^lambda

    nabla_mu W_nu =
        partial_mu W_nu - Gamma^lambda_{mu nu} W_lambda

Les dérivées de la métrique sont évaluées par différences
finies centrées. Les résultats dépendent donc du pas numérique.

La fonction métrique doit accepter un tableau de forme (4,)
et retourner une matrice covariante de forme (4, 4).
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np


METRIC_DIMENSION = 4
MetricFunction = Callable[[np.ndarray], np.ndarray]


# ============================================================
# VALIDATION
# ============================================================

def validate_point(point):
    try:
        x = np.asarray(point, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("Point de coordonnées invalide.") from exc

    if x.shape != (4,):
        raise ValueError("Le point doit avoir la forme (4,).")

    if not np.all(np.isfinite(x)):
        raise ValueError("Coordonnées non finies.")

    return np.array(x, dtype=float, copy=True)


def validate_metric_matrix(metric):
    try:
        g = np.asarray(metric, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("Métrique non numérique.") from exc

    if g.shape != (4, 4):
        raise ValueError("La métrique doit avoir la forme (4, 4).")

    if not np.all(np.isfinite(g)):
        raise ValueError("La métrique contient des valeurs non finies.")

    if not np.allclose(g, g.T, atol=1e-11, rtol=0.0):
        raise ValueError("La métrique doit être symétrique.")

    return np.array(g, dtype=float, copy=True)


def evaluate_metric(metric_function, point):
    if not callable(metric_function):
        raise TypeError("metric_function doit être appelable.")

    x = validate_point(point)

    return validate_metric_matrix(metric_function(x))


def default_step(point, relative_step=1e-5):
    x = validate_point(point)

    if not math.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("relative_step doit être positif et fini.")

    return relative_step * np.maximum(1.0, np.abs(x))


def validate_steps(point, steps=None, relative_step=1e-5):
    x = validate_point(point)

    if steps is None:
        result = default_step(x, relative_step)

    else:
        raw = np.asarray(steps, dtype=float)

        if raw.ndim == 0:
            result = np.full(4, float(raw))

        elif raw.shape == (4,):
            result = np.array(raw, dtype=float, copy=True)

        else:
            raise ValueError(
                "steps doit être un scalaire ou un vecteur (4,)."
            )

    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("Pas numériques invalides.")

    return result


# ============================================================
# DERIVEES DE LA METRIQUE
# ============================================================

def metric_derivatives(
    metric_function,
    point,
    *,
    steps=None,
    relative_step=1e-5,
):
    """
    Calcule :

        dg[mu, alpha, beta]
            = partial_mu g_alpha_beta
    """

    x = validate_point(point)

    h = validate_steps(
        x,
        steps,
        relative_step,
    )

    dg = np.empty((4, 4, 4), dtype=float)

    for mu in range(4):

        displacement = np.zeros(4)

        displacement[mu] = h[mu]

        g_plus = evaluate_metric(
            metric_function,
            x + displacement,
        )

        g_minus = evaluate_metric(
            metric_function,
            x - displacement,
        )

        dg[mu] = (
            g_plus - g_minus
        ) / (2.0 * h[mu])

    if not np.all(np.isfinite(dg)):
        raise FloatingPointError(
            "Dérivées métriques non finies."
        )

    return dg


# ============================================================
# CONNEXION DE LEVI-CIVITA
# ============================================================

def christoffel_symbols(
    metric_function,
    point,
    *,
    steps=None,
    relative_step=1e-5,
):
    """
    Retour :

        gamma[rho, mu, nu]
            = Gamma^rho_{mu nu}
    """

    x = validate_point(point)

    g = evaluate_metric(
        metric_function,
        x,
    )

    dg = metric_derivatives(
        metric_function,
        x,
        steps=steps,
        relative_step=relative_step,
    )

    singular_values = np.linalg.svd(
        g,
        compute_uv=False,
    )

    if (
        not np.all(np.isfinite(singular_values))
        or singular_values[-1]
        <= np.finfo(float).eps
        * singular_values[0]
        * 16.0
    ):
        raise np.linalg.LinAlgError(
            "Métrique numériquement singulière."
        )

    g_inv = np.linalg.inv(g)

    gamma = np.zeros((4, 4, 4))

    for rho in range(4):
        for mu in range(4):
            for nu in range(4):

                total = 0.0

                for sigma in range(4):

                    total += g_inv[rho, sigma] * (
                        dg[mu, sigma, nu]
                        + dg[nu, sigma, mu]
                        - dg[sigma, mu, nu]
                    )

                gamma[rho, mu, nu] = 0.5 * total

    if not np.all(np.isfinite(gamma)):
        raise FloatingPointError(
            "Symboles de Christoffel non finis."
        )

    return gamma


# ============================================================
# DERIVEE COVARIANTE D'UN VECTEUR CONTRAVARIANT
# ============================================================

def covariant_derivative_vector(
    metric_function,
    point,
    vector,
    *,
    vector_derivatives,
    steps=None,
    relative_step=1e-5,
):
    """
    Calcule :

        nabla_mu V^nu

    vector_derivatives[mu, nu]
        = partial_mu V^nu
    """

    x = validate_point(point)

    v = np.asarray(vector, dtype=float)

    partial_v = np.asarray(
        vector_derivatives,
        dtype=float,
    )

    if v.shape != (4,) or not np.all(np.isfinite(v)):
        raise ValueError("Vecteur invalide.")

    if (
        partial_v.shape != (4, 4)
        or not np.all(np.isfinite(partial_v))
    ):
        raise ValueError(
            "vector_derivatives doit avoir la forme (4, 4)."
        )

    h = validate_steps(
        x,
        steps,
        relative_step,
    )

    gamma = christoffel_symbols(
        metric_function,
        x,
        steps=h,
        relative_step=relative_step,
    )

    result = np.array(partial_v, copy=True)

    for mu in range(4):
        for nu in range(4):
            for lam in range(4):

                result[mu, nu] += (
                    gamma[nu, mu, lam] * v[lam]
                )

    return result


# ============================================================
# DERIVEE COVARIANTE D'UN COVECTEUR
# ============================================================

def covariant_derivative_covector(
    metric_function,
    point,
    covector,
    *,
    covector_derivatives,
    steps=None,
    relative_step=1e-5,
):
    """
    Calcule :

        nabla_mu W_nu

    covector_derivatives[mu, nu]
        = partial_mu W_nu
    """

    x = validate_point(point)

    w = np.asarray(covector, dtype=float)

    partial_w = np.asarray(
        covector_derivatives,
        dtype=float,
    )

    if w.shape != (4,) or not np.all(np.isfinite(w)):
        raise ValueError("Covecteur invalide.")

    if (
        partial_w.shape != (4, 4)
        or not np.all(np.isfinite(partial_w))
    ):
        raise ValueError(
            "covector_derivatives doit avoir la forme (4, 4)."
        )

    h = validate_steps(
        x,
        steps,
        relative_step,
    )

    gamma = christoffel_symbols(
        metric_function,
        x,
        steps=h,
        relative_step=relative_step,
    )

    result = np.array(partial_w, copy=True)

    for mu in range(4):
        for nu in range(4):
            for lam in range(4):

                result[mu, nu] -= (
                    gamma[lam, mu, nu] * w[lam]
                )

    return result


# ============================================================
# DERIVEE COVARIANTE D'UN TENSEUR (2,0)
# ============================================================

def covariant_derivative_tensor2(
    metric_function,
    point,
    tensor,
    *,
    tensor_derivatives,
    steps=None,
    relative_step=1e-5,
):
    """
    Calcule :

        nabla_lambda T^{mu nu}

    tensor_derivatives[lambda, mu, nu]
        = partial_lambda T^{mu nu}
    """

    x = validate_point(point)

    t = np.asarray(tensor, dtype=float)

    partial_t = np.asarray(
        tensor_derivatives,
        dtype=float,
    )

    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise ValueError("Tenseur invalide.")

    if (
        partial_t.shape != (4, 4, 4)
        or not np.all(np.isfinite(partial_t))
    ):
        raise ValueError(
            "tensor_derivatives doit avoir la forme (4, 4, 4)."
        )

    h = validate_steps(
        x,
        steps,
        relative_step,
    )

    gamma = christoffel_symbols(
        metric_function,
        x,
        steps=h,
        relative_step=relative_step,
    )

    result = np.array(partial_t, copy=True)

    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                for sigma in range(4):

                    result[lam, mu, nu] += (
                        gamma[mu, lam, sigma] * t[sigma, nu]
                        + gamma[nu, lam, sigma] * t[mu, sigma]
                    )

    return result


# ============================================================
# COMPATIBILITE METRIQUE
# ============================================================

def metric_compatibility_residual(
    metric_function,
    point,
    *,
    steps=None,
    relative_step=1e-5,
):
    """
    Calcule :

        nabla_lambda g_mu_nu

    La connexion de Levi-Civita doit satisfaire :

        nabla_lambda g_mu_nu = 0
    """

    x = validate_point(point)

    g = evaluate_metric(
        metric_function,
        x,
    )

    h = validate_steps(
        x,
        steps,
        relative_step,
    )

    dg = metric_derivatives(
        metric_function,
        x,
        steps=h,
        relative_step=relative_step,
    )

    gamma = christoffel_symbols(
        metric_function,
        x,
        steps=h,
        relative_step=relative_step,
    )

    residual = np.array(dg, copy=True)

    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                for sigma in range(4):

                    residual[lam, mu, nu] -= (
                        gamma[sigma, lam, mu] * g[sigma, nu]
                        + gamma[sigma, lam, nu] * g[mu, sigma]
                    )

    return residual


def verify_metric_compatibility(
    metric_function,
    point,
    *,
    steps=None,
    relative_step=1e-5,
    atol=1e-7,
    rtol=1e-7,
):
    """Vérification numérique de nabla g = 0."""

    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol invalide.")

    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol invalide.")

    residual = metric_compatibility_residual(
        metric_function,
        point,
        steps=steps,
        relative_step=relative_step,
    )

    g = evaluate_metric(
        metric_function,
        point,
    )

    scale = max(
        1.0,
        float(np.max(np.abs(g))),
    )

    return bool(
        np.max(np.abs(residual))
        <= atol + rtol * scale
    )


# ============================================================
# ADAPTATEURS BOYER-LINDQUIST
# ============================================================

def make_kerr_metric_function(kerr):
    """
    Adapte un objet KerrMetric.

    Interface attendue :
        kerr.covariant(r, theta)
    """

    if not callable(getattr(kerr, "covariant", None)):
        raise TypeError(
            "L'objet doit exposer covariant(r, theta)."
        )

    def metric_function(point):

        x = validate_point(point)

        return kerr.covariant(
            float(x[1]),
            float(x[2]),
        )

    return metric_function


def make_perturbed_metric_function(perturbed_metric):
    """
    Adapte un objet PerturbedKerrMetric.

    Interface attendue :
        perturbed_metric.covariant(r, theta)
    """

    if not callable(
        getattr(perturbed_metric, "covariant", None)
    ):
        raise TypeError(
            "L'objet doit exposer covariant(r, theta)."
        )

    def metric_function(point):

        x = validate_point(point)

        return perturbed_metric.covariant(
            float(x[1]),
            float(x[2]),
        )

    return metric_function


# ============================================================
# AUTO-TEST
# ============================================================

def _self_test():

    # Minkowski en coordonnées cartésiennes.

    def minkowski_metric(_point):
        return np.diag([
            -1.0,
            1.0,
            1.0,
            1.0,
        ])

    point = np.array([
        0.0,
        1.0,
        2.0,
        3.0,
    ])

    gamma = christoffel_symbols(
        minkowski_metric,
        point,
    )

    assert gamma.shape == (4, 4, 4)

    assert np.allclose(
        gamma,
        0.0,
        atol=1e-12,
        rtol=0.0,
    )

    residual = metric_compatibility_residual(
        minkowski_metric,
        point,
    )

    assert np.allclose(
        residual,
        0.0,
        atol=1e-12,
        rtol=0.0,
    )

    assert verify_metric_compatibility(
        minkowski_metric,
        point,
    )

    vector = np.array([
        1.0,
        2.0,
        3.0,
        4.0,
    ])

    partial_vector = np.zeros((4, 4))

    nabla_vector = covariant_derivative_vector(
        minkowski_metric,
        point,
        vector,
        vector_derivatives=partial_vector,
    )

    assert np.allclose(
        nabla_vector,
        0.0,
        atol=1e-12,
    )

    covector = np.array([
        1.0,
        -2.0,
        0.5,
        3.0,
    ])

    partial_covector = np.zeros((4, 4))

    nabla_covector = covariant_derivative_covector(
        minkowski_metric,
        point,
        covector,
        covector_derivatives=partial_covector,
    )

    assert np.allclose(
        nabla_covector,
        0.0,
        atol=1e-12,
    )

    tensor = np.eye(4)

    partial_tensor = np.zeros((4, 4, 4))

    nabla_tensor = covariant_derivative_tensor2(
        minkowski_metric,
        point,
        tensor,
        tensor_derivatives=partial_tensor,
    )

    assert np.allclose(
        nabla_tensor,
        0.0,
        atol=1e-12,
    )

    # Métrique variable :
    #
    # ds² = -dt² + A(x)² dx² + dy² + dz²
    #
    # avec A(x) = 1 + 0.1 x.

    def variable_metric(x):

        a = 1.0 + 0.1 * x[1]

        return np.diag([
            -1.0,
            a * a,
            1.0,
            1.0,
        ])

    p2 = np.array([
        0.0,
        1.0,
        0.0,
        0.0,
    ])

    gamma2 = christoffel_symbols(
        variable_metric,
        p2,
    )

    expected = 0.1 / 1.1

    assert math.isclose(
        gamma2[1, 1, 1],
        expected,
        rel_tol=2e-5,
        abs_tol=2e-7,
    )

    assert verify_metric_compatibility(
        variable_metric,
        p2,
        relative_step=1e-5,
        atol=2e-7,
        rtol=2e-7,
    )

    print(
        "covariant_derivative.py : self-test OK"
    )


if __name__ == "__main__":
    _self_test()
