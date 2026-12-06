#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
weyl_tensor.py

Calcul numérique du tenseur de Weyl à partir :
    - du tenseur de Riemann mixte R^a_bcd ;
    - de la métrique covariante g_ab.

Convention de signature : (-,+,+,+).

Convention de Riemann :
R^a_bcd =
    d_c Gamma^a_db
  - d_d Gamma^a_cb
  + Gamma^a_ce Gamma^e_db
  - Gamma^a_de Gamma^e_cb

Le tenseur de Weyl retourné est entièrement covariant :
C_abcd.

ATTENTION
---------
Le résultat dépend de la précision du tenseur de Riemann
fourni en entrée. Avec des dérivées finies, il faut vérifier
la convergence en faisant varier les pas numériques.
"""

from __future__ import annotations

import numpy as np


class WeylTensorError(ValueError):
    """Erreur de validation du tenseur de Weyl."""


def _validate_metric(metric_covariant: np.ndarray) -> np.ndarray:
    """Valide une métrique covariante 4x4."""
    g = np.asarray(metric_covariant, dtype=float)

    if g.shape != (4, 4):
        raise WeylTensorError(
            f"La métrique doit être 4x4, forme reçue : {g.shape}"
        )

    if not np.all(np.isfinite(g)):
        raise WeylTensorError("La métrique contient des valeurs non finies.")

    if not np.allclose(g, g.T, rtol=1e-10, atol=1e-12):
        raise WeylTensorError("La métrique doit être symétrique.")

    determinant = float(np.linalg.det(g))

    if not np.isfinite(determinant) or abs(determinant) < 1e-14:
        raise WeylTensorError("La métrique est singulière ou mal conditionnée.")

    return g


def _validate_riemann(riemann_mixed: np.ndarray) -> np.ndarray:
    """Valide un tenseur de Riemann mixte 4x4x4x4."""
    R = np.asarray(riemann_mixed, dtype=float)

    if R.shape != (4, 4, 4, 4):
        raise WeylTensorError(
            f"Le tenseur de Riemann doit être 4x4x4x4, forme reçue : {R.shape}"
        )

    if not np.all(np.isfinite(R)):
        raise WeylTensorError(
            "Le tenseur de Riemann contient des valeurs non finies."
        )

    return R


def weyl_tensor_from_riemann(
    riemann_mixed: np.ndarray,
    metric_covariant: np.ndarray,
) -> np.ndarray:
    """
    Construit le tenseur de Weyl entièrement covariant C_abcd.

    Paramètres
    ----------
    riemann_mixed:
        Tenseur R^a_bcd.

    metric_covariant:
        Métrique covariante g_ab.

    Retour
    ------
    numpy.ndarray
        Tenseur de Weyl C_abcd.

    Formule en dimension quatre
    ---------------------------
    C_abcd = R_abcd
      - 1/2 (g_ac R_bd - g_ad R_bc
             - g_bc R_ad + g_bd R_ac)
      + R/6 (g_ac g_bd - g_ad g_bc)
    """

    Rm = _validate_riemann(riemann_mixed)
    g = _validate_metric(metric_covariant)

    g_inv = np.linalg.inv(g)

    # Abaissement du premier indice :
    # R_abcd = g_ae R^e_bcd
    R_cov = np.einsum("ae,ebcd->abcd", g, Rm)

    # Contraction de Ricci :
    # R_bd = R^a_bad
    ricci = np.einsum("abad->bd", Rm)

    # Scalaire de Ricci :
    # R = g^bd R_bd
    scalar_ricci = float(np.einsum("bd,bd->", g_inv, ricci))

    # Construction des termes métriques.
    term1 = np.einsum("ac,bd->abcd", g, ricci)
    term2 = np.einsum("ad,bc->abcd", g, ricci)
    term3 = np.einsum("bc,ad->abcd", g, ricci)
    term4 = np.einsum("bd,ac->abcd", g, ricci)

    ricci_part = 0.5 * (
        term1 - term2 - term3 + term4
    )

    metric_product_1 = np.einsum("ac,bd->abcd", g, g)
    metric_product_2 = np.einsum("ad,bc->abcd", g, g)

    scalar_part = (
        scalar_ricci / 6.0
    ) * (metric_product_1 - metric_product_2)

    C = R_cov - ricci_part + scalar_part

    if not np.all(np.isfinite(C)):
        raise WeylTensorError(
            "Le tenseur de Weyl calculé contient des valeurs non finies."
        )

    return C


def weyl_squared(
    weyl_covariant: np.ndarray,
    metric_contravariant: np.ndarray,
) -> float:
    """
    Calcule l'invariant scalaire :

        C² = C_abcd C^abcd

    Les quatre indices sont relevés avec la métrique inverse.
    """

    C = _validate_riemann(weyl_covariant)
    g_inv = np.asarray(metric_contravariant, dtype=float)

    if g_inv.shape != (4, 4):
        raise WeylTensorError(
            "La métrique contravariante doit être de forme 4x4."
        )

    if not np.all(np.isfinite(g_inv)):
        raise WeylTensorError(
            "La métrique inverse contient des valeurs non finies."
        )

    result = np.einsum(
        "abcd,ae,bf,cg,dh,efgh->",
        C,
        g_inv,
        g_inv,
        g_inv,
        g_inv,
        C,
        optimize=True,
    )

    result = float(result)

    if not np.isfinite(result):
        raise WeylTensorError(
            "L'invariant de Weyl calculé n'est pas fini."
        )

    return result


def weyl_diagnostics(
    weyl_covariant: np.ndarray,
    metric_contravariant: np.ndarray,
) -> dict[str, float]:
    """
    Évalue les résidus numériques des symétries du tenseur de Weyl.

    Diagnostics :
        - antisymétrie du premier couple ;
        - antisymétrie du dernier couple ;
        - échange des deux couples ;
        - nullité des contractions de trace.

    Les résidus sont normalisés par la norme de Frobenius
    du tenseur de Weyl.
    """

    C = _validate_riemann(weyl_covariant)
    g_inv = np.asarray(metric_contravariant, dtype=float)

    if g_inv.shape != (4, 4):
        raise WeylTensorError(
            "La métrique inverse doit être de forme 4x4."
        )

    if not np.all(np.isfinite(g_inv)):
        raise WeylTensorError(
            "La métrique inverse contient des valeurs non finies."
        )

    norm_C = float(np.linalg.norm(C))

    denominator = max(norm_C, 1e-30)

    anti_first = C + np.transpose(C, (1, 0, 2, 3))
    anti_last = C + np.transpose(C, (0, 1, 3, 2))
    pair_exchange = C - np.transpose(C, (2, 3, 0, 1))

    # Contraction des premier et troisième indices.
    trace_13 = np.einsum("ac,abcd->bd", g_inv, C)

    # Contraction des premier et deuxième indices.
    trace_12 = np.einsum("ab,abcd->cd", g_inv, C)

    return {
        "antisymmetry_first_relative": (
            float(np.linalg.norm(anti_first)) / denominator
        ),
        "antisymmetry_last_relative": (
            float(np.linalg.norm(anti_last)) / denominator
        ),
        "pair_exchange_relative": (
            float(np.linalg.norm(pair_exchange)) / denominator
        ),
        "trace_relative": (
            max(
                float(np.linalg.norm(trace_13)),
                float(np.linalg.norm(trace_12)),
            ) / denominator
        ),
    }


def _self_test() -> None:
    """
    Test analytique d'un espace de courbure constante.

    Pour une métrique plate de Minkowski et un tenseur
    R_abcd = k(g_ac g_bd - g_ad g_bc), le tenseur de Weyl
    doit être nul en dimension quatre.
    """

    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    g_inv = np.linalg.inv(g)

    k = 0.25

    R_cov = k * (
        np.einsum("ac,bd->abcd", g, g)
        - np.einsum("ad,bc->abcd", g, g)
    )

    # Remontée du premier indice :
    # R^a_bcd = g^ae R_ebcd
    R_mixed = np.einsum("ae,ebcd->abcd", g_inv, R_cov)

    C = weyl_tensor_from_riemann(R_mixed, g)

    norm = float(np.linalg.norm(C))

    if norm > 1e-12:
        raise AssertionError(
            f"Le tenseur de Weyl devrait être nul : norme={norm:.6e}"
        )

    C2 = weyl_squared(C, g_inv)

    if abs(C2) > 1e-12:
        raise AssertionError(
            f"L'invariant de Weyl devrait être nul : C²={C2:.6e}"
        )

    diagnostics = weyl_diagnostics(C, g_inv)

    if any(value > 1e-10 for value in diagnostics.values()):
        raise AssertionError(
            f"Diagnostics du test analytique non satisfaits : {diagnostics}"
        )

    print("weyl_tensor.py : self-test OK")


if __name__ == "__main__":
    _self_test()
