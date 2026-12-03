
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Déformation de marée d'un objet compact dans un système binaire.

Modèle
------
Champ de marée newtonien à l'ordre quadrupolaire dominant (l = 2)
et réponse linéaire quasi statique.

Unités géométriques :
    G = c = 1

Conventions
-----------
Tenseur de marée externe :
    E_ij = (M_compagnon / r^3) * (3 n_i n_j - delta_ij)

Moment quadrupolaire induit :
    Q_ij = -lambda * E_ij

Déformabilité dimensionnelle :
    lambda = (2/3) * k2 * R_etoile^5

Compacité :
    C = M_etoile / R_etoile

Déformabilité adimensionnelle :
    Lambda = lambda / M_etoile^5
           = (2/3) * k2 / C^5

Intensité relative du champ de marée :
    epsilon_maree = (M_compagnon / M_etoile)
                    * (R_etoile / r)^3

Domaine de validité et limites physiques
----------------------------------------
- Approximation newtonienne, quasi statique et quadrupolaire.
- Objet déformé sphérique, statique et sans rotation propre.
- Dans cette approximation, C < 0.5, soit R > 2M.
  Cette condition est nécessaire à la géométrie considérée, mais ne
  garantit ni la stabilité ni la réalisabilité de l'objet.
- Le compagnon est traité comme une masse ponctuelle.
- Le régime linéaire suppose une intensité de marée suffisamment faible.
- Le seuil d'avertissement epsilon_maree > 0.1 est heuristique :
  il ne constitue pas une frontière physique universelle.
- Le module ne résout pas les perturbations relativistes internes,
  les marées dynamiques, les résonances, les modes propres de fluide
  ni les déformations non linéaires.

Ce module fournit une approximation de réponse de marée.
Il ne constitue pas un solveur complet de dynamique binaire relativiste.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import numpy.typing as npt


class TidalDeformationError(ValueError):
    """Exception levée lorsque les paramètres ou résultats sont invalides."""


def _valider_reel_strictement_positif(
    valeur: Any,
    nom: str,
) -> float:
    """Valide et retourne un réel fini strictement positif."""

    if isinstance(valeur, (bool, np.bool_)) or not isinstance(valeur, Real):
        raise TidalDeformationError(
            f"'{nom}' doit être un nombre réel non booléen."
        )

    try:
        flottant = float(valeur)
    except (TypeError, ValueError, OverflowError) as err:
        raise TidalDeformationError(
            f"Conversion impossible pour '{nom}'."
        ) from err

    if not np.isfinite(flottant) or flottant <= 0.0:
        raise TidalDeformationError(
            f"'{nom}' doit être strictement positif et fini."
        )

    return flottant


def _valider_reel_positif_ou_nul(
    valeur: Any,
    nom: str,
) -> float:
    """Valide et retourne un réel fini positif ou nul."""

    if isinstance(valeur, (bool, np.bool_)) or not isinstance(valeur, Real):
        raise TidalDeformationError(
            f"'{nom}' doit être un nombre réel non booléen."
        )

    try:
        flottant = float(valeur)
    except (TypeError, ValueError, OverflowError) as err:
        raise TidalDeformationError(
            f"Conversion impossible pour '{nom}'."
        ) from err

    if not np.isfinite(flottant) or flottant < 0.0:
        raise TidalDeformationError(
            f"'{nom}' doit être positif ou nul et fini."
        )

    return flottant


def _verifier_fini(valeur: Any, nom: str) -> None:
    """Lève une erreur si une valeur numérique n'est pas finie."""

    try:
        valide = bool(np.all(np.isfinite(valeur)))
    except (TypeError, ValueError, OverflowError) as err:
        raise TidalDeformationError(
            f"Impossible de vérifier la finitude de '{nom}'."
        ) from err

    if not valide:
        raise TidalDeformationError(
            f"Valeur non finie détectée dans '{nom}'."
        )


def _valider_vecteur_direction(
    direction: Any,
) -> npt.NDArray[np.float64]:
    """
    Valide et normalise un vecteur directeur tridimensionnel.

    Rejette les vecteurs complexes, booléens, irréguliers ou nuls.
    La mise à l'échelle préalable protège la normalisation contre
    les débordements liés aux grandes coordonnées.
    """

    try:
        tableau_brut = np.asarray(direction)
    except Exception as err:
        raise TidalDeformationError(
            "Impossible d'interpréter le vecteur de direction."
        ) from err

    if (
        np.iscomplexobj(tableau_brut)
        or tableau_brut.dtype.kind in ("b", "c", "O", "U", "S")
    ):
        raise TidalDeformationError(
            "La direction doit contenir uniquement des réels non booléens."
        )

    try:
        vecteur = np.asarray(tableau_brut, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as err:
        raise TidalDeformationError(
            "Conversion du vecteur de direction impossible."
        ) from err

    if vecteur.shape != (3,):
        raise TidalDeformationError(
            f"La direction doit avoir la forme (3,), reçue : {vecteur.shape}."
        )

    _verifier_fini(vecteur, "vecteur de direction")

    max_abs = float(np.max(np.abs(vecteur)))

    if max_abs == 0.0:
        raise TidalDeformationError(
            "Le vecteur de direction ne peut pas être nul."
        )

    vecteur_echelle = vecteur / max_abs
    norme_echelle = float(np.linalg.norm(vecteur_echelle))

    if not np.isfinite(norme_echelle) or norme_echelle == 0.0:
        raise TidalDeformationError(
            "Norme du vecteur de direction invalide."
        )

    unitaire = vecteur_echelle / norme_echelle
    unitaire.flags.writeable = False

    return unitaire


def _projeter_stf(
    tenseur: npt.NDArray[np.float64],
    nom: str,
) -> npt.NDArray[np.float64]:
    """
    Projette une matrice réelle 3x3 sur l'espace des tenseurs STF.

    STF : symétrique et à trace nulle.
    """

    matrice = np.asarray(tenseur, dtype=np.float64)

    if matrice.shape != (3, 3):
        raise TidalDeformationError(
            f"'{nom}' doit avoir la forme (3, 3)."
        )

    _verifier_fini(matrice, nom)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            symetrique = 0.5 * (matrice + matrice.T)
            trace = np.trace(symetrique)
            resultat = symetrique - (trace / 3.0) * np.eye(3)

    except (FloatingPointError, OverflowError, ZeroDivisionError) as err:
        raise TidalDeformationError(
            f"Échec numérique de la projection STF de '{nom}'."
        ) from err

    _verifier_fini(resultat, f"projection STF de {nom}")

    resultat = np.array(resultat, dtype=np.float64, copy=True)
    resultat.flags.writeable = False

    return resultat


@dataclass(frozen=True)
class TidalDeformationResult:
    """
    Résultat d'une réponse quadrupolaire linéaire.

    Les tenseurs sont réels, symétriques, à trace nulle et immuables.
    """

    tidal_tensor: npt.NDArray[np.float64]
    induced_quadrupole: npt.NDArray[np.float64]
    tidal_strength: float
    deformability_lambda: float
    dimensionless_deformability: float

    def __post_init__(self) -> None:
        """Valide et protège tous les attributs du résultat."""

        for nom in (
            "tidal_strength",
            "deformability_lambda",
            "dimensionless_deformability",
        ):
            valeur = getattr(self, nom)

            if (
                isinstance(valeur, (bool, np.bool_))
                or not isinstance(valeur, Real)
            ):
                raise TidalDeformationError(
                    f"'{nom}' doit être un scalaire réel non booléen."
                )

            try:
                flottant = float(valeur)
            except (TypeError, ValueError, OverflowError) as err:
                raise TidalDeformationError(
                    f"Conversion impossible pour '{nom}'."
                ) from err

            if not np.isfinite(flottant) or flottant < 0.0:
                raise TidalDeformationError(
                    f"'{nom}' doit être fini et positif ou nul."
                )

            object.__setattr__(self, nom, flottant)

        for nom in ("tidal_tensor", "induced_quadrupole"):
            try:
                brut = np.asarray(getattr(self, nom))
            except Exception as err:
                raise TidalDeformationError(
                    f"Impossible d'interpréter le tenseur '{nom}'."
                ) from err

            if (
                np.iscomplexobj(brut)
                or brut.dtype.kind in ("b", "c", "O", "U", "S")
            ):
                raise TidalDeformationError(
                    f"Le tenseur '{nom}' doit contenir uniquement des réels."
                )

            try:
                tenseur = np.asarray(brut, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as err:
                raise TidalDeformationError(
                    f"Conversion impossible du tenseur '{nom}'."
                ) from err

            if tenseur.shape != (3, 3):
                raise TidalDeformationError(
                    f"Le tenseur '{nom}' doit avoir la forme (3, 3)."
                )

            _verifier_fini(tenseur, nom)

            if not np.allclose(
                tenseur,
                tenseur.T,
                rtol=1e-12,
                atol=1e-14,
            ):
                raise TidalDeformationError(
                    f"Le tenseur '{nom}' doit être symétrique."
                )

            if not np.isclose(
                np.trace(tenseur),
                0.0,
                rtol=0.0,
                atol=1e-12,
            ):
                raise TidalDeformationError(
                    f"Le tenseur '{nom}' doit être à trace nulle."
                )

            copie = np.array(tenseur, dtype=np.float64, copy=True)
            copie.flags.writeable = False

            object.__setattr__(self, nom, copie)


def tidal_deformability(
    radius: float,
    love_number_k2: float,
) -> float:
    """
    Calcule la déformabilité quadrupolaire dimensionnelle :

        lambda = (2/3) * k2 * R^5

    Unités géométriques G = c = 1.
    """

    r = _valider_reel_strictement_positif(radius, "radius")
    k2 = _valider_reel_positif_ou_nul(
        love_number_k2,
        "love_number_k2",
    )

    try:
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            r_pow_5 = np.float64(r) ** 5
            lambda_val = (np.float64(2.0) / 3.0) * k2 * r_pow_5

    except (FloatingPointError, OverflowError) as err:
        raise TidalDeformationError(
            "Débordement arithmétique lors du calcul de lambda."
        ) from err

    _verifier_fini(lambda_val, "lambda")

    return float(lambda_val)


def dimensionless_tidal_deformability(
    mass: float,
    radius: float,
    love_number_k2: float,
) -> float:
    """
    Calcule la déformabilité quadrupolaire adimensionnelle :

        Lambda = (2/3) * k2 * (R/M)^5

    La restriction C < 0.5 correspond au modèle sphérique statique
    non rotatif décrit dans la documentation.
    """

    m = _valider_reel_strictement_positif(mass, "mass")
    r = _valider_reel_strictement_positif(radius, "radius")
    k2 = _valider_reel_positif_ou_nul(
        love_number_k2,
        "love_number_k2",
    )

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        compacite = np.float64(m) / np.float64(r)

    if not np.isfinite(compacite) or compacite <= 0.0:
        raise TidalDeformationError(
            "Compacité numériquement invalide."
        )

    if compacite >= 0.5:
        raise TidalDeformationError(
            f"Compacité C = M/R = {compacite:.6g} >= 0.5. "
            "Dans le modèle sphérique statique non rotatif, "
            "le rayon doit être strictement supérieur à 2M."
        )

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            compacite_pow_5 = np.float64(compacite) ** 5

            if compacite_pow_5 == 0.0:
                raise TidalDeformationError(
                    "Compacité^5 sous-fluante : calcul de Lambda impossible."
                )

            lambda_adim = (
                (np.float64(2.0) / 3.0)
                * k2
                / compacite_pow_5
            )

    except (FloatingPointError, OverflowError, ZeroDivisionError) as err:
        raise TidalDeformationError(
            "Échec numérique du calcul de Lambda."
        ) from err

    _verifier_fini(lambda_adim, "Lambda")

    return float(lambda_adim)


def compute_tidal_tensor(
    companion_mass: float,
    separation: float,
    direction: Any = (1.0, 0.0, 0.0),
) -> npt.NDArray[np.float64]:
    """
    Calcule le tenseur de marée newtonien :

        E_ij = (M_compagnon / r^3) * (3 n_i n_j - delta_ij)

    Le compagnon est traité comme une masse ponctuelle.
    """

    m_comp = _valider_reel_strictement_positif(
        companion_mass,
        "companion_mass",
    )
    r = _valider_reel_strictement_positif(
        separation,
        "separation",
    )
    n = _valider_vecteur_direction(direction)

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            r_pow_3 = np.float64(r) ** 3
            amplitude = np.float64(m_comp) / r_pow_3

            matrice_angulaire = (
                3.0 * np.outer(n, n)
                - np.eye(3, dtype=np.float64)
            )

            e_ij = amplitude * matrice_angulaire

    except (FloatingPointError, OverflowError, ZeroDivisionError) as err:
        raise TidalDeformationError(
            "Échec numérique du calcul du tenseur de marée."
        ) from err

    return _projeter_stf(e_ij, "tidal_tensor")


def compute_tidal_deformation(
    star_mass: float,
    star_radius: float,
    companion_mass: float,
    separation: float,
    love_number_k2: float,
    direction: Any = (1.0, 0.0, 0.0),
) -> TidalDeformationResult:
    """
    Calcule la réponse quadrupolaire linéaire d'une étoile compacte.

    Le compagnon est traité comme une masse ponctuelle.
    La séparation est mesurée entre les centres des deux objets.
    """

    m_star = _valider_reel_strictement_positif(
        star_mass,
        "star_mass",
    )
    r_star = _valider_reel_strictement_positif(
        star_radius,
        "star_radius",
    )
    m_comp = _valider_reel_strictement_positif(
        companion_mass,
        "companion_mass",
    )
    sep = _valider_reel_strictement_positif(
        separation,
        "separation",
    )
    k2 = _valider_reel_positif_ou_nul(
        love_number_k2,
        "love_number_k2",
    )

    if sep <= r_star:
        raise TidalDeformationError(
            "La séparation entre les centres doit être supérieure "
            "au rayon de l'étoile déformée."
        )

    e_ij = compute_tidal_tensor(
        companion_mass=m_comp,
        separation=sep,
        direction=direction,
    )

    lambda_val = tidal_deformability(
        radius=r_star,
        love_number_k2=k2,
    )

    lambda_adim = dimensionless_tidal_deformability(
        mass=m_star,
        radius=r_star,
        love_number_k2=k2,
    )

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            q_ij = -np.float64(lambda_val) * e_ij

            rapport_masse = np.float64(m_comp) / np.float64(m_star)
            rapport_rayon = np.float64(r_star) / np.float64(sep)

            intensite_maree = (
                rapport_masse * rapport_rayon**3
            )

    except (FloatingPointError, OverflowError, ZeroDivisionError) as err:
        raise TidalDeformationError(
            "Échec numérique du calcul de la réponse de marée."
        ) from err

    _verifier_fini(q_ij, "quadrupole induit")
    _verifier_fini(intensite_maree, "intensité de marée")

    q_ij = _projeter_stf(
        q_ij,
        "induced_quadrupole",
    )

    intensite_maree = float(intensite_maree)

    # Seuil heuristique de signalement, non frontière physique universelle.
    if intensite_maree > 0.1:
        warnings.warn(
            f"Intensité relative de marée élevée "
            f"({intensite_maree:.3e} > 0.1). "
            "La validité de l'approximation linéaire quasi statique "
            "doit être examinée.",
            RuntimeWarning,
            stacklevel=2,
        )

    return TidalDeformationResult(
        tidal_tensor=e_ij,
        induced_quadrupole=q_ij,
        tidal_strength=intensite_maree,
        deformability_lambda=lambda_val,
        dimensionless_deformability=lambda_adim,
    )


def compute_binary_effective_deformability(
    m1: float,
    m2: float,
    lambda_adim1: float | None = None,
    lambda_adim2: float | None = None,
    **kwargs: float,
) -> float:
    """
    Calcule la déformabilité adimensionnelle effective d'un système binaire.

        Lambda_tilde = (16/13) * [
            (m1 + 12*m2) * m1^4 * Lambda_1
            + (m2 + 12*m1) * m2^4 * Lambda_2
        ] / (m1 + m2)^5

    Paramètres
    ----------
    m1, m2 :
        Masses des deux composantes en unités géométriques.

    lambda_adim1, lambda_adim2 :
        Déformabilités adimensionnelles Lambda_1 et Lambda_2.

    Compatibilité
    -------------
    Les anciens noms lambda1 et lambda2 sont acceptés.
    Il est interdit de fournir simultanément l'ancien et le nouveau nom
    pour une même composante.
    """

    if "lambda1" in kwargs:
        if lambda_adim1 is not None:
            raise TidalDeformationError(
                "Fournir lambda_adim1 ou lambda1, mais pas les deux."
            )
        lambda_adim1 = kwargs.pop("lambda1")

    if "lambda2" in kwargs:
        if lambda_adim2 is not None:
            raise TidalDeformationError(
                "Fournir lambda_adim2 ou lambda2, mais pas les deux."
            )
        lambda_adim2 = kwargs.pop("lambda2")

    if kwargs:
        raise TidalDeformationError(
            f"Paramètres inattendus : {list(kwargs.keys())}."
        )

    if lambda_adim1 is None or lambda_adim2 is None:
        raise TidalDeformationError(
            "Les deux déformabilités adimensionnelles sont obligatoires."
        )

    m1_val = _valider_reel_strictement_positif(m1, "m1")
    m2_val = _valider_reel_strictement_positif(m2, "m2")

    l1_val = _valider_reel_positif_ou_nul(
        lambda_adim1,
        "lambda_adim1",
    )
    l2_val = _valider_reel_positif_ou_nul(
        lambda_adim2,
        "lambda_adim2",
    )

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            m1_np = np.float64(m1_val)
            m2_np = np.float64(m2_val)

            m_tot = m1_np + m2_np

            m_tot_pow_5 = m_tot**5
            m1_pow_4 = m1_np**4
            m2_pow_4 = m2_np**4

            terme1 = (
                (m1_np + 12.0 * m2_np)
                * m1_pow_4
                * l1_val
            )

            terme2 = (
                (m2_np + 12.0 * m1_np)
                * m2_pow_4
                * l2_val
            )

            somme_termes = terme1 + terme2

            lambda_tilde = (
                (16.0 / 13.0)
                * somme_termes
                / m_tot_pow_5
            )

    except (FloatingPointError, OverflowError, ZeroDivisionError) as err:
        raise TidalDeformationError(
            "Échec numérique du calcul de Lambda_tilde."
        ) from err

    _verifier_fini(lambda_tilde, "Lambda_tilde")

    return float(lambda_tilde)


def _executer_tests_robustesse() -> None:
    """
    Tests autonomes de cohérence mathématique et de robustesse.

    Ces tests ne remplacent pas les tests indépendants du répertoire tests/.
    """

    # 1. Cas nominal
    res = compute_tidal_deformation(
        star_mass=1.4,
        star_radius=12.0,
        companion_mass=1.4,
        separation=60.0,
        love_number_k2=0.08,
        direction=(0.0, 3.0, 4.0),
    )

    # 2. Immuabilité des tenseurs
    try:
        res.tidal_tensor[0, 0] = 999.0
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Le tenseur de marée devrait être immuable."
        )

    try:
        res.induced_quadrupole[0, 0] = 999.0
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Le quadrupole induit devrait être immuable."
        )

    # 3. Symétrie, trace et relation constitutive
    assert np.allclose(
        res.tidal_tensor,
        res.tidal_tensor.T,
    )

    assert np.isclose(
        np.trace(res.tidal_tensor),
        0.0,
        atol=1e-14,
    )

    assert np.allclose(
        res.induced_quadrupole,
        -res.deformability_lambda * res.tidal_tensor,
        rtol=1e-12,
        atol=1e-14,
    )

    # 4. Spectre propre analytique
    valeurs_propres = np.sort(
        np.linalg.eigvalsh(res.tidal_tensor)
    )

    echelle = 1.4 / (60.0**3)

    attendu = np.sort(
        np.array([-1.0, -1.0, 2.0]) * echelle
    )

    assert np.allclose(
        valeurs_propres,
        attendu,
        rtol=1e-12,
        atol=1e-16,
    )

    # 5. Intensité relative
    assert np.isclose(
        res.tidal_strength,
        0.008,
        rtol=1e-12,
    )

    # 6. Invariance de la direction sous changement d'échelle
    tenseur_geant = compute_tidal_tensor(
        companion_mass=1.0,
        separation=100.0,
        direction=(1e200, 1e200, 1e200),
    )

    tenseur_normal = compute_tidal_tensor(
        companion_mass=1.0,
        separation=100.0,
        direction=(1.0, 1.0, 1.0),
    )

    assert np.allclose(
        tenseur_geant,
        tenseur_normal,
        rtol=1e-12,
        atol=1e-16,
    )

    # 7. Entrées invalides
    cas_invalides = [
        {
            "star_mass": -1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
        },
        {
            "star_mass": 1.4,
            "star_radius": 2.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 10.0,
            "love_number_k2": 0.08,
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": -0.01,
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
            "direction": (0.0, 0.0, 0.0),
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
            "direction": (1.0, 0.0, 1j),
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
            "direction": (True, False, False),
        },
        {
            "star_mass": 1.4,
            "star_radius": 12.0,
            "companion_mass": 1.4,
            "separation": 50.0,
            "love_number_k2": 0.08,
            "direction": [[1.0, 0.0], [0.0]],
        },
    ]

    for params in cas_invalides:
        try:
            compute_tidal_deformation(**params)
        except TidalDeformationError:
            pass
        else:
            raise AssertionError(
                f"Une entrée invalide a été acceptée : {params}"
            )

    # 8. Débordement dans lambda
    try:
        tidal_deformability(
            radius=1e100,
            love_number_k2=0.1,
        )
    except TidalDeformationError:
        pass
    else:
        raise AssertionError(
            "Le débordement de radius^5 n'a pas été détecté."
        )

    # 9. Débordement dans le calcul binaire
    try:
        compute_binary_effective_deformability(
            m1=1e100,
            m2=1e100,
            lambda_adim1=100.0,
            lambda_adim2=100.0,
        )
    except TidalDeformationError:
        pass
    else:
        raise AssertionError(
            "Le débordement du calcul binaire n'a pas été détecté."
        )

    # 10. Rejet des tenseurs complexes dans la dataclass
    try:
        TidalDeformationResult(
            tidal_tensor=np.zeros((3, 3), dtype=complex),
            induced_quadrupole=np.zeros((3, 3)),
            tidal_strength=0.01,
            deformability_lambda=10.0,
            dimensionless_deformability=100.0,
        )
    except TidalDeformationError:
        pass
    else:
        raise AssertionError(
            "Un tenseur complexe a été accepté."
        )

    # 11. Rejet des tenseurs irréguliers
    try:
        TidalDeformationResult(
            tidal_tensor=[[1.0, 0.0], [0.0]],
            induced_quadrupole=np.zeros((3, 3)),
            tidal_strength=0.01,
            deformability_lambda=10.0,
            dimensionless_deformability=100.0,
        )
    except TidalDeformationError:
        pass
    else:
        raise AssertionError(
            "Un tenseur irrégulier a été accepté."
        )

    # 12. Avertissement en régime de marée forte
    with warnings.catch_warnings(record=True) as avertissements:
        warnings.simplefilter("always")

        compute_tidal_deformation(
            star_mass=1.4,
            star_radius=12.0,
            companion_mass=10.0,
            separation=15.0,
            love_number_k2=0.08,
        )

        assert any(
            issubclass(a.category, RuntimeWarning)
            for a in avertissements
        )

    # 13. Déformabilité binaire symétrique
    lambda_eff = compute_binary_effective_deformability(
        1.4,
        1.4,
        300.0,
        300.0,
    )

    assert np.isclose(
        lambda_eff,
        300.0,
        atol=1e-12,
    )

    # 14. Compatibilité avec les anciens noms
    lambda_ancien = compute_binary_effective_deformability(
        m1=1.4,
        m2=1.4,
        lambda1=300.0,
        lambda2=300.0,
    )

    assert np.isclose(
        lambda_ancien,
        300.0,
        atol=1e-12,
    )

    # 15. Rejet des noms simultanés
    try:
        compute_binary_effective_deformability(
            m1=1.4,
            m2=1.4,
            lambda_adim1=300.0,
            lambda_adim2=300.0,
            lambda1=300.0,
        )
    except TidalDeformationError:
        pass
    else:
        raise AssertionError(
            "Les noms d'arguments contradictoires n'ont pas été rejetés."
        )

    print(
        "tidal_deformation.py : tests internes terminés avec succès."
    )


if __name__ == "__main__":
    _executer_tests_robustesse()
