#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
src/kno/binary_system/tidal_deformation.py

Estimation newtonienne du champ de marée et de la réponse
linéaire simplifiée d'une étoile à neutrons.

Unités :
    G = c = 1
    Masses et distances en unités géométriques.

Champ de marée :
    E_ij = ∂_i ∂_j Phi

Pour un compagnon ponctuel de masse M à distance d :
    E_ij = M/d³ (delta_ij - 3 n_i n_j)

Convention :
    Phi = -M/r

La déformation est représentée par une réponse quadrupolaire
paramétrique utilisant le nombre de Love k2.

LIMITES
-------
Ce module ne résout pas les équations relativistes de structure.
Il ne calcule pas le nombre de Love à partir d'une équation d'état.
Il ne décrit pas la rupture, la résonance ou la réponse dynamique.
La réponse quadrupolaire proposée est une approximation statique
linéaire, et non une simulation hydrodynamique.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


Array = np.ndarray


class TidalDeformationError(ValueError):
    """Erreur de paramètres ou de calcul de marée."""


@dataclass(frozen=True)
class TidalParameters:
    """
    Paramètres du système de marée.

    companion_mass:
        Masse du compagnon en unités géométriques.

    separation:
        Distance entre les centres des deux corps.

    stellar_radius:
        Rayon de l'étoile déformée.

    love_number_k2:
        Nombre de Love quadrupolaire statique.
        Doit être fourni par un modèle physique indépendant.
    """

    companion_mass: float
    separation: float
    stellar_radius: float
    love_number_k2: float

    def validate(self) -> None:
        values = (
            self.companion_mass,
            self.separation,
            self.stellar_radius,
            self.love_number_k2,
        )

        if not all(math.isfinite(v) for v in values):
            raise TidalDeformationError(
                "Les paramètres doivent être finis."
            )

        if self.companion_mass <= 0.0:
            raise TidalDeformationError(
                "La masse du compagnon doit être positive."
            )

        if self.separation <= 0.0:
            raise TidalDeformationError(
                "La séparation doit être positive."
            )

        if self.stellar_radius <= 0.0:
            raise TidalDeformationError(
                "Le rayon stellaire doit être positif."
            )

        if self.love_number_k2 < 0.0:
            raise TidalDeformationError(
                "Le nombre de Love k2 doit être non négatif."
            )

        if self.separation <= self.stellar_radius:
            raise TidalDeformationError(
                "La séparation doit dépasser le rayon stellaire."
            )


@dataclass(frozen=True)
class TidalDeformationModel:
    """
    Modèle paramétrique du champ de marée et de sa réponse.
    """

    parameters: TidalParameters

    def __post_init__(self) -> None:
        self.parameters.validate()

    @property
    def tidal_field_scale(self) -> float:
        """
        Amplitude caractéristique :

            E ~ M_companion / d³
        """
        p = self.parameters

        return p.companion_mass / p.separation**3

    @property
    def dimensionless_tidal_strength(self) -> float:
        """
        Intensité de marée sans dimension :

            epsilon_T = (M_companion/M_star) (R_star/d)^3

        La masse de l'étoile est nécessaire à cette quantité.
        Elle n'est donc pas définie dans ce modèle minimal.
        """

        raise NotImplementedError(
            "Ajouter la masse de l'étoile aux paramètres "
            "avant de calculer epsilon_T."
        )

    def tidal_tensor(
        self,
        direction: Array,
    ) -> Array:
        """
        Tenseur de Hessienne du potentiel newtonien :

            E_ij = M/d³ (delta_ij - 3 n_i n_j)

        direction :
            vecteur unitaire pointant de l'étoile vers le compagnon.
        """

        n = np.asarray(direction, dtype=float)

        if n.shape != (3,):
            raise TidalDeformationError(
                "La direction doit être un vecteur de dimension 3."
            )

        norm = np.linalg.norm(n)

        if not np.isfinite(norm) or norm == 0.0:
            raise TidalDeformationError(
                "Direction nulle ou non finie."
            )

        n = n / norm

        identity = np.eye(3)

        return self.tidal_field_scale * (
            identity - 3.0 * np.outer(n, n)
        )

    @property
    def induced_quadrupole_scale(self) -> float:
        """
        Échelle du quadrupôle induit :

            Q ~ -lambda E

        avec :
            lambda = (2/3) k2 R^5

        Convention de signe :
            le signe du tenseur quadrupolaire est fixé ici
            par la convention Q_ij = -lambda E_ij.

        La convention exacte doit être harmonisée avec les
        modules d'ondes gravitationnelles.
        """

        p = self.parameters

        deformability = (
            2.0 / 3.0
            * p.love_number_k2
            * p.stellar_radius**5
        )

        return deformability * self.tidal_field_scale

    def induced_quadrupole_tensor(
        self,
        direction: Array,
    ) -> Array:
        """
        Tenseur quadrupolaire induit dans l'approximation statique :

            Q_ij = -lambda E_ij
        """

        p = self.parameters

        deformability = (
            2.0 / 3.0
            * p.love_number_k2
            * p.stellar_radius**5
        )

        return -deformability * self.tidal_tensor(direction)

    def principal_tidal_eigenvalues(self) -> Array:
        """
        Valeurs propres du tenseur de marée ponctuel :

            (-2M/d³, M/d³, M/d³)
        """

        scale = self.tidal_field_scale

        return np.array(
            [-2.0 * scale, scale, scale],
            dtype=float,
        )

    def summary(self) -> dict[str, float]:
        return {
            "tidal_field_scale": self.tidal_field_scale,
            "love_number_k2": self.parameters.love_number_k2,
            "induced_quadrupole_scale": (
                self.induced_quadrupole_scale
            ),
            "stellar_radius": self.parameters.stellar_radius,
            "separation": self.parameters.separation,
        }


def tidal_field_from_point_mass(
    companion_mass: float,
    separation: float,
    direction: Array,
) -> Array:
    """
    Fonction indépendante pour le champ de marée d'une masse ponctuelle.
    """

    parameters = TidalParameters(
        companion_mass=companion_mass,
        separation=separation,
        stellar_radius=min(separation / 2.0, 1.0),
        love_number_k2=0.0,
    )

    model = TidalDeformationModel(parameters)

    return model.tidal_tensor(direction)


def self_test() -> None:
    """
    Tests algébriques du tenseur newtonien de marée.
    """

    parameters = TidalParameters(
        companion_mass=2.0,
        separation=10.0,
        stellar_radius=1.0,
        love_number_k2=0.1,
    )

    model = TidalDeformationModel(parameters)

    direction = np.array([1.0, 0.0, 0.0])

    tensor = model.tidal_tensor(direction)

    expected = np.diag([
        -2.0,
        1.0,
        1.0,
    ]) * (2.0 / 10.0**3)

    assert np.allclose(tensor, expected)

    assert np.isclose(
        np.trace(tensor),
        0.0,
        atol=1e-14,
    )

    eigenvalues = np.linalg.eigvalsh(tensor)

    expected_eigenvalues = np.array([
        -2.0,
        1.0,
        1.0,
    ]) * (2.0 / 10.0**3)

    assert np.allclose(
        eigenvalues,
        np.sort(expected_eigenvalues),
    )

    quadrupole = model.induced_quadrupole_tensor(direction)

    assert np.allclose(quadrupole, quadrupole.T)

    assert np.isclose(
        np.trace(quadrupole),
        0.0,
        atol=1e-14,
    )

    assert model.induced_quadrupole_scale >= 0.0

    print("tidal_deformation.py : tests algébriques élémentaires réussis.")


if __name__ == "__main__":
    self_test()
