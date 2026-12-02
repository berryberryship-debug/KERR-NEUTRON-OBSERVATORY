
"""
memory_effect.py

Mémoire gravitationnelle ordinaire (ordinary / linear memory).

Le module calcule le changement permanent de la perturbation métrique
TT associé à une variation des états asymptotiques d'un ensemble
de particules ou d'éjecta.

Unités :
    G = c = 1
    Les distances et les énergies doivent être exprimées dans des
    unités géométriques cohérentes.

Périmètre :
    - mémoire ordinaire produite par des changements de mouvements
      asymptotiques de matière ;
    - projection transverse et sans trace (TT) ;
    - extraction des deux polarisations ;
    - comparaison entre états initial et final.

Hors périmètre :
    - mémoire non linéaire de Christodoulou ;
    - intégration du flux d'énergie des ondes gravitationnelles ;
    - dynamique hydrodynamique des éjecta ;
    - calcul de la trajectoire de la matière ;
    - propagation en espace-temps de Kerr ;
    - réponse instrumentale d'un détecteur.

Ce module ne constitue donc pas un modèle complet de mémoire
gravitationnelle pour une fusion d'étoiles à neutrons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class MemoryParticle:
    """
    État asymptotique d'une particule ou d'un élément de matière.

    Parameters
    ----------
    energy:
        Énergie totale E, dans les unités géométriques utilisées.

    velocity:
        Vecteur vitesse cartésien tridimensionnel.
        Sa norme doit être inférieure ou égale à 1.
    """

    energy: float
    velocity: tuple[float, float, float]

    def __post_init__(self) -> None:
        energy = float(self.energy)
        velocity = np.asarray(self.velocity, dtype=float)

        if not np.isfinite(energy) or energy <= 0.0:
            raise ValueError("energy doit être strictement positive.")

        if velocity.shape != (3,):
            raise ValueError(
                "velocity doit contenir exactement trois composantes."
            )

        if not np.all(np.isfinite(velocity)):
            raise ValueError("velocity contient une valeur non finie.")

        speed = float(np.linalg.norm(velocity))

        if speed > 1.0 + 1e-12:
            raise ValueError(
                "La norme de velocity ne peut pas dépasser c=1."
            )

        object.__setattr__(self, "energy", energy)
        object.__setattr__(
            self,
            "velocity",
            tuple(float(component) for component in velocity),
        )


@dataclass(frozen=True)
class MemoryResult:
    """
    Résultat du calcul de mémoire gravitationnelle ordinaire.

    memory_tensor:
        Tenseur Δh_ij transverse et sans trace.

    plus:
        Composante de polarisation h+.

    cross:
        Composante de polarisation hx.

    distance:
        Distance utilisée dans le calcul.
    """

    memory_tensor: Array
    plus: float
    cross: float
    distance: float


def _as_unit_vector(
    vector: Sequence[float],
    name: str,
) -> Array:
    """Valide et normalise un vecteur tridimensionnel."""

    array = np.asarray(vector, dtype=float)

    if array.shape != (3,):
        raise ValueError(f"{name} doit contenir trois composantes.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contient une valeur non finie.")

    norm = float(np.linalg.norm(array))

    if norm <= 0.0:
        raise ValueError(f"{name} ne peut pas être nul.")

    return array / norm


def transverse_projector(observer_direction: Sequence[float]) -> Array:
    """
    Construit le projecteur transverse :

        P_ij = δ_ij - n_i n_j

    où n est la direction unitaire d'observation.
    """

    n = _as_unit_vector(observer_direction, "observer_direction")

    return np.eye(3) - np.outer(n, n)


def transverse_traceless_projection(
    tensor: Array,
    observer_direction: Sequence[float],
) -> Array:
    """
    Applique la projection transverse et sans trace.

    Pour un tenseur symétrique S :

        S_ij^TT =
            (P_i^k P_j^l - 1/2 P_ij P^kl) S_kl

    La projection est effectuée dans l'espace tridimensionnel
    associé à la direction d'observation.
    """

    tensor = np.asarray(tensor, dtype=float)

    if tensor.shape != (3, 3):
        raise ValueError("tensor doit avoir la forme (3, 3).")

    if not np.all(np.isfinite(tensor)):
        raise ValueError("tensor contient une valeur non finie.")

    if not np.allclose(tensor, tensor.T, atol=1e-10):
        raise ValueError("tensor doit être symétrique.")

    projector = transverse_projector(observer_direction)

    projected = (
        projector @ tensor @ projector
        - 0.5 * projector * np.trace(projector @ tensor)
    )

    return 0.5 * (projected + projected.T)


def asymptotic_memory_source(
    particles: Iterable[MemoryParticle],
    observer_direction: Sequence[float],
) -> Array:
    """
    Calcule le tenseur source asymptotique avant projection TT.

    Contribution d'une particule :

        S_ij = E v_i v_j / (1 - n.v)

    La somme est effectuée sur les particules fournies.

    Attention :
        Une configuration avec une particule exactement colinéaire
        à la direction d'observation rend le dénominateur singulier.
    """

    n = _as_unit_vector(observer_direction, "observer_direction")

    source = np.zeros((3, 3), dtype=float)

    for particle in particles:
        if not isinstance(particle, MemoryParticle):
            raise TypeError(
                "Chaque élément doit être un MemoryParticle."
            )

        velocity = np.asarray(particle.velocity, dtype=float)

        denominator = 1.0 - float(np.dot(n, velocity))

        if denominator <= 1e-12:
            raise ValueError(
                "Configuration singulière : 1 - n.v est trop proche de zéro."
            )

        contribution = (
            particle.energy
            * np.outer(velocity, velocity)
            / denominator
        )

        source += contribution

    return source


def memory_tensor(
    initial_particles: Iterable[MemoryParticle],
    final_particles: Iterable[MemoryParticle],
    observer_direction: Sequence[float],
    distance: float,
) -> Array:
    """
    Calcule le changement permanent du tenseur de mémoire ordinaire.

    Δh_ij^TT = (4/D) [S_ij(final) - S_ij(initial)]^TT

    Les listes initiale et finale représentent les états
    asymptotiques avant et après le processus.
    """

    distance = float(distance)

    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("distance doit être strictement positive.")

    initial_source = asymptotic_memory_source(
        initial_particles,
        observer_direction,
    )

    final_source = asymptotic_memory_source(
        final_particles,
        observer_direction,
    )

    source_change = final_source - initial_source

    projected_change = transverse_traceless_projection(
        source_change,
        observer_direction,
    )

    return (4.0 / distance) * projected_change


def polarization_components(
    tensor: Array,
    observer_direction: Sequence[float],
    polarization_reference: Sequence[float] = (1.0, 0.0, 0.0),
) -> tuple[float, float]:
    """
    Extrait les polarisations h+ et hx.

    La direction de référence définit le premier vecteur de base
    transverse. Le second est construit par produit vectoriel.

    Les deux vecteurs de base sont orthonormaux et perpendiculaires
    à la direction d'observation.
    """

    tensor = np.asarray(tensor, dtype=float)

    if tensor.shape != (3, 3):
        raise ValueError("tensor doit avoir la forme (3, 3).")

    if not np.all(np.isfinite(tensor)):
        raise ValueError("tensor contient une valeur non finie.")

    if not np.allclose(tensor, tensor.T, atol=1e-10):
        raise ValueError("tensor doit être symétrique.")

    n = _as_unit_vector(observer_direction, "observer_direction")

    reference = np.asarray(polarization_reference, dtype=float)

    if reference.shape != (3,) or not np.all(np.isfinite(reference)):
        raise ValueError(
            "polarization_reference doit être un vecteur fini de dimension 3."
        )

    # Retrait de la composante parallèle à la direction d'observation.
    p = reference - np.dot(reference, n) * n

    p_norm = float(np.linalg.norm(p))

    if p_norm <= 1e-12:
        raise ValueError(
            "polarization_reference ne peut pas être parallèle "
            "à observer_direction."
        )

    p = p / p_norm
    q = np.cross(n, p)
    q = q / np.linalg.norm(q)

    plus_tensor = np.outer(p, p) - np.outer(q, q)

    cross_tensor = (
        np.outer(p, q) + np.outer(q, p)
    )

    h_plus = 0.5 * float(np.sum(plus_tensor * tensor))
    h_cross = 0.5 * float(np.sum(cross_tensor * tensor))

    return h_plus, h_cross


def evaluate_memory(
    initial_particles: Iterable[MemoryParticle],
    final_particles: Iterable[MemoryParticle],
    observer_direction: Sequence[float],
    distance: float,
    polarization_reference: Sequence[float] = (1.0, 0.0, 0.0),
) -> MemoryResult:
    """
    Calcule le tenseur de mémoire et ses deux polarisations.
    """

    tensor = memory_tensor(
        initial_particles=initial_particles,
        final_particles=final_particles,
        observer_direction=observer_direction,
        distance=distance,
    )

    plus, cross = polarization_components(
        tensor=tensor,
        observer_direction=observer_direction,
        polarization_reference=polarization_reference,
    )

    return MemoryResult(
        memory_tensor=tensor,
        plus=plus,
        cross=cross,
        distance=float(distance),
    )


def self_test() -> None:
    """
    Tests analytiques élémentaires.

    Ces tests vérifient :
        - la normalisation du projecteur ;
        - la symétrie du tenseur TT ;
        - sa transversalité ;
        - son absence de trace ;
        - l'annulation de la mémoire pour un état inchangé ;
        - la décroissance en 1/D.

    Ils ne constituent pas une validation astrophysique complète.
    """

    observer = np.array([0.0, 0.0, 1.0])

    # Test du projecteur transverse.
    projector = transverse_projector(observer)

    assert np.allclose(
        projector @ observer,
        np.zeros(3),
        atol=1e-12,
    )

    # Particule initialement immobile, puis en mouvement transverse.
    initial = [
        MemoryParticle(
            energy=1.0,
            velocity=(0.0, 0.0, 0.0),
        )
    ]

    final = [
        MemoryParticle(
            energy=1.0,
            velocity=(0.2, 0.0, 0.0),
        )
    ]

    result = evaluate_memory(
        initial_particles=initial,
        final_particles=final,
        observer_direction=observer,
        distance=100.0,
    )

    tensor = result.memory_tensor

    # Symétrie.
    assert np.allclose(tensor, tensor.T, atol=1e-12)

    # Transversalité.
    assert np.allclose(
        tensor @ observer,
        np.zeros(3),
        atol=1e-12,
    )

    # Absence de trace.
    assert abs(float(np.trace(tensor))) < 1e-12

    # La composante croisée est nulle pour cette configuration.
    assert abs(result.cross) < 1e-12

    # Une configuration identique avant et après donne Δh = 0.
    unchanged = evaluate_memory(
        initial_particles=final,
        final_particles=final,
        observer_direction=observer,
        distance=100.0,
    )

    assert np.allclose(
        unchanged.memory_tensor,
        np.zeros((3, 3)),
        atol=1e-12,
    )

    # La mémoire doit varier comme 1/D.
    farther = evaluate_memory(
        initial_particles=initial,
        final_particles=final,
        observer_direction=observer,
        distance=200.0,
    )

    assert np.allclose(
        farther.memory_tensor,
        0.5 * tensor,
        atol=1e-12,
    )

    # Une vitesse supérieure à c doit être rejetée.
    try:
        MemoryParticle(
            energy=1.0,
            velocity=(1.1, 0.0, 0.0),
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Une vitesse supérieure à c aurait dû être rejetée."
        )


if __name__ == "__main__":
    self_test()
    print("memory_effect.py : self-test terminé.")
