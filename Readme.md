KERR-NEUTRON-OBSERVATORY

Modélisation numérique d’un système trou noir de Kerr–étoile à neutrons

Auteur : Xioranne Lessard
Projet de recherche : Axioms Base Labs
Licence : MIT

---

Présentation

"KERR-NEUTRON-OBSERVATORY" est un projet de physique computationnelle consacré à la modélisation numérique d’un système gravitationnel extrême associant un trou noir de Kerr en rotation et une étoile à neutrons.

Le projet explore les interactions entre géométrie relativiste, propagation des signaux, dynamique gravitationnelle et information quantique dans un espace-temps fortement courbé.

Son objectif est de construire un environnement numérique modulaire permettant d'étudier les phénomènes physiques associés à ces configurations, de simuler des trajectoires et des observables, et d'examiner les possibilités de reconstruction de l'information à partir des signaux reçus par des observateurs et des sondes.

Le projet s'inscrit dans une continuité de recherche consacrée aux géométries de Kerr, aux sondes quantiques et à l'étude de l'information en environnement gravitationnel extrême. Son architecture actuelle approfondit cette recherche en développant une modélisation organisée autour de l'espace-temps, de la propagation et des mesures physiques.

Axes scientifiques

1. Géométrie relativiste de Kerr

- Construction de la métrique de Kerr en coordonnées de Boyer–Lindquist.
- Étude des symboles de Christoffel et des dérivées covariantes.
- Calcul des invariants de courbure.
- Exploration des effets de la rotation et de l'entraînement des référentiels.
- Étude de métriques perturbées.

2. Système trou noir–étoile à neutrons

- Modélisation d'un environnement gravitationnel comprenant un trou noir et une étoile à neutrons.
- Exploration des effets de marée et des déformations gravitationnelles.
- Étude des configurations orbitales et des interactions entre les composantes du système.

3. Ondes gravitationnelles

- Développement de modules consacrés aux formes d'onde gravitationnelles.
- Exploration des signatures associées aux systèmes compacts.
- Étude des relations entre paramètres géométriques et observables.

4. Sondes quantiques et information

- Exploration de sondes quantiques et de canaux d'information.
- Étude de configurations de sondes intriquées.
- Analyse des effets potentiels de la géométrie gravitationnelle sur les mesures et les corrélations.
- Exploration de méthodes de reconstruction de l'information.

Les descriptions de ces axes représentent le programme de recherche. Elles ne signifient pas que tous les phénomènes quantiques ou toutes les propriétés d'intrication sont déjà implémentés ou validés numériquement.

5. Propagation des signaux et réflexion

- Construction de rayons lumineux.
- Intégration numérique de géodésiques nulles.
- Étude des trajectoires entrantes et sortantes.
- Modélisation d'une réflexion spéculaire locale.
- Mesure des fréquences dans différents référentiels.
- Calcul du décalage gravitationnel et cinématique.

La fréquence mesurée par un observateur est définie par :

[
\omega=-u^\mu k_\mu
]

où (u^\mu) représente sa quadrivitesse et (k^\mu) le quadrivecteur d'onde.

Le décalage spectral est étudié à partir du rapport :

[
1+z=\frac{\omega_{\mathrm{émission}}}
{\omega_{\mathrm{réception}}}
]

6. Reconstruction de l'information

L'un des objectifs centraux consiste à examiner comment l'information portée par un signal peut être transformée, distribuée ou reconstruite au cours de sa propagation dans une géométrie gravitationnelle extrême.

Cette approche relie les observables physiques, les trajectoires relativistes, les référentiels des observateurs et les structures informationnelles.

La reconstruction constitue un axe de recherche en développement, dont les méthodes et les limites doivent être établies par des validations numériques et physiques.

---

Architecture logicielle

Le projet utilise une architecture Python modulaire organisée autour du paquet "kno".

Module| Responsabilité
"kno.spacetime"| Métrique de Kerr, géométrie et courbure
"kno.propagation"| Propagation des géodésiques nulles
"kno.gravitational_waves"| Modélisation des formes d'onde
"kno.probes"| Représentation des sondes et observateurs
"kno.quantum"| Canaux et structures d'information quantique
"kno.experiments"| Expériences numériques et mesures

L'architecture évolue progressivement. Les modules et expériences ne possèdent pas tous le même degré de maturité ou de validation.

Technologies

- Python 3.14
- NumPy
- SciPy
- pytest

Installation

Cloner le dépôt :

git clone https://github.com/berryberryship-debug/KERR-NEUTRON-OBSERVATORY.git
cd KERR-NEUTRON-OBSERVATORY

Créer un environnement virtuel :

python -m venv .venv
source .venv/bin/activate

Installer les dépendances :

python -m pip install numpy scipy pytest

Configurer le chemin du paquet :

export PYTHONPATH=src

Tests

Exécuter les tests du dépôt principal :

PYTHONPATH=src python -m pytest tests -v

Les tests couvrent notamment :

- les propriétés de la géométrie de Kerr ;
- les symboles de Christoffel ;
- la construction des rayons lumineux ;
- la nullité des quadrivecteurs d'onde ;
- la conservation des quantités géodésiques ;
- les propriétés numériques des trajectoires.

La collecte des tests ne constitue pas, à elle seule, une validation de leur réussite.

État du développement

Le projet est en développement actif.

Les composants géométriques et certains outils de propagation disposent de tests numériques. D'autres fonctionnalités, notamment les expériences de réflexion, les mesures de signaux et les développements autour des sondes quantiques, nécessitent encore des vérifications et des validations spécifiques.

Les résultats numériques doivent être interprétés en fonction :

- des hypothèses physiques retenues ;
- des conditions initiales ;
- des référentiels des observateurs ;
- des tolérances numériques ;
- des invariants et des contrôles de convergence.

Une distinction est maintenue entre les fonctionnalités implémentées, les résultats effectivement testés et les hypothèses encore exploratoires.

Continuité de recherche

Ce dépôt prolonge un travail antérieur consacré aux sondes quantiques dans une géométrie de Kerr–Bohm.

La transition vers "KERR-NEUTRON-OBSERVATORY" élargit le cadre de modélisation afin d'étudier un environnement gravitationnel comprenant un trou noir en rotation, une étoile à neutrons, des observateurs, des sondes et des signaux propagés dans l'espace-temps courbe.

Cette évolution conserve la question fondamentale de la recherche : comment décrire, mesurer et reconstruire l'information lorsque les conditions géométriques et physiques de sa propagation deviennent extrêmes ?

Licence

Ce projet est distribué sous licence MIT. Voir le fichier "LICENSE".

Auteur

Xioranne Lessard
Axioms Base Labs

Recherche indépendante en géométrie relativiste, physique computationnelle, information quantique et phénoménologie de l'observation.
