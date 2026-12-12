# KNO — Validation numérique exploratoire du profil de Cauchy en géométrie de Kerr

**Date des expériences :** 10 décembre 2026  
**Configuration :** Kerr, M = 1, a = 0,5  
**Module de calcul :** 2.1.1  
**Statut :** reproductibilité numérique exploratoire

---

## 1. Objet de l'étude

Ce dossier rassemble six audits numériques portant sur le calcul d'un profil Q associé à une solution radiale dans la géométrie de Kerr.

L'équation différentielle étudiée est :

\[
\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.
\]

L'amplitude radiale est définie par :

\[
A=|\psi|.
\]

La transformation géométrique utilisée dans la construction étudiée est :

\[
R_{\mathrm{amp}}=
\frac{|\psi|}{\sqrt{r^2+a^2}}.
\]

L'objectif de cette campagne est d'examiner :

- la convergence numérique des transitions de Q ;
- la représentabilité de la coordonnée radiale ;
- le conditionnement des contributions de l'opérateur ;
- la conservation du courant radial ;
- l'équivalence numérique de deux formulations de la dérivée seconde de l'amplitude ;
- la sensibilité aux conditions initiales.

Cette campagne ne constitue pas une validation physique indépendante de Q.

## 2. Configuration numérique

| Paramètre | Valeur |
|---|---:|
| Masse Kerr M | 1 |
| Spin a | 0,5 |
| Spin réduit a/M | 0,5 |
| Fréquence omega | 0,8 |
| Nombre angulaire l | 1 |
| Nombre azimutal m | 1 |
| Masse modale mu | 0 |
| Intervalle radial r* | [-35, 10] |
| Tolérance relative | 1e-11 |
| Tolérance absolue | 1e-13 |
| Angle theta | pi/4 |
| Contribution angulaire facultative | Désactivée |

Pour la représentabilité radiale, les calculs sont également examinés à 57 600 points.

L'horizon interne de référence est :

\[
r_-=1-\sqrt{1-a^2}
=0.13397459621556135.
\]

L'horizon externe est :

\[
r_+=1+\sqrt{1-a^2}
=1.8660254037844386.
\]

## 3. Organisation des audits

Les six audits sont :

1. `audit_cauchy_grid_refinement.py`
2. `audit_cauchy_representability_refinement.py`
3. `audit_cauchy_operator_terms.py`
4. `audit_cauchy_current_identity.py`
5. `audit_cauchy_initial_current.py`
6. `audit_cauchy_initial_boundary.py`

Les résultats sont conservés séparément sous :

`experiments/cauchy_validation/results/2026-12-10/`

Les rapports JSON constituent les résultats structurés. Les fichiers CSV sont conservés comme données de traçabilité et sont destinés au traitement automatisé.

## 4. Raffinement du maillage

Cette première campagne contient trois résolutions :

| Résolution | Transitions | Dérive relative du wronskien |
|---:|---:|---:|
| 7 200 | 8 | 9,163608e-11 |
| 14 400 | 8 | 9,162658e-11 |
| 28 800 | 8 | 9,161558e-11 |

Les huit transitions sont retrouvées à chacune des trois résolutions.

### 4.1 Déplacements entre résolutions

| Comparaison | Déplacement maximal en r* | Écart maximal en log10(epsilon) |
|---|---:|---:|
| 7 200 → 14 400 | 5,172545e-05 | 1,452101e-04 |
| 14 400 → 28 800 | 1,773682e-05 | 4,979299e-05 |

Les orientations des huit changements de signe sont conservées.

### 4.2 Profils normalisés

| Résolution | Écart maximal au profil 7 200 | Écart RMS |
|---:|---:|---:|
| 7 200 | 0 | 0 |
| 14 400 | 5,061426e-07 | 3,073136e-08 |
| 28 800 | 3,798599e-07 | 2,303257e-08 |

La différence maximale n'est pas strictement monotone entre les trois résolutions.

La coordonnée logarithmique z demeure strictement décroissante dans les trois calculs.

**Interprétation :** les résultats documentent une stabilité numérique des transitions avec le raffinement du maillage. Ils ne démontrent pas la validité physique de l'opérateur qui produit Q.

## 5. Représentabilité radiale

Cette campagne est distincte du raffinement du maillage. Elle contient quatre résolutions :

| Résolution | Points non représentables | Proportion | Pas de plateau | Transitions |
|---:|---:|---:|---:|---:|
| 7 200 | 429 | 5,9583 % | 500 | 8 |
| 14 400 | 857 | 5,9514 % | 1 035 | 8 |
| 28 800 | 1 714 | 5,9514 % | 2 138 | 8 |
| 57 600 | 3 428 | 5,9514 % | 4 414 | 8 |

La coordonnée radiale r atteint une limite de représentabilité en float64, alors que la coordonnée logarithmique z demeure strictement décroissante.

La reconstruction de Delta doit conserver les offsets :

\[
\Delta=-\epsilon_-\epsilon_+.
\]

Cette formulation permet de conserver une information numérique qui disparaît lorsque la différence est calculée uniquement à partir des valeurs radiales arrondies.

### 5.1 Classification des transitions à 57 600 points

| Transition | Classification |
|---:|---|
| 1 | Avant la zone non représentable |
| 2 | Avant la zone non représentable |
| 3 | Avant la zone non représentable |
| 4 | Avant la zone non représentable |
| 5 | Avant la zone non représentable |
| 6 | Plateau de r avant la zone non représentable |
| 7 | Zone non représentable |
| 8 | Zone non représentable |

Les transitions doivent donc être interprétées selon deux propriétés distinctes :

- égalité de deux rayons adjacents, caractérisant un plateau ;
- perte de représentabilité distincte de r à l'horizon interne.

Un plateau peut apparaître avant la zone explicitement classée comme non représentable.

### 5.2 Anomalie du compteur agrégé

Le rapport historique contient le champ :

`transitions_before_nonrepresentable_zone`

Ce champ indique zéro, alors que les classifications détaillées placent cinq transitions avant la zone non représentable et une transition sur un plateau radial avant cette zone.

Les classifications individuelles sont donc prioritaires pour interpréter la position des transitions.

Le rapport historique est conservé sans modification.

## 6. Conditionnement de l'opérateur radial

L'audit examine la décomposition des contributions de l'opérateur aux deux extrémités des huit intervalles de transition.

Le rapport de compensation est défini par :

\[
C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.
\]

Une valeur faible indique une forte compensation numérique entre les contributions.

La reconstruction de Q présente les écarts suivants :

| Indicateur | Valeur |
|---|---:|
| Écart absolu maximal | 0 |
| Écart relatif maximal | 0 |

Cette égalité confirme la reproduction du calcul enregistré par la formulation de reconstruction employée dans l'audit.

Elle ne constitue pas une vérification indépendante de la validité mathématique ou physique de l'opérateur.

### 6.1 Comportement près de l'horizon interne

Les valeurs des contributions augmentent considérablement aux transitions les plus proches de la limite de représentabilité.

À titre d'exemple, le rapport enregistre :

- transition 6 : valeurs de Q de l'ordre de 1e11 ;
- transition 7 : valeurs de Q de l'ordre de 1e15 ;
- transition 8 : valeurs de Q de l'ordre de 1e19 à 1e20.

Cette croissance doit être examinée en relation avec le facteur géométrique de l'opérateur, la représentabilité de r et les contributions différentielles utilisées.

La concordance de reconstruction ne suffit pas à établir que ces grandes valeurs correspondent à une propriété physique réelle.

## 7. Identité et conservation du courant

Le courant radial considéré est :

\[
J=\operatorname{Im}(\psi^*\psi').
\]

Les résultats enregistrés sont :

| Mesure | Valeur |
|---|---:|
| Courant médian | -0,666025403783449 |
| Courant moyen | -0,6660254037820578 |
| Courant minimal | -0,6660254038268469 |
| Courant maximal | -0,6660254037234073 |
| Déviation relative maximale | 9,014917e-11 |
| Étendue relative | 1,553088e-10 |

Le courant est donc numériquement conservé à une précision relative de l'ordre de 1e-10 dans cette simulation.

### 7.1 Deux formulations de la dérivée seconde de l'amplitude

La formulation directe est :

\[
A''=
\frac{|\psi'|^2-WA^2-(A')^2}{A}.
\]

L'identité issue du courant conservé est :

\[
A''=\frac{J^2}{A^3}-WA.
\]

Pour une solution exacte de :

\[
\psi''+W\psi=0
\]

avec W réel, ces deux expressions sont mathématiquement équivalentes.

L'audit distingue le courant local, calculé à chaque point, du courant médian, utilisé comme valeur constante de comparaison.

### 7.2 Résultats de comparaison

| Indicateur | Courant local | Courant médian |
|---|---:|---:|
| Écart absolu maximal sur A'' | 2,220446e-15 | 1,043361e-10 |
| Écart RMS sur A'' | 2,429844e-16 | 1,660512e-11 |
| Erreur relative médiane sur A'' | 6,991582e-12 | 2,603072e-07 |
| Erreur relative maximale sur Q | 6,021689e-07 | 1,272797e-02 |

La formulation par courant local reproduit la formulation directe à une très grande précision numérique.

Le courant médian constitue une approximation constante et présente des écarts plus importants.

Les trois profils examinés retrouvent huit transitions chacun.

### 7.3 Limite d'interprétation

L'équivalence numérique de deux formulations ne valide pas indépendamment la définition du potentiel W, la transformation radiale ou la signification physique du profil Q.

## 8. Courant initial analytique

Le courant initial provient de la condition de phase imposée au solveur.

Le nombre d'onde initial est :

\[
k_+=\omega-m\omega_{H+}.
\]

Le courant analytique est :

\[
J_0=-k_+.
\]

Les résultats enregistrés sont :

| Mesure | Valeur |
|---|---:|
| k+ | 0,6660254037844386 |
| Courant initial analytique | -0,6660254037844388 |
| Premier point intégré | -0,6660254037844388 |
| Courant médian intégré | -0,666025403783449 |
| Écart initial / premier point | 0 |
| Écart médiane / initial | 9,897638e-13 |
| Déviation relative maximale | 9,163525e-11 |

Les quatre formulations examinées retrouvent huit transitions.

Les cinq premières transitions sont hors plateau ; les trois dernières sont sur plateau, dont deux touchent la zone non représentable.

**Interprétation :** le résultat confirme la cohérence numérique entre la condition initiale analytique et le courant intégré dans cette configuration. La conservation du courant ne constitue pas, à elle seule, une validation physique du potentiel radial.

## 9. Sensibilité à la frontière initiale

L'audit compare trois positions finies où la condition asymptotique entrante est imposée :

\[
r^*_{\mathrm{initial}}=-25,\;-35,\;-45.
\]

Les profils sont comparés sur l'intervalle commun :

\[
r^*\in[-10,10].
\]

La référence est le calcul initialisé à -35.

### 9.1 Caractéristiques des simulations

| Départ initial | Points | Dérive relative maximale du courant |
|---:|---:|---:|
| -25 | 44 801 | 1,091593e-10 |
| -35 | 57 601 | 9,163341e-11 |
| -45 | 70 401 | 9,674324e-11 |

Les trois simulations retrouvent huit transitions.

### 9.2 Comparaison des profils

| Départ | Écart relatif médian | Écart relatif p95 | RMS normalisé |
|---:|---:|---:|---:|
| -25 | 5,873589e-06 | 3,060321e-04 | 8,730286e-08 |
| -35 | 0 | 0 | 0 |
| -45 | 5,145633e-08 | 3,410728e-06 | 3,506891e-10 |

L'écart relatif maximal atteint 7,334908e-02 pour le départ -25, contre 5,245849e-04 pour le départ -45.

Les positions des transitions sont comparées individuellement dans le rapport JSON.

Le déplacement maximal en r* entre les départs -35 et -45 est de l'ordre de 9,3e-09.

**Interprétation :** les résultats indiquent une faible sensibilité numérique au déplacement de la frontière initiale de -35 à -45, sur l'intervalle commun étudié. Ils ne démontrent pas l'indépendance physique de la solution vis-à-vis de la condition asymptotique.

## 10. Conclusions numériques

Pour la configuration Kerr de référence étudiée, les six audits documentent les éléments suivants :

1. Les huit changements de signe sont retrouvés dans les trois résolutions du raffinement de maillage.
2. Les positions interpolées présentent des déplacements décroissants entre les deux raffinements successifs examinés.
3. Le profil normalisé reste proche du profil de référence, sans convergence strictement monotone de tous les indicateurs.
4. La coordonnée logarithmique z demeure strictement décroissante dans les calculs examinés.
5. La coordonnée radiale r atteint une limite de représentabilité identifiable près de l'horizon interne.
6. Le calcul de Delta par offsets préserve une information numérique qui disparaît dans le calcul direct à partir de r.
7. Le courant radial est conservé numériquement avec une dérive relative de l'ordre de 1e-10.
8. La formulation locale par courant reproduit la dérivée seconde directe avec une très grande précision.
9. Les huit transitions persistent avec le courant initial analytique.
10. Les résultats deviennent moins sensibles au déplacement de la frontière initiale de -35 à -45.

Ces résultats constituent des éléments de reproductibilité numérique pour une configuration déterminée.

## 11. Limites scientifiques

Plusieurs questions restent ouvertes.

### 11.1 Validité physique du potentiel

La dérivation physique de W, la définition complète du champ, la transformation radiale et l'opérateur retenu nécessitent une validation indépendante.

### 11.2 Conditionnement près de l'horizon interne

La croissance des contributions de l'opérateur nécessite une étude plus approfondie du conditionnement numérique et de la propagation des erreurs.

### 11.3 Représentabilité

Les transitions 7 et 8 se situent dans la région où r n'est plus représentable distinctement en float64.

Leur stabilité en z et en r* ne suffit pas à démontrer une propriété physique de Q.

### 11.4 Formulation en coordonnée logarithmique

Une formulation indépendante de l'opérateur directement en coordonnée logarithmique z reste à dériver et à comparer au calcul actuel.

### 11.5 Généralisation

Une seule configuration de spin, fréquence et mode a été étudiée.

Les huit transitions observées ne constituent donc pas une loi universelle démontrée.

## 12. Anomalies de métadonnées

Deux anomalies historiques sont identifiées.

**Première anomalie :** le compteur `transitions_before_nonrepresentable_zone` du rapport agrégé de représentabilité est incohérent avec les classifications individuelles.

**Deuxième anomalie :** le champ `r_plateau` d'une première version de l'audit d'identité du courant ne vérifiait pas correctement l'égalité entre les deux rayons adjacents.

Les corrections des scripts d'audit doivent être distinguées des résultats historiques déjà enregistrés.

Les rapports historiques sont conservés sans modification afin de préserver la traçabilité.

## 13. Statut final

**Reproductibilité numérique exploratoire étayée pour une configuration Kerr de référence.**

Les audits documentent le raffinement du maillage, la représentabilité radiale, le conditionnement de l'opérateur, l'identité du courant et la sensibilité aux conditions initiales.

La validité physique indépendante de Q, la formulation de l'opérateur près de l'horizon interne et la généralisation à d'autres configurations restent à établir.

Ce dossier ne constitue ni une validation physique de Q, ni une loi asymptotique universelle, ni une validation TRL 4.

---

*Document de synthèse scientifique KNO — expériences du 10 décembre 2026.*
