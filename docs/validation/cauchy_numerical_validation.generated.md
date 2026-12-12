# KNO — Synthèse générée de la validation numérique Cauchy/Kerr

**Date des expériences :** 10 décembre 2026  
**Module de calcul :** 2.1.1  
**Configuration :** Kerr, M = 1, a = 0,5  
**Statut :** reproductibilité numérique exploratoire

---

## 1. Périmètre

Cette synthèse rassemble les résultats de six audits numériques :

1. Raffinement du maillage.
2. Représentabilité radiale.
3. Décomposition et conditionnement de l'opérateur.
4. Identité du courant.
5. Courant initial analytique.
6. Sensibilité à la frontière initiale.

L'équation radiale étudiée est :

\[
\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.
\]

L'amplitude est \(A=|\psi|\), et la transformation radiale considérée est :

\[
R_{\mathrm{amp}}=
\frac{A}{\sqrt{r^2+a^2}}.
\]

Les données sources sont conservées dans les rapports JSON et les fichiers CSV de chaque audit. Les CSV sont destinés au traitement automatisé.

## 2. Configuration de référence

| Paramètre | Valeur |
|---|---:|
| Masse Kerr M | 1 |
| Spin a | 0,5 |
| Fréquence omega | 0,8 |
| Nombre angulaire l | 1 |
| Nombre azimutal m | 1 |
| Masse modale mu | 0 |
| Intervalle r* | [-35, 10] |
| Tolérance relative | 1e-11 |
| Tolérance absolue | 1e-13 |
| Angle theta | pi/4 |
| Contribution angulaire facultative | Désactivée |

Les horizons sont :

\[
r_-=0.13397459621556135
\]

et

\[
r_+=1.8660254037844386.
\]

## 3. Raffinement du maillage

Cette campagne comporte trois résolutions, distinctes de celles de l'étude de représentabilité.

| Résolution | Q positif | Q négatif | Transitions | Dérive relative du wronskien |
|---:|---:|---:|---:|---:|
| 7 200 | 6 260 | 940 | 8 | 9,163608e-11 |
| 14 400 | 12 522 | 1 878 | 8 | 9,162658e-11 |
| 28 800 | 25 043 | 3 757 | 8 | 9,161558e-11 |

Les huit transitions sont retrouvées dans les trois calculs.

### 3.1 Déplacements des transitions

| Comparaison | Écart maximal en r* | Écart maximal en log10(epsilon) |
|---|---:|---:|
| 7 200 → 14 400 | 5,172545e-05 | 1,452101e-04 |
| 14 400 → 28 800 | 1,773682e-05 | 4,979299e-05 |

Les orientations des changements de signe restent identiques.

### 3.2 Profils normalisés

| Résolution | Écart maximal | Écart RMS |
|---:|---:|---:|
| 7 200 | 0 | 0 |
| 14 400 | 5,061426e-07 | 3,073136e-08 |
| 28 800 | 3,798599e-07 | 2,303257e-08 |

L'écart maximal ne diminue pas strictement à chaque raffinement. La convergence des profils ne doit donc pas être décrite comme monotone.

La coordonnée logarithmique z demeure strictement décroissante dans les trois calculs.

**Conclusion limitée :** les résultats soutiennent une stabilité numérique des transitions pour les résolutions testées. Ils ne valident pas indépendamment l'opérateur physique utilisé.

## 4. Représentabilité radiale

Cette seconde campagne comporte quatre résolutions :

| Résolution | Points non représentables | Proportion | Pas de plateau | Transitions |
|---:|---:|---:|---:|---:|
| 7 200 | 429 | 5,9583 % | 500 | 8 |
| 14 400 | 857 | 5,9514 % | 1 035 | 8 |
| 28 800 | 1 714 | 5,9514 % | 2 138 | 8 |
| 57 600 | 3 428 | 5,9514 % | 4 414 | 8 |

La coordonnée r atteint sa limite de représentabilité en float64 près de l'horizon interne, tandis que z demeure strictement décroissante.

Le calcul de Delta est préservé par la formulation utilisant les offsets :

\[
\Delta=-\epsilon_-\epsilon_+.
\]

### 4.1 Classification à 57 600 points

| Transition | Classification détaillée |
|---:|---|
| 1 à 5 | Avant la zone non représentable |
| 6 | Plateau de r avant la zone non représentable |
| 7 et 8 | Zone non représentable, sur plateau |

### 4.2 Incohérence du compteur agrégé

Le rapport indique `transitions_before_nonrepresentable_zone = 0`.

Les classifications individuelles indiquent pourtant cinq transitions avant la zone non représentable et une transition supplémentaire sur un plateau avant cette zone.

Cette anomalie doit rester visible dans l'interprétation. Les classifications individuelles sont conservées comme référence descriptive, sans réécriture des résultats historiques.

## 5. Conditionnement de l'opérateur radial

Le rapport de compensation des contributions \(T_1\) et \(T_2\) est :

\[
C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.
\]

Une valeur faible indique une compensation numérique importante.

La reconstruction de Q donne :

| Indicateur | Valeur |
|---|---:|
| Écart absolu maximal | 0 |
| Écart relatif maximal | 0 |

Le rapport distingue cinq transitions hors plateau et trois transitions sur plateau. Deux transitions touchent la zone non représentable.

Les valeurs de Q augmentent fortement près de l'horizon interne. Aux transitions 7 et 8, les contributions enregistrées atteignent des ordres de grandeur très élevés.

Cette situation impose une analyse du conditionnement, de la représentabilité et de la propagation des erreurs. Une reconstruction algébrique identique ne constitue pas une validation physique indépendante.

## 6. Identité et conservation du courant

Le courant radial est défini par :

\[
J=\operatorname{Im}(\psi^*\psi').
\]

Les mesures enregistrées sont :

| Mesure | Valeur |
|---|---:|
| Courant médian | -0,666025403783449 |
| Courant moyen | -0,6660254037820578 |
| Minimum | -0,6660254038268469 |
| Maximum | -0,6660254037234073 |
| Déviation relative maximale | 9,014917e-11 |
| Étendue relative | 1,553088e-10 |

La formulation directe de la dérivée seconde de l'amplitude est comparée à l'identité :

\[
A''=\frac{J^2}{A^3}-WA.
\]

La comparaison avec le courant local donne un écart absolu maximal de \(2,220446e-15\) sur \(A''\).

La comparaison avec le courant médian donne un écart absolu maximal de \(1,043361e-10\).

Le courant local reproduit donc la formulation directe avec une très grande précision numérique dans cette simulation. Le courant médian, utilisé comme constante, présente des écarts supérieurs.

Les trois formulations de Q retrouvent huit transitions chacune.

**Réserve de métadonnées :** le rapport historique de l'audit d'identité du courant indique `r_plateau = true` pour les huit transitions. Ce champ est erroné dans cette version du rapport, car le script d'origine ne comparait pas correctement les deux rayons adjacents. Les classifications correctes sont documentées séparément dans l'audit de l'opérateur et dans l'audit du courant initial.

## 7. Courant initial analytique

Le courant initial est défini à partir de la condition de phase du solveur :

\[
k_+=\omega-m\omega_{H+},
\qquad
J_0=-k_+.
\]

| Mesure | Valeur |
|---|---:|
| k+ | 0,6660254037844386 |
| Courant initial analytique | -0,6660254037844388 |
| Premier point intégré | -0,6660254037844388 |
| Courant médian intégré | -0,666025403783449 |
| Écart initial / premier point | 0 |
| Écart médiane / initial | 9,897638e-13 |
| Déviation relative maximale | 9,163525e-11 |

Les quatre formulations étudiées retrouvent huit transitions chacune.

Les cinq premières transitions sont hors plateau ; les transitions 6 à 8 sont sur plateau. Les transitions 7 et 8 touchent la zone non représentable.

La conservation du courant teste ici l'intégration d'une équation à potentiel réel et la cohérence de la condition initiale. Elle ne démontre pas la validité physique du potentiel radial.

## 8. Sensibilité à la frontière initiale

Trois positions initiales ont été comparées :

\[
r^*_{\mathrm{initial}}=-25,\;-35,\;-45.
\]

L'intervalle commun est :

\[
[-10,10].
\]

| Départ initial | Points | Transitions | Dérive relative maximale du courant |
|---:|---:|---:|---:|
| -25 | 44 801 | 8 | 1,091593e-10 |
| -35 | 57 601 | 8 | 9,163341e-11 |
| -45 | 70 401 | 8 | 9,674324e-11 |

Les profils sont comparés sur 25 601 points communs.

| Départ | Erreur relative médiane | Erreur relative p95 | RMS normalisé |
|---:|---:|---:|---:|
| -25 | 5,873589e-06 | 3,060321e-04 | 8,730286e-08 |
| -35 | 0 | 0 | 0 |
| -45 | 5,145633e-08 | 3,410728e-06 | 3,506891e-10 |

Le déplacement maximal des transitions entre les départs -35 et -45 est de l'ordre de \(9,3e-09\) en r*.

Les résultats documentent une faible sensibilité numérique au déplacement de la frontière initiale dans cette configuration. Ils ne démontrent pas une indépendance physique générale vis-à-vis de cette condition.

## 9. Synthèse des observations

Les six audits documentent :

1. La persistance de huit changements de signe dans les campagnes de raffinement étudiées.
2. La stabilité numérique des positions interpolées avec le raffinement.
3. La monotonie de la coordonnée logarithmique z.
4. La limite de représentabilité de r près de l'horizon interne.
5. La conservation numérique de Delta par les offsets.
6. Le conditionnement important de certaines contributions de l'opérateur.
7. La conservation du courant radial à une précision relative de l'ordre de 1e-10.
8. L'équivalence numérique de la formulation directe et de la formulation par courant local.
9. La cohérence entre le courant initial analytique et le premier point intégré.
10. Une faible sensibilité des transitions au déplacement de la frontière initiale de -35 à -45.

Ces éléments soutiennent une reproductibilité numérique exploratoire dans la configuration Kerr étudiée.

## 10. Limites scientifiques

La dérivation physique du potentiel W, la définition complète du champ, la transformation radiale et l'opérateur retenu nécessitent une validation indépendante.

La stabilité des transitions ne démontre pas leur signification physique.

Les transitions situées sur les plateaux de r et dans la zone non représentable doivent être distinguées. Leur stabilité en z et en r* ne suffit pas à valider la construction de Q.

Une formulation indépendante de l'opérateur directement en coordonnée logarithmique z reste à dériver et à comparer.

Une seule configuration de spin, de fréquence et de mode a été étudiée. Les huit transitions observées ne constituent pas une loi universelle démontrée.

## 11. Statut final

**Reproductibilité numérique exploratoire étayée pour une configuration Kerr de référence.**

Le dossier documente les comportements numériques du maillage, de la représentabilité radiale, de l'opérateur, du courant et des conditions initiales.

Il ne constitue ni une validation physique indépendante de Q, ni une loi asymptotique universelle, ni une validation TRL 4.

---

*Synthèse associée aux expériences numériques du 10 décembre 2026.*
