# KNO — Validation numérique exploratoire du profil de Cauchy en géométrie de Kerr

**Date des expériences :** 10 décembre 2026  
**Module de calcul :** `integrate_modes.py` — version 2.1.1  
**Statut :** reproductibilité numérique exploratoire  
**Configuration :** Kerr, M = 1, a = 0,5

---

## 1. Objet

Ce dossier rassemble six audits numériques portant sur la résolution de l'équation radiale :

\[
\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.
\]

Les expériences étudient la stabilité de huit changements de signe du profil construit :

\[
\frac{Q}{m^2}
=
-\left(\frac{\hbar}{m}\right)^2
\frac{\Box R_{\mathrm{amp}}}{R_{\mathrm{amp}}}
\]

avec la transformation d'amplitude :

\[
R_{\mathrm{amp}}
=
\frac{|\psi|}{\sqrt{r^2+a^2}}.
\]

Les audits portent sur la résolution spatiale, la représentabilité du rayon en `float64`, le conditionnement de l'opérateur radial, la conservation du courant et la sensibilité à la position de la frontière initiale.

**Ce dossier ne constitue pas une validation physique de la construction de Q.**

---

## 2. Configuration de référence

| Paramètre | Valeur |
|---|---:|
| Masse Kerr M | 1 |
| Paramètre de spin a | 0,5 |
| Spin réduit a/M | 0,5 |
| Fréquence omega | 0,8 |
| Nombre angulaire l | 1 |
| Nombre azimutal m | 1 |
| Masse modale mu | 0 |
| Angle theta | pi/4 |
| hbar/m | 1 |
| Intervalle r* de référence | [-35, 10] |
| Tolérance relative DOP853 | 1e-11 |
| Tolérance absolue DOP853 | 1e-13 |

La contribution angulaire facultative de l'opérateur est désactivée.

La grille r* progresse de façon strictement croissante, depuis la proximité de l'horizon externe vers la proximité de l'horizon interne.

La condition initiale est :

\[
\psi(r^*_{\min})=e^{-ik_+r^*_{\min}},
\qquad
\psi'(r^*_{\min})=-ik_+\psi(r^*_{\min})
\]

où :

\[
k_+=\omega-m\Omega_{H+}.
\]

---

## 3. Organisation des fichiers

### Scripts d'audit

Répertoire :

`experiments/cauchy_validation/audits/`

Les six scripts sont :

1. `audit_cauchy_grid_refinement.py`
2. `audit_cauchy_representability_refinement.py`
3. `audit_cauchy_operator_terms.py`
4. `audit_cauchy_current_identity.py`
5. `audit_cauchy_initial_current.py`
6. `audit_cauchy_initial_boundary.py`

### Résultats

Répertoire :

`experiments/cauchy_validation/results/2026-12-10/`

| Dossier | Rapport JSON | Données CSV |
|---|---|---|
| grid_refinement | grid_refinement_report.json | grid_refinement_transitions.csv |
| representability | representability_refinement_report.json | representability_transitions.csv |
| operator_terms | operator_terms_report.json | operator_terms_endpoints.csv |
| current_identity | current_identity_report.json | current_identity_transitions.csv |
| initial_current | initial_current_report.json | initial_current_transitions.csv |
| initial_boundary | initial_boundary_report.json | initial_boundary_transitions.csv |

Les fichiers CSV sont des données brutes destinées au traitement informatique. Les conclusions destinées à la lecture humaine sont consignées dans ce document.

---

## 4. Raffinement de la résolution spatiale

Deux campagnes complémentaires ont été réalisées. Elles doivent être distinguées, car elles correspondent à deux audits différents.

### 4.1 Audit de raffinement de grille

Trois résolutions ont été examinées dans `grid_refinement_report.json` :

| Résolution | Transitions détectées |
|---:|---:|
| 7 200 | 8 |
| 14 400 | 8 |
| 28 800 | 8 |

Les huit transitions conservent leur alternance :

\[
+\rightarrow-,
-\rightarrow+,
+\rightarrow-,
-\rightarrow+,
+\rightarrow-,
-\rightarrow+,
+\rightarrow-,
-\rightarrow+.
\]

### Déplacement des positions interpolées

| Comparaison | Déplacement maximal en log10(epsilon-) | Déplacement maximal en r* |
|---|---:|---:|
| 7 200 vers 14 400 | 1,4521e-4 | 5,1725e-5 |
| 14 400 vers 28 800 | 4,9793e-5 | 1,7737e-5 |

Les déplacements maximaux des positions interpolées diminuent entre ces deux raffinements.

Concernant les profils normalisés, les écarts par rapport au profil de référence à 7 200 points sont :

| Résolution | Écart maximal | Écart RMS |
|---:|---:|---:|
| 7 200 | 0 | 0 |
| 14 400 | 5,0614e-7 | 3,0731e-8 |
| 28 800 | 3,7986e-7 | 2,3033e-8 |

L'écart du profil normalisé n'est pas strictement monotone entre les résolutions étudiées.

### 4.2 Audit de représentabilité et raffinement complémentaire

Un second audit, enregistré dans `representability_refinement_report.json`, examine quatre résolutions :

| Résolution | Transitions détectées |
|---:|---:|
| 7 200 | 8 |
| 14 400 | 8 |
| 28 800 | 8 |
| 57 600 | 8 |

Les huit transitions sont conservées aux quatre résolutions.

Entre 28 800 et 57 600 points, le déplacement maximal des positions interpolées est :

- 8,7154e-6 en log10(epsilon-) ;
- 3,1468e-6 en r*.

À 57 600 points, par rapport au profil normalisé de référence à 7 200 points :

- Écart maximal : environ 2,20e-7.
- Écart RMS : environ 1,33e-8.

**Conclusion :** les huit changements de signe sont retrouvés dans les deux campagnes. Les déplacements interpolés diminuent au fil des raffinements examinés. Ces résultats soutiennent une convergence numérique observée sur les maillages étudiés. Les positions restent des estimations interpolées et ne constituent pas des racines exactes certifiées.

---

## 5. Représentabilité de la coordonnée radiale

La variable logarithmique utilisée pour l'inversion est :

\[
z=\ln\left(\frac{r-r_-}{r_+-r}\right).
\]

L'inversion conserve les distances aux horizons sous forme logarithmique :

\[
\log(\epsilon_-),\qquad \log(\epsilon_+).
\]

La reconstruction de r peut toutefois perdre sa résolution lorsque l'addition de epsilon à l'horizon interne est arrondie à la valeur de r_- en `float64`.

### Points non représentables

| Résolution | Points non représentables | Proportion |
|---:|---:|---:|
| 7 200 | 429 | 5,958 % |
| 14 400 | 857 | 5,951 % |
| 28 800 | 1 714 | 5,951 % |
| 57 600 | 3 428 | 5,951 % |

La proportion demeure pratiquement constante lorsque la résolution augmente.

À 57 600 points :

- 4 414 pas consécutifs de plateau de r ;
- 138 segments de plateau ;
- 4 552 points impliqués dans les plateaux ;
- plus long plateau : 3 428 points.

La monotonie stricte de z reste conservée.

### Classification des huit transitions

| Transitions | Classification |
|---|---|
| 1 à 5 | Sans plateau de r et avant la zone non représentable |
| 6 | Sur plateau de r, mais avant la zone non représentable |
| 7 et 8 | Sur plateau et dans la zone non représentable |

La transition 6 montre qu'un plateau de r n'implique pas automatiquement que r soit égal à r_-.

### Préservation de Delta

Le calcul utilise :

\[
\boxed{\Delta=-\epsilon_-\epsilon_+}
\]

Cette formulation préserve l'information des offsets qui disparaît lors de la reconstruction de Delta depuis le rayon arrondi.

Aux transitions 7 et 8, la reconstruction de Delta depuis r donne zéro, alors que le calcul depuis les offsets conserve respectivement des valeurs proches de :

- -1,95e-19 ;
- -3,10e-24.

**Conséquence :** les offsets doivent être conservés dans les calculs proches de l'horizon interne.

### Anomalie agrégée du rapport

Le compteur `transitions_before_nonrepresentable_zone` du rapport de représentabilité affiche zéro, alors que les détails individuels montrent cinq transitions sans plateau avant cette zone, plus une transition sur plateau mais avant cette zone.

Les classifications détaillées constituent notre référence provisoire. Le compteur agrégé doit être corrigé avant toute utilisation automatisée.

---

## 6. Décomposition et conditionnement de l'opérateur radial

La fonction étudiée utilise :

\[
\frac{d}{dr}\left(\Delta\frac{dR}{dr}\right)
=
\frac{(r^2+a^2)^2}{\Delta}
\frac{d^2R}{dr^{*2}}
+
2r\frac{dR}{dr^*}.
\]

Les deux contributions sont désignées par :

\[
T_1=
\frac{(r^2+a^2)^2}{\Delta}
\frac{d^2R}{dr^{*2}},
\qquad
T_2=2r\frac{dR}{dr^*}.
\]

Le rapport de compensation est :

\[
C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.
\]

Une valeur faible signale une forte compensation entre les termes.

Aux deux premières transitions, le rapport de compensation de l'opérateur descend autour de 1e-4 à 1e-3.

Exemple à la transition 1 :

\[
T_1\simeq-0,4553,
\qquad
T_2\simeq+0,4551.
\]

La somme est beaucoup plus petite que les contributions individuelles.

La dérivée seconde de l'amplitude contient également une combinaison susceptible de forte compensation :

\[
A''=
\frac{
|\psi'|^2-W|\psi|^2-(A')^2
}{A}.
\]

Certains rapports de compensation mesurés aux transitions 4 et 6 sont inférieurs à 1e-4.

### Reproduction du calcul de Q

L'audit a reproduit le calcul de `compute_conformal_factor_profile`.

Écart absolu maximal entre le profil de référence et sa reproduction :

\[
0.
\]

Cela confirme que la décomposition reprend exactement les opérations de la fonction actuelle. Ce n'est pas une validation indépendante de la formule physique.

**Conclusion :** la position des changements de signe peut rester stable alors que les amplitudes de Q sont sensibles aux compensations numériques. Il faut distinguer la stabilité des positions de celle des valeurs de Q.

---

## 7. Conservation du courant radial

Pour :

\[
\psi''+W\psi=0
\]

avec W réel, le courant :

\[
J=\operatorname{Im}(\psi^*\psi')
\]

est constant pour une solution exacte.

À partir de la condition initiale :

\[
\psi_0=e^{-ik_+r^*_{\min}},
\qquad
\psi'_0=-ik_+\psi_0,
\]

on obtient :

\[
\boxed{J_0=-k_+}.
\]

Pour la configuration de référence :

\[
J_0=-0,6660254037844388.
\]

### Courant mesuré

| Mesure | Valeur |
|---|---:|
| Courant initial analytique | -0,6660254037844388 |
| Premier point intégré | -0,6660254037844388 |
| Médiane intégrée | -0,666025403783449 |
| Moyenne intégrée | -0,666025403782058 |

Déviation relative maximale du courant par rapport à sa valeur initiale :

\[
9,16\times10^{-11}.
\]

La conservation numérique du courant est donc très bonne pour cette configuration.

### Identité alternative de la dérivée seconde

En écrivant :

\[
\psi=Ae^{i\phi},
\]

on obtient :

\[
\boxed{A''=\frac{J^2}{A^3}-WA}.
\]

Trois formulations ont été comparées : courant local, courant médian et courant initial analytique.

Les huit changements de signe sont conservés dans chacune des formulations.

Avec le courant initial analytique, le déplacement maximal des positions par rapport à la référence est d'environ :

- 8,06e-11 en log10(epsilon-) ;
- 2,87e-11 en r*.

Avec le courant local, l'écart relatif maximal de Q par rapport au profil de référence est de 6,02e-7.

**Limite méthodologique :** la formulation avec courant local est une identité algébrique appliquée aux mêmes données de solution. La formulation avec courant initial fournit un contrôle supplémentaire de l'invariant, mais toutes ces formulations partagent le même potentiel W et le même solveur.

---

## 8. Sensibilité à la frontière initiale

La position finie de la condition initiale a été modifiée :

\[
r^*_{\min}=-25,\quad -35,\quad -45.
\]

Le pas de grille est conservé :

\[
\Delta r^*=0,00078125.
\]

Les comparaisons de profils utilisent l'intervalle commun [-10, 10].

### Résultats

| Départ | Points | Transitions |
|---:|---:|---:|
| -25 | 44 801 | 8 |
| -35 | 57 601 | 8 |
| -45 | 70 401 | 8 |

Les huit changements de signe sont conservés dans les trois expériences.

### Déplacements maximaux

| Comparaison | log10(epsilon-) | r* |
|---|---:|---:|
| -25 vers -35 | 1,147e-6 | 1,587e-6 |
| -35 vers -45 | 1,122e-8 | 9,282e-9 |

Les déplacements diminuent d'environ deux ordres de grandeur entre les deux comparaisons.

### Écarts de profils

Entre les départs -35 et -45 :

- Écart relatif médian : 5,15e-8.
- Écart relatif au 95e percentile : 3,41e-6.
- RMS normalisé : 3,51e-10.

**Conclusion :** les résultats deviennent très peu sensibles au déplacement de la frontière initiale entre -35 et -45. Cela soutient leur reproductibilité numérique, sans démontrer que la condition asymptotique imposée à une frontière finie est une solution entrante pure exacte.

---

## 9. Conclusions numériques

Pour la configuration Kerr de référence :

1. Huit changements de signe de Q sont retrouvés dans les campagnes de raffinement et de représentabilité.
2. Trois résolutions sont documentées dans l'audit de raffinement de grille et quatre dans l'audit de représentabilité.
3. Les positions interpolées présentent des déplacements décroissants lors des raffinements examinés.
4. La coordonnée logarithmique z demeure strictement monotone.
5. La représentabilité de r atteint une limite identifiable près de l'horizon interne.
6. Delta conserve son information lorsqu'il est calculé depuis les offsets.
7. Le courant radial est conservé à environ 1e-10 relatif.
8. Les huit transitions persistent lorsque le courant initial analytique sert à reconstruire la dérivée seconde de l'amplitude.
9. Les positions des transitions sont très peu sensibles au déplacement de la frontière initiale de -35 à -45.

Ces observations étayent la reproductibilité numérique de cette expérience particulière.

---

## 10. Limites scientifiques

### Signification physique de Q

La construction de Q dépend de la définition du champ, de l'amplitude, de la métrique, de la transformation radiale et de l'opérateur retenu.

Sa validité physique n'est pas démontrée par les audits numériques.

### Transitions 7 et 8

Ces transitions sont situées dans une région où r n'est plus représentable distinctement en `float64`.

Leur stabilité en z et en r* est encourageante, mais une formulation indépendante de l'opérateur en coordonnée logarithmique reste nécessaire.

### Conditionnement de l'opérateur

Les compensations mesurées dans les dérivées et dans l'opérateur radial peuvent affecter les amplitudes de Q.

Une étude plus approfondie du conditionnement est nécessaire.

### Généralisation

Une seule configuration de spin, de fréquence et de mode a été étudiée.

Il reste à examiner d'autres valeurs de spin, fréquence, l, m et mu.

Les huit transitions ne doivent pas être présentées comme une loi universelle.

---

## 11. Anomalies de métadonnées

Deux défauts ont été relevés dans les scripts d'audit :

1. Le compteur agrégé du rapport de représentabilité ne concorde pas avec les classifications détaillées des transitions.
2. Le champ `r_plateau` de `audit_cauchy_current_identity.py` ne vérifie pas correctement l'égalité de deux rayons adjacents.

Ces défauts concernent les métadonnées des audits. Ils ne démontrent pas une erreur dans les profils Q ni dans les positions des transitions.

Les scripts doivent être corrigés dans une version ultérieure, sans écraser les résultats historiques.

---

## 12. Prochaine étape scientifique

La prochaine validation doit construire une formulation indépendante de l'opérateur radial en coordonnée logarithmique z.

L'objectif est de comparer :

\[
Q_{r^*}
\qquad\text{et}\qquad
Q_z
\]

sur la même solution différentielle, en dérivant explicitement les transformations.

Cette formulation devra éviter de reconstruire artificiellement le rayon intérieur lorsque sa représentation flottante ne distingue plus les offsets.

Les deux opérateurs devront d'abord être comparés dans la région représentable, puis dans la région non représentable.

Aucune modification du solveur de référence ne doit être faite avant cette comparaison.

---

## 13. Statut final

**Statut : reproductibilité numérique exploratoire étayée pour une configuration Kerr de référence.**

Les huit changements de signe sont retrouvés dans les campagnes numériques examinées. Les déplacements interpolés diminuent lors des raffinements étudiés. La conservation du courant et la sensibilité à la frontière initiale présentent également des résultats favorables pour cette configuration.

La reconstruction radiale présente toutefois une limite de représentation près de l'horizon interne. Le conditionnement de l'opérateur Q et sa dérivation physique indépendante restent à étudier.

Ce dossier constitue une base expérimentale documentée pour la poursuite de KNO.

Il ne constitue ni une validation physique de Q, ni une confirmation d'une loi asymptotique universelle, ni une validation TRL 4.
