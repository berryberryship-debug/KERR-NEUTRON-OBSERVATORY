# KNO — Validation numérique exploratoire du profil de Cauchy en géométrie de Kerr

**Date des expériences :** 2026-12-10  
**Document généré en UTC :** 2026-12-11T01:04:54.922936+00:00  
**Statut :** reproductibilité numérique exploratoire  
**Configuration :** Kerr, M = 1, a = 0,5

---

## 1. Objet

Cette synthèse est générée à partir des rapports JSON et des données CSV des six audits. Les tableaux ci-dessous sont construits depuis les fichiers réellement présents.

L'équation radiale étudiée est :

\[
\frac{d^2\psi}{dr^{*2}}+W(r)\psi=0.
\]

Le profil construit utilise la transformation :

\[
R_{\mathrm{amp}}=\frac{|\psi|}{\sqrt{r^2+a^2}}
\]

et l'opérateur radial retenu dans le modèle.

**Limite fondamentale :** la reproductibilité numérique ne constitue pas, à elle seule, une validation physique de la construction de Q.

## 2. Inventaire et provenance des fichiers

Les empreintes SHA-256 ci-dessous identifient les fichiers présents au moment de la génération.

| Type | Fichier | Octets | SHA-256 abrégé |
|---|---|---:|---|
| Script Python | audit_cauchy_grid_refinement.py | 8 959 | 94bac1aa3d475467... |
| Rapport JSON | grid_refinement_report.json | 10 124 | 0e6112e42283b21f... |
| Données CSV | grid_refinement_transitions.csv | 1 749 | d6a13ecacdb02c53... |
| Script Python | audit_cauchy_representability_refinement.py | 23 278 | fd445e294788b68f... |
| Rapport JSON | representability_refinement_report.json | 30 554 | 978d0ebf993123a5... |
| Données CSV | representability_transitions.csv | 6 244 | a21a4bb75c518540... |
| Script Python | audit_cauchy_operator_terms.py | 17 310 | b6145722d14df1ab... |
| Rapport JSON | operator_terms_report.json | 34 520 | ab994a41633b291d... |
| Données CSV | operator_terms_endpoints.csv | 12 623 | a369f6ad240a7c9e... |
| Script Python | audit_cauchy_current_identity.py | 20 064 | 2253ed12b9b3e084... |
| Rapport JSON | current_identity_report.json | 23 901 | b3ca00fbf7692b5b... |
| Données CSV | current_identity_transitions.csv | 3 865 | dc4bceea4e9fc743... |
| Script Python | audit_cauchy_initial_current.py | 15 251 | 0caaddbbe1f34aee... |
| Rapport JSON | initial_current_report.json | 15 227 | 05382a2d148c68df... |
| Données CSV | initial_current_transitions.csv | 2 755 | 9c0c66c9caa4ff6a... |
| Script Python | audit_cauchy_initial_boundary.py | 13 721 | 775ef1f913039e21... |
| Rapport JSON | initial_boundary_report.json | 17 031 | bbd8a32aefe7e13d... |
| Données CSV | initial_boundary_transitions.csv | 1 904 | 5e5e034bc3848358... |

Les CSV sont conservés comme données de traçabilité et sont lus automatiquement par ce générateur. Il n'est pas nécessaire de les ouvrir pour consulter les conclusions.

## 3. Configuration de référence

| Paramètre | Valeur enregistrée |
|---|---|
| Masse Kerr M | 1.0 |
| Paramètre de spin a | 0.5 |
| Spin réduit chi | 0.5 |
| Fréquence omega | 0.8 |
| Nombre angulaire l | 1 |
| Nombre azimutal m | 1 |
| Masse modale mu | 0.0 |
| Points | 57600 |
| Tolérance relative | 1e-11 |
| Tolérance absolue | 1e-13 |

La contribution angulaire facultative de l'opérateur Q est désactivée dans les expériences documentées.

## 4. Raffinement de la résolution spatiale

### Résultats par résolution

| Résolution | Q positif | Q négatif | Transitions | Dérive relative du wronskien |
|---:|---:|---:|---:|---:|
| 7200 | 6260 | 940 | 8 | 9.163608e-11 |
| 14400 | 12522 | 1878 | 8 | 9.162658e-11 |
| 28800 | 25043 | 3757 | 8 | 9.161558e-11 |

### Déplacements entre les résolutions

| Comparaison | Écart absolu maximal en r* | Écart absolu maximal en log10(epsilon) | Orientations conservées |
|---|---:|---:|---|
| 7200 → 14400 | 5.172545e-05 | 1.452101e-04 | Oui |
| 14400 → 28800 | 1.773682e-05 | 4.979299e-05 | Oui |

### Comparaison des profils normalisés

| Résolution | Écart maximal au profil de référence | Écart RMS |
|---:|---:|---:|
| 7200 | 0.000000e+00 | 0.000000e+00 |
| 14400 | 5.061426e-07 | 3.073136e-08 |
| 28800 | 3.798599e-07 | 2.303257e-08 |

La coordonnée logarithmique z reste strictement décroissante dans les trois calculs.

Les 8 transitions sont retrouvées à chacune des 3 résolutions étudiées.

Le déplacement maximal des positions interpolées en r* diminue entre les deux raffinements successifs.

La dérive relative du wronskien reste du même ordre de grandeur dans les calculs présentés.

Cette campagne de raffinement contient trois résolutions : 7 200, 14 400 et 28 800 points. La résolution de 57 600 points provient de l'audit distinct de représentabilité présenté à la section 5.

**Interprétation :** ces comparaisons soutiennent la stabilité numérique des transitions dans les résolutions testées. L'écart du profil normalisé n'est toutefois pas strictement monotone entre les trois résolutions. Ce test ne constitue pas une validation physique indépendante de l'opérateur Q.

## 5. Représentabilité radiale

| Résolution | Points non représentables | Proportion | Pas de plateau | Transitions |
|---:|---:|---:|---:|---:|
| 7200 | 429 | 5.9583 % | 500 | 8 |
| 14400 | 857 | 5.9514 % | 1035 | 8 |
| 28800 | 1714 | 5.9514 % | 2138 | 8 |
| 57600 | 3428 | 5.9514 % | 4414 | 8 |

La coordonnée logarithmique z conserve l'ordre de l'inversion lorsque r perd sa résolution en float64. Le calcul de Delta doit utiliser les offsets :

\[
\Delta=-\epsilon_-\epsilon_+.
\]

### Classification détaillée des transitions

| N° | Signe | log10(epsilon-) | r* | Zone | Plateau |
|---:|---|---:|---:|---|---|
| 1 | + → - | -0.138848 | 0.92202 | avant_la_zone_non_representable | False |
| 2 | - → + | -0.926518 | 1.61342 | avant_la_zone_non_representable | False |
| 3 | + → - | -2.26323 | 2.12241 | avant_la_zone_non_representable | False |
| 4 | - → + | -7.20108 | 3.88267 | avant_la_zone_non_representable | False |
| 5 | + → - | -10.6766 | 5.12068 | avant_la_zone_non_representable | False |
| 6 | - → + | -15.4743 | 6.82968 | dans_un_plateau_de_r | True |
| 7 | + → - | -18.9498 | 8.06769 | dans_un_plateau_de_r | True |
| 8 | - → + | -23.7475 | 9.77670 | dans_un_plateau_de_r | True |

**Réserve :** le rapport agrégé initial comportait une incohérence dans le compteur des transitions avant la zone non représentable. Les classifications détaillées doivent être privilégiées.

## 6. Conditionnement de l'opérateur radial

Nombre de transitions examinées : 8.

Le rapport de compensation utilisé pour deux contributions T1 et T2 est :

\[
C=\frac{|T_1+T_2|}{|T_1|+|T_2|}.
\]

Une valeur faible indique une compensation importante. Les valeurs détaillées aux deux extrémités de chaque intervalle sont conservées dans le rapport JSON et le CSV.

Écart absolu maximal de reproduction de Q : 0.

Cette reproduction vérifie la fidélité de la transcription du calcul existant ; elle ne constitue pas une validation indépendante de la formule physique.

## 7. Conservation du courant radial

\[
J=\operatorname{Im}(\psi^*\psi').
\]

| Mesure | Valeur |
|---|---:|
| Courant médian | -0.666025403783449 |
| Courant moyen | -0.666025403782058 |
| Courant minimal | -0.666025403826847 |
| Courant maximal | -0.666025403723407 |
| Déviation relative maximale | 9.0149171e-11 |

Transitions par formulation :

| Formulation | Transitions |
|---|---:|
| reference | 8 |
| current_local | 8 |
| current_median | 8 |

## 8. Courant initial analytique

| Mesure | Valeur |
|---|---:|
| k+ | 0.666025403784439 |
| Courant initial analytique | -0.666025403784439 |
| Premier point intégré | -0.666025403784439 |
| Courant médian | -0.666025403783449 |
| Écart médiane / initial | 9.8976383e-13 |
| Déviation relative maximale | 9.163
