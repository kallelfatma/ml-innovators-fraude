# Journal IA

Machine Learning, L3 GLSI, IIT Sfax, 2026-2027. Un des cinq éléments à rendre, sous le nom `JOURNAL_IA.md`.

## 1. Identification

| Champ | À remplir |
| --- | --- |
| Groupe | G3 |
| Nom de l'équipe | ML Innovators |
| Sujet (n° et titre) | 16. Fraude à la carte bancaire |
| Membres | Fatma Kallel, Lina Masmoudi, Sirine Daoud |
| Outils IA utilisés (nom et version si connue) | Claude (Anthropic) |

## 2. Journal des usages

Une ligne par usage significatif (générer une fonction, expliquer une notion ou une erreur, rédiger une partie du README).

| N° | Date | Jalon | Membre | Outil | Demande | Ce qu'on a gardé / modifié |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 18/11 | J1 | Fatma Kallel | Claude | « Explique-moi les consignes du projet » (à partir d'un enregistrement d'écran de la page Instructions sur Moodle) | Gardé : résumé des jalons, des 5 livrables et des pièges du sujet 16, vérifié en relisant la page Instructions. |
| 2 | 18/11 | J1 | Fatma Kallel | Claude | « Rédige le notebook 1 (présenter, explorer, nettoyer, séparer, préparer, conclure) et les sections 1–2 du README » | Gardé : plan en 6 parties de la slide « Notebook Colab 1 », graphiques, exclusion de `Time`, split stratifié, `ColumnTransformer` appris sur le train. Modifié : plan réorganisé pour suivre exactement la slide ; un commentaire ajouté sous chaque graphique. Corrigé ensuite (voir ligne 12 et section 3) : accuracy retirée, source de secours non officielle retirée. [À compléter après exécution dans Colab : chiffres vérifiés] |
| 3 | 18/11 | J1 | Lina Masmoudi | Claude | « Pourquoi faut-il faire `fit` du pipeline de préparation sur le train seulement ? Donne un exemple de fuite de données avec un StandardScaler. » | Gardé : moyenne et écart-type calculés sur le train seul, sinon le test influence la préparation → `fit_transform` sur `X_train`, `transform` seul sur `X_test` (notebook 1, partie 5). [À compléter] |
| 4 | 18/11 | J1 | Lina Masmoudi | Claude | « Quelle est la différence entre RobustScaler et StandardScaler ? Lequel choisir pour une colonne de montants très asymétrique ? » | Gardé : `RobustScaler` (médiane, écart interquartile) pour `Amount`, peu sensible aux valeurs extrêmes ; `StandardScaler` pour `V1`…`V28` (notebook 1, partie 5). [À compléter] |
| 5 | 18/11 | J1 | Sirine Daoud | Claude | « Explique le problème Credit Card Fraud Detection et les métriques adaptées » | Gardé : déséquilibre (~0,17 % de fraudes), accuracy trompeuse, rappel / précision / F1 / AUC PR → section 1 du README (métrique et pourquoi). [Vérifié avec le cours : à compléter] |
| 6 | 18/11 | J1 | Sirine Daoud | Claude | « Génère le code pour analyser les valeurs manquantes, doublons et distribution de la cible » | Gardé : `isna().sum()`, `duplicated().sum()`, `value_counts()` + `countplot` → notebook 1, parties 2.1 et 2.2. Modifié : échelle log ajoutée au graphique de la cible (sans elle, la barre des fraudes est invisible). |
| 7 | 18/11 | J2 | Fatma Kallel | Claude | « Fais le notebook 2 : pipeline préparation + modèle, au moins 2 modèles et une référence naïve comparés » | Gardé : préparation du notebook 1 placée dans un `Pipeline` avec chaque modèle ; `DummyClassifier` comme référence ; régression logistique, arbre de décision et forêt aléatoire avec `class_weight="balanced"` ; comparaison sur une validation tirée du train (test gardé pour le J3). [À compléter : forêt aléatoire gardée ou retirée selon le cours CH4 ; chiffres et commentaires adaptés aux résultats Colab] |
| 8 | [date] | J2 | Lina Masmoudi | Claude | « Pourquoi comparer les modèles sur une validation tirée du train et pas sur le test ? » | Gardé : choisir un modèle avec le test revient à l'utiliser pour l'apprentissage, le score final serait trop optimiste → découpage apprentissage / validation (notebook 2, partie 2), test réservé au notebook 3. [À compléter] |
| 9 | [date] | J2 | Lina Masmoudi | Claude | « Que fait `class_weight="balanced"` et pourquoi c'est mieux que SMOTE avant le split ? » | Gardé : les erreurs sur les fraudes coûtent plus cher pendant l'apprentissage, sans créer de fausses lignes ni toucher au test → paramètre de chaque modèle (notebook 2, partie 4). [À compléter] |
| 10 | [date] | J2 | Sirine Daoud | Claude | « Comment lire une matrice de confusion et une courbe précision-rappel pour un problème de fraude ? » | Gardé : faux négatifs = fraudes ratées (erreur la plus coûteuse), faux positifs = fausses alertes ; courbe PR comparée au taux de fraude → commentaires du notebook 2, parties 6 et 7. [À compléter] |
| 11 | [date] | J2 | Sirine Daoud | Claude | « Pourquoi la référence naïve a-t-elle une accuracy de 99,8 % et un rappel de 0 ? » | Gardé : elle prédit toujours « normale », donc elle a raison sur 99,8 % des lignes mais ne trouve aucune fraude → commentaire du tableau de comparaison (notebook 2, partie 5) et point d'avancement de 3 min. [À compléter] |
| 12 | 22/11 | J1 | Fatma Kallel | Claude | « Ce travail est incomplet ? » (notebook 1 + capture de la consigne Moodle du jalon 1), puis « corrige-le » | Gardé : retrait du calcul d'accuracy (interdit au J1), chargement limité à la page Kaggle ou à un fichier téléversé, commentaires réécrits avec les chiffres du jeu, section 2 du README complétée, nom de Sirine corrigé dans l'en-tête. Vérifié : consigne relue ; chiffres à contrôler sur les sorties Colab. [À compléter : chiffres différents corrigés] |
| 13 | 27/11 | J3 | Fatma Kallel | Claude | « Complète le tutoriel S5 Streamlit et réponds aux questions » | Gardé : les `...` complétés et les réponses Q1 à Q4. Modifié : chiffres de Q1 et Q3 remplacés par nos sorties Colab. [À compléter] |
| 14 | 27/11 | J3 | Fatma Kallel | Claude | « Fais toutes les étapes du projet » (cours S1 à S5, récapitulatif notebook et README, fiche du sujet 16) | Gardé : notebook unique en 3 parties (étapes 1 à 15), validation tirée du train pour comparer les modèles, seuil choisi sur la validation (rappel ≥ 0,80), `model.joblib` avec le seuil, application qui analyse un fichier CSV (pas de formulaire : `V1`…`V28` ne se saisissent pas), sections 0, 3, 4 et 6 du README. [À compléter : ce qu'on a vérifié et modifié après exécution dans Colab] |

## 3. Erreur de l'IA détectée et corrigée (au moins une, obligatoire)

*À remplir avec une erreur réellement rencontrée en exécutant le travail dans Colab (score trop beau, erreur à l'exécution, chiffre différent du cours ou des données, fuite de données…).*

| Rubrique | À remplir |
| --- | --- |
| Ligne du journal | N° 2 (corrigé à la ligne 12) |
| Ce que l'IA a proposé | `accuracy_naive = pourcents.iloc[0] / 100` puis `print(f"... accuracy = {accuracy_naive:.4f} ...")`, et en secours `pd.read_csv("https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv")` |
| Pourquoi c'est faux | La consigne du J1 interdit tout score, accuracy comprise : calculer l'accuracy d'un modèle naïf, c'est déjà évaluer un modèle. La copie TensorFlow n'est ni la page officielle ni un fichier téléversé, alors que la consigne impose l'une des deux. |
| Comment vous l'avez repéré | Relecture du notebook en le comparant à la consigne Moodle du jalon 1 (relecture demandée à Claude le 22/11, puis vérifiée par nous dans la consigne). |
| Correction apportée | `print(f"Part des transactions normales : {pourcents.iloc[0]:.2f} % · part des fraudes : {pourcents.iloc[1]:.3f} %")` ; secours remplacé par `pd.read_csv("creditcard.csv")` (fichier téléchargé depuis Kaggle et téléversé). |
| Effet mesuré | Plus aucun score calculé dans le notebook 1 ; une seule source de données, conforme à la consigne. [À compléter après exécution : aucune erreur, mêmes 284 807 lignes] |

## 4. Sources externes

Tout notebook, dépôt ou article dont on a repris une idée ou du code.

| N° | Source (lien) | Type | Ce qui a été repris | Où dans notre projet |
| --- | --- | --- | --- | --- |
| S1 | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | Page officielle du jeu de données | Données et description des colonnes | Notebook 1, partie 1 ; README section 2 |

### Critique d'un notebook public (obligatoire)

*Une demi-page. Choisir l'un des notebooks les plus votés sur la page Kaggle du jeu (onglet « Code »).*

- **Notebook choisi** : [lien, auteur, nombre de votes]
- **Ce qu'il fait bien** : [deux ou trois phrases]
- **Ce qui pose problème** : [par exemple : rééquilibrage (SMOTE / sous-échantillonnage) fait avant le découpage, évaluation avec l'accuracy, test utilisé pour choisir le modèle]
- **Ce qu'on fait différemment** : [lien avec nos choix]

## 5. Bilan de l'équipe

*À rédiger à la fin du projet : ce que l'IA a apporté, où elle s'est trompée, ce qu'on a appris à vérifier.*

### Avant chaque dépôt

- [ ] Chaque membre a ajouté ses propres lignes avec son nom
- [ ] Au moins une erreur de l'IA est décrite en détail (section 3)
- [ ] La critique d'un notebook public est faite
- [ ] Aucune donnée personnelle n'a été envoyée à un assistant en ligne
- [ ] Les lignes d'exemple du modèle sont supprimées
