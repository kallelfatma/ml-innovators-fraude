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
| 2 | 18/11 | J1 | Fatma Kallel | Claude | « Rédige le notebook 1 (présenter, explorer, nettoyer, séparer, préparer, conclure) et les sections 1–2 du README » | Gardé : plan en 6 parties de la slide « Notebook Colab 1 », graphiques, exclusion de `Time`, split stratifié, `ColumnTransformer` appris sur le train. Modifié : plan réorganisé pour suivre exactement la slide ; un commentaire ajouté sous chaque graphique. Corrigé ensuite (voir ligne 12 et section 3) : accuracy retirée, source de secours non officielle retirée. Vérifié après exécution dans Colab : 284 807 lignes, 1 081 doublons, 473 fraudes après nettoyage. |
| 3 | 18/11 | J1 | Lina Masmoudi | Claude | « Pourquoi faut-il faire `fit` du pipeline de préparation sur le train seulement ? Donne un exemple de fuite de données avec un StandardScaler. » | Gardé : moyenne et écart-type calculés sur le train seul, sinon le test influence la préparation → `fit_transform` sur `X_train`, `transform` seul sur `X_test` (notebook, étape 5). [À compléter par Lina] |
| 4 | 18/11 | J1 | Lina Masmoudi | Claude | « Quelle est la différence entre RobustScaler et StandardScaler ? Lequel choisir pour une colonne de montants très asymétrique ? » | Gardé : l'idée qu'une colonne très asymétrique doit être traitée à part. Modifié : nous avons finalement choisi `log(1 + x)` puis `StandardScaler` pour `Amount`, et `StandardScaler` pour `V1`…`V28` (notebook, étape 5). [À compléter par Lina] |
| 5 | 18/11 | J1 | Sirine Daoud | Claude | « Explique le problème Credit Card Fraud Detection et les métriques adaptées » | Gardé : déséquilibre (~0,17 % de fraudes), accuracy trompeuse, rappel / précision / F1 / PR-AUC → section 1 du README (métrique et pourquoi). [Vérifié avec le cours : à compléter par Sirine] |
| 6 | 18/11 | J1 | Sirine Daoud | Claude | « Génère le code pour analyser les valeurs manquantes, doublons et distribution de la cible » | Gardé : `isna().sum()`, `duplicated().sum()`, `value_counts()` + graphique → notebook, étapes 2.1 et 2.2. Modifié : échelle log ajoutée au graphique de la cible (sans elle, la barre des fraudes est invisible). |
| 7 | 18/11 | J2 | Fatma Kallel | Claude | « Fais le notebook 2 : pipeline préparation + modèle, au moins 2 modèles et une référence naïve comparés » | Première version (3 modèles en validation croisée), remplacée par la ligne 14 : le prof demande un seul notebook et les six modèles du cours. |
| 8 | [date] | J2 | Lina Masmoudi | Claude | « Pourquoi comparer les modèles sur une validation tirée du train et pas sur le test ? » | Gardé : choisir un modèle avec le test revient à l'utiliser pour l'apprentissage, le score final serait trop optimiste → découpage apprentissage / validation (notebook, partie 2), test réservé à la partie 3. [À compléter par Lina] |
| 9 | [date] | J2 | Lina Masmoudi | Claude | « Que fait `class_weight="balanced"` et pourquoi c'est mieux que SMOTE avant le split ? » | Gardé : les erreurs sur les fraudes coûtent plus cher pendant l'apprentissage, sans créer de fausses lignes ni toucher au test → paramètre des modèles (notebook, étape 8). [À compléter par Lina] |
| 10 | [date] | J2 | Sirine Daoud | Claude | « Comment lire une matrice de confusion et une courbe précision-rappel pour un problème de fraude ? » | Gardé : faux négatifs = fraudes ratées (erreur la plus coûteuse), faux positifs = fausses alertes ; courbe PR comparée au taux de fraude → commentaires des étapes 9, 11 et 13. [À compléter par Sirine] |
| 11 | [date] | J2 | Sirine Daoud | Claude | « Pourquoi la référence naïve a-t-elle une accuracy de 99,8 % et un rappel de 0 ? » | Gardé : elle prédit toujours « normale », donc elle a raison sur 99,8 % des lignes mais ne trouve aucune fraude → commentaire de l'étape 6 et point d'avancement de 3 min. [À compléter par Sirine] |
| 12 | 22/11 | J1 | Fatma Kallel | Claude | « Ce travail est incomplet ? » (notebook 1 + capture de la consigne Moodle du jalon 1), puis « corrige-le » | Gardé : retrait du calcul d'accuracy (interdit au J1), chargement limité à la page Kaggle ou à un fichier téléversé, commentaires réécrits avec les chiffres du jeu, section 2 du README complétée, nom de Sirine corrigé dans l'en-tête. Vérifié : consigne relue et chiffres contrôlés sur les sorties Colab. |
| 13 | 27/11 | J2-J3 | Fatma Kallel | Claude | « Continue le travail » (notebook 1, README, journal, diapo « Un seul notebook, trois parties » et consigne « Partie 3 · Mettre en ligne ») | Gardé : fusion en **un seul notebook** de 15 étapes, comme sur la diapo du prof ; titres de la partie 1 renumérotés en étapes 1 à 5. |
| 14 | 27/11 | J2-J3 | Fatma Kallel | Claude | « Application ML complète : analyse, prétraitement, 6 modèles (régression logistique, KNN, arbre, forêt aléatoire, Naive Bayes, SVM), comparaison, choix, joblib, requirements, app Streamlit, README » | Gardé : contrôle des incohérences ; `SimpleImputer` ajouté à la préparation ; 6 modèles comparés à la référence naïve sur la même validation ; choix par PR-AUC (forêt aléatoire) et seuil par meilleur F1 (0,59) ; `FixedThresholdClassifier` ; `model.joblib`, `model_info.json` ; `app.py` (saisie, CSV, seuil réglable, gestion des erreurs) ; README. Modifié : KNN et SVM entraînés sur un sous-échantillon (toutes les fraudes + 20 000 normales) car trop lents ; `SVC(probability=True)` remplacé par `CalibratedClassifierCV` (option abandonnée par scikit-learn). Vérifié dans Colab : rappel 72,6 %, précision 98,6 % sur le test. |
| 15 | 27/11 | J3 | Fatma Kallel | Claude | « Je veux faire le déploiement avec Streamlit », puis captures d'écran de GitHub et de l'erreur Streamlit | Gardé : étapes GitHub et Streamlit Cloud, choix de Python 3.13 (version de Colab). Corrigé : noms de fichiers abîmés au téléchargement (`model .joblib`, `model (1).joblib`, `gitignore`) ; `requirements.txt` faux (voir section 3). Résultat : application en ligne, https://ml-innovators-fraude.streamlit.app |

## 3. Erreur de l'IA détectée et corrigée (au moins une, obligatoire)

### Erreur 1 (rencontrée au déploiement)

| Rubrique | À remplir |
| --- | --- |
| Ligne du journal | N° 14 (corrigée à la ligne 15) |
| Ce que l'IA a proposé | Un `requirements.txt` avec `scikit-learn==1.9.1` et `numpy==2.5.3`, les versions de l'environnement de test de Claude. |
| Pourquoi c'est faux | `model.joblib` a été créé dans Colab avec **scikit-learn 1.6.1** et **numpy 2.4.6**. Un modèle enregistré avec une version de scikit-learn doit être rechargé avec la même : la version 1.9.1 ne connaît plus l'objet interne `_RemainderColsList` utilisé par le `ColumnTransformer` de la version 1.6.1. |
| Comment vous l'avez repéré | Au premier déploiement, l'application affichait : `Impossible de charger le modèle : AttributeError: Can't get attribute '_RemainderColsList' on <module 'sklearn.compose._column_transformer'>`. Les vraies versions ont été retrouvées dans `model_info.json` (écrit par le notebook) et confirmées dans Colab (`!python --version` → Python 3.13). |
| Correction apportée | `requirements.txt` réécrit avec les versions de Colab : `streamlit>=1.40,<2`, `scikit-learn==1.6.1`, `numpy==2.4.6`, `pandas==2.2.3`, `joblib`, puis *Reboot app* sur Streamlit Cloud. |
| Effet mesuré | Le modèle se charge ; « Transaction normale » → 0,0 % (laisser passer), « Fraude détectée par le modèle » → 94,0 % (bloquer). Leçon : toujours utiliser le `requirements.txt` produit là où le modèle a été entraîné. |

### Erreur 2 (relecture du notebook du J1)

| Rubrique | À remplir |
| --- | --- |
| Ligne du journal | N° 2 (corrigée à la ligne 12) |
| Ce que l'IA a proposé | `accuracy_naive = pourcents.iloc[0] / 100` puis `print(f"... accuracy = {accuracy_naive:.4f} ...")`, et en secours `pd.read_csv("https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv")` |
| Pourquoi c'est faux | La consigne du J1 interdit tout score, accuracy comprise : calculer l'accuracy d'un modèle naïf, c'est déjà évaluer un modèle. La copie TensorFlow n'est ni la page officielle ni un fichier téléversé, alors que la consigne impose l'une des deux. |
| Comment vous l'avez repéré | Relecture du notebook en le comparant à la consigne Moodle du jalon 1 (relecture demandée à Claude le 22/11, puis vérifiée par nous dans la consigne). |
| Correction apportée | `print(f"Part des transactions normales : {pourcents.iloc[0]:.2f} % · part des fraudes : {pourcents.iloc[1]:.3f} %")` ; secours remplacé par `pd.read_csv("creditcard.csv")` (fichier téléchargé depuis Kaggle et téléversé). |
| Effet mesuré | Plus aucun score calculé dans la partie 1 ; une seule source de données, conforme à la consigne ; mêmes 284 807 lignes après exécution. |

## 4. Sources externes

Tout notebook, dépôt ou article dont on a repris une idée ou du code.

| N° | Source (lien) | Type | Ce qui a été repris | Où dans notre projet |
| --- | --- | --- | --- | --- |
| S1 | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | Page officielle du jeu de données | Données et description des colonnes | Notebook, étape 1 ; README section 2 |
| S2 | https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets | Notebook public Kaggle | Aucun code ; lu pour la critique ci-dessous (règle « rééquilibrer seulement l'entraînement ») | Journal, section 4 ; choix de l'étape 8 |
| S3 | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.FixedThresholdClassifier.html | Documentation officielle | Enregistrer le seuil de décision avec le modèle | Notebook, étape 11 |

### Critique d'un notebook public (obligatoire)

- **Notebook choisi** : *Credit Fraud ‖ Dealing with Imbalanced Datasets*, Janio Martinez Bachmann, Kaggle (S2), l'un des notebooks les plus votés du jeu. [Nombre de votes : à recopier depuis la page Kaggle]
- **Ce qu'il fait bien** : l'exploration est très complète (déséquilibre 99,83 % / 0,17 %, corrélations calculées sur un échantillon équilibré, visualisations t-SNE et PCA). Il met `Amount` et `Time` à l'échelle avec un `RobustScaler`, adapté aux valeurs extrêmes. Il explique bien le compromis précision / rappel et le coût de bloquer un client honnête. Dans sa partie SMOTE avec validation croisée, il rééquilibre correctement chaque pli d'entraînement seulement, et il rappelle lui-même les règles à respecter (section « Correcting Previous Mistakes »).
- **Ce qui pose problème** : le sous-échantillon équilibré (492 fraudes + 492 normales) est construit à partir de **tout** le jeu, donc il peut contenir des lignes du test, ce qui est une fuite de données. Les principaux classifieurs sont évalués sur ce petit test équilibré, et non sur le vrai test à 0,17 % de fraudes : leurs scores sont donc trop optimistes. Plus loin, SMOTE est appliqué à tout l'entraînement avant un réseau de neurones dont la validation est tirée de ces données suréchantillonnées (validation presque parfaite, trompeuse). Enfin, la comparaison finale met l'**accuracy** en avant, alors que le notebook dit lui-même qu'elle est trompeuse. `Time` est gardée comme variable.
- **Ce qu'on fait différemment** : découpage stratifié **avant** toute préparation ; rééquilibrage seulement dans l'entraînement (`class_weight="balanced"`, et sous-échantillon pour KNN et SVM, tiré de l'apprentissage uniquement) ; modèles comparés sur une validation au vrai taux de fraude, test utilisé une seule fois ; choix par **PR-AUC** et non par l'accuracy ; `Time` exclue ; toute la préparation dans un `Pipeline` enregistré avec le modèle.

## 5. Bilan de l'équipe

*[À relire et adapter par l'équipe.]*

- **Ce que l'IA a apporté** : un plan clair qui suit les étapes du prof, du code qui fonctionne pour l'exploration, la comparaison de six modèles, la sauvegarde et l'application Streamlit, ainsi que des explications sur la fuite de données, les métriques adaptées au déséquilibre et le déploiement.
- **Où elle s'est trompée** : elle a calculé un score au J1 alors que c'était interdit, et elle a proposé une source de données non officielle. Elle a aussi donné un `requirements.txt` avec ses propres versions au lieu de celles de Colab, ce qui a empêché l'application de charger le modèle. Elle ne peut pas exécuter le notebook sur les vraies données : ses premiers commentaires contenaient des `[x]` à remplacer.
- **Ce qu'on a appris à vérifier** : relire chaque proposition en la comparant à la consigne ; exécuter tout le notebook dans Colab et contrôler les chiffres ; garder les mêmes versions de bibliothèques entre l'entraînement et l'application ; vérifier les noms exacts des fichiers (espaces, « (1) », point du `.gitignore`) ; ne jamais juger un modèle avec l'accuracy seule.

### Avant chaque dépôt

- [ ] Chaque membre a ajouté ses propres lignes avec son nom
- [x] Au moins une erreur de l'IA est décrite en détail (section 3)
- [ ] La critique d'un notebook public est faite (ajouter le nombre de votes)
- [ ] Aucune donnée personnelle n'a été envoyée à un assistant en ligne
- [x] Les lignes d'exemple du modèle sont supprimées
