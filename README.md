# ML Innovators · 16. Fraude à la carte bancaire

Application de Machine Learning qui aide le service anti-fraude d'une banque à décider, pour chaque transaction par carte, de **la laisser passer** ou de **la bloquer pour vérification**.

| Lien | Adresse |
| --- | --- |
| Notebook Colab | https://colab.research.google.com/drive/1iLJmpOYNv-8RUKb8MVewwI44y1O91w8X?usp=sharing |
| Application Streamlit | https://ml-innovators-fraude.streamlit.app |
| Dépôt GitHub | https://github.com/kallelfatma/ml-innovators-fraude |

## 1. Problème · cadrage

| Rubrique | Notre réponse |
| --- | --- |
| Utilisateur et décision | Le service anti-fraude d'une banque. Pour chaque transaction, le modèle aide à décider s'il faut la laisser passer ou la bloquer / la faire vérifier (SMS, appel au client). |
| Type de tâche | Classification binaire très déséquilibrée. |
| Variable cible | `Class` : 1 = fraude, 0 = transaction normale. 492 fraudes sur 284 807 transactions (0,17 %). |
| Variables d'entrée | 29 colonnes numériques : `Amount` (montant en euros) et `V1` à `V28` (variables anonymisées par ACP). |
| Variables exclues | `Time` : compteur de secondes depuis la première transaction d'un fichier de deux jours ; il n'a pas de sens pour une nouvelle transaction. Aucun identifiant dans le jeu. |
| Métriques | Rappel et précision sur la classe fraude, résumés par le F1 et la PR-AUC (aire sous la courbe précision-rappel). L'accuracy est trompeuse : répondre toujours « normale » donne 99,83 % de bonnes réponses sans trouver aucune fraude. Une fraude ratée coûte plus cher qu'une fausse alerte : on privilégie le rappel, sans laisser la précision s'effondrer. |
| Référence à battre | `DummyClassifier` (toujours « normale ») : rappel = 0. |
| Risques | Déséquilibre extrême (scores instables) ; fuite de données si on prépare ou rééquilibre avant le découpage ; variables anonymisées (décisions difficiles à expliquer) ; données de 2013 sur deux jours. |

## 2. Données et préparation (J1)

- **Source** : *Credit Card Fraud Detection*, Worldline et Machine Learning Group – ULB, Kaggle : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud. Licence ODbL 1.0. Transactions de porteurs de cartes européens sur deux jours de septembre 2013.
- **Colonnes** :

| Colonne | Signification | Rôle |
| --- | --- | --- |
| `Time` | secondes depuis la première transaction du fichier | exclue |
| `V1` … `V28` | composantes d'une ACP faite par la banque (variables d'origine cachées) | entrées |
| `Amount` | montant de la transaction (€) | entrée |
| `Class` | 1 = fraude, 0 = normale | cible |

- **Qualité** : aucune valeur manquante ; aucune incohérence (`Class` ∈ {0, 1}, aucun montant négatif, aucune valeur infinie) ; montants à 0 € conservés (vérifications de carte réelles) ; 1 081 doublons exacts supprimés → 283 726 lignes dont 473 fraudes.
- **Exploration** : les fraudes ne sont pas des gros montants (médiane ≈ 9 € contre ≈ 22 €) ; `V17`, `V14`, `V12` et `V10` sont les plus liées à la fraude.
- **Découpage** : 80 % / 20 %, stratifié sur `Class`, `random_state=42`, **avant** toute préparation. Test : ≈ 56 746 lignes dont ≈ 95 fraudes.
- **Préparation** (`ColumnTransformer` ajusté sur l'entraînement seulement) :

| Colonnes | Traitement | Pourquoi |
| --- | --- | --- |
| `Amount` | `SimpleImputer` (médiane) → `log(1 + x)` → `StandardScaler` | distribution très asymétrique |
| `V1` à `V28` | `SimpleImputer` (médiane) → `StandardScaler` | mêmes échelles, indispensable pour KNN et SVM |
| `Time` | retirée | compteur relatif au début de la collecte |

Aucune variable catégorielle : pas d'encodage. Le `SimpleImputer` ne sert pas sur ce jeu (aucun manquant), mais protège l'application si une valeur manque.

## 3. Modèles (J2)

Six modèles du cours, chacun dans un `Pipeline` (préparation + modèle), comparés à la référence naïve sur **la même validation** (20 % de l'entraînement, stratifiée). Le test n'est pas utilisé pour choisir.

- Déséquilibre traité dans l'entraînement seulement : `class_weight="balanced"` (régression logistique, arbre, forêt, SVM) ; sous-échantillon (toutes les fraudes + 20 000 normales) pour KNN et SVM, trop lents sur 180 000 lignes.
- Critère de choix : meilleure **PR-AUC** en validation ; seuil de décision = meilleur F1 en validation.

| Modèle | Accuracy | Précision | Rappel | F1 | PR-AUC | ROC-AUC | Durée (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Référence naïve | 0,9983 | 0 | 0 | 0 | 0,0017 | 0,5000 | 0 |
| Régression logistique | 0,9730 | 0,0528 | **0,8947** | 0,0998 | 0,8104 | **0,9775** | 1,6 |
| KNN | 0,9993 | 0,7590 | 0,8289 | 0,7925 | 0,7515 | 0,9336 | 8,0 |
| Arbre de décision | 0,9855 | 0,0901 | 0,8421 | 0,1628 | 0,3457 | 0,8917 | 11,2 |
| **Forêt aléatoire** | **0,9996** | **0,9130** | 0,8289 | **0,8690** | **0,8730** | 0,9520 | 126,7 |
| Naive Bayes | 0,9790 | 0,0654 | 0,8684 | 0,1217 | 0,0976 | 0,9487 | 0,9 |
| SVM | 0,9970 | 0,3152 | 0,6842 | 0,4315 | 0,3914 | 0,9599 | 20,4 |

*Validation : ≈ 45 400 transactions dont 76 fraudes ; mesures au seuil 0,5. En gras : la meilleure valeur de chaque colonne.*

**Lecture du tableau**
- Toutes les accuracies sont entre 97 % et 99,96 %, la référence naïve comprise (99,83 %) : l'accuracy ne permet pas de les départager.
- La **régression logistique** (pondérée) trouve le plus de fraudes (rappel 0,89), mais seulement 5 % de ses alertes sont justes : sur 100 transactions bloquées, environ 95 seraient des clients honnêtes.
- **Naive Bayes** et l'**arbre de décision** ont le même défaut : bon rappel (0,87 et 0,84), précision très faible (7 % et 9 %). Naive Bayes, meilleur modèle du TP bancaire grâce à son rappel, a ici la deuxième plus mauvaise PR-AUC (0,10).
- Le **KNN** est un bon compromis (F1 0,79) alors qu'il n'a vu qu'un sous-échantillon ; le **SVM** est moins bon (F1 0,43).
- La **forêt aléatoire** a la meilleure précision (0,91), le meilleur F1 (0,87) et la meilleure PR-AUC (0,87), avec le même rappel que le KNN (0,83). Elle est la plus lente à entraîner (≈ 2 min), ce qui ne gêne pas l'application : la prédiction d'une transaction est immédiate.

**Modèle retenu : Forêt aléatoire, seuil 0,59.** Elle a la meilleure PR-AUC en validation (0,873) : c'est elle qui sépare le mieux les fraudes des transactions normales, et elle trouve 83 % des fraudes avec très peu de fausses alertes. Le seuil 0,59 (au lieu de 0,5) donne le meilleur F1 sur la validation.

## 4. Évaluation et application (J3)

| Mesure sur le test | Référence naïve | Forêt aléatoire (seuil 0,59) |
| --- | --- | --- |
| Accuracy | 0,998 | 0,9995 |
| Précision | 0 | 0,986 |
| Rappel | 0 | 0,726 |
| F1 | 0 | 0,836 |
| PR-AUC | 0,002 | 0,816 |
| ROC-AUC | 0,5 | 0,950 |

**Matrice de confusion (test, 56 746 transactions)** : 69 fraudes détectées, 26 fraudes ratées, 1 fausse alerte, 56 650 transactions normales bien classées.

**Lecture** : le modèle retrouve 69 des 95 fraudes du test (72,6 %) et presque toutes ses alertes sont justes (98,6 %) : une seule transaction honnête est bloquée à tort. La référence naïve a une accuracy presque identique (99,8 %) mais ne trouve aucune fraude : l'accuracy ne permet pas de juger un modèle ici.

**Erreurs** : les 26 fraudes ratées ressemblent à des transactions normales (valeurs de `V14` et `V17` moins extrêmes que celles des fraudes détectées). Baisser le seuil en attraperait davantage, mais au prix de plus de fausses alertes. Causes : peu d'exemples de fraude pour apprendre (≈ 378), variables anonymisées, données de deux jours seulement.

**Application** : https://ml-innovators-fraude.streamlit.app
- Onglet « Analyser une transaction » : exemples pré-remplis (transaction normale, fraude détectée, fraude ratée) ou saisie libre du montant et de `V1`…`V28`, bouton **Prédire**, probabilité de fraude et décision en couleur.
- Onglet « Analyser un fichier CSV » : plusieurs transactions d'un coup, contrôle des colonnes et des valeurs, résultats téléchargeables.
- Seuil d'alerte réglable dans la barre latérale ; messages clairs si un fichier manque, si les versions diffèrent ou si les données sont invalides.

**Limites** : peu de fraudes pour apprendre, données de 2013, variables anonymisées. Une alerte doit toujours être vérifiée par un analyste.

## 5. Équipe

| Membre | Rôle J1 (Données) | Rôle J2 (Modèles) | Rôle J3 (Évaluation + app) |
| --- | --- | --- | --- |
| Fatma Kallel | Modélisatrice | Évaluatrice + présentatrice | Analyste de données + documentaliste |
| Lina Masmoudi | Analyste de données + documentaliste | Modélisatrice | Évaluatrice + présentatrice |
| Sirine Daoud | Évaluatrice + présentatrice | Analyste de données + documentaliste | Modélisatrice |

## 6. Technologies

| Outil | Rôle |
| --- | --- |
| Python (version de Colab) | langage |
| pandas, numpy | chargement et manipulation des données |
| matplotlib | graphiques du notebook |
| scikit-learn | préparation (`ColumnTransformer`, `SimpleImputer`, `StandardScaler`), modèles, métriques, `Pipeline`, `FixedThresholdClassifier` |
| joblib | sauvegarde du modèle (`model.joblib`) |
| Streamlit | application web |
| Google Colab, GitHub, Streamlit Community Cloud | exécution, hébergement du code, mise en ligne |

## 7. Arborescence du dépôt

```
ml-innovators-fraude/
├── app.py                                  # application Streamlit
├── model.joblib                            # pipeline entraîné (créé par le notebook, étape 14)
├── model_info.json                         # modèle, seuil, scores, exemples (créé par le notebook)
├── requirements.txt                        # bibliothèques et versions (créé par le notebook)
├── README.md                               # ce fichier
├── Projet_Fraude_CB_ML_Innovators.ipynb    # notebook Colab exécuté, avec ses sorties
└── JOURNAL_IA.md                           # journal d'utilisation de l'IA
(creditcard.csv n'est pas dans le dépôt : 150 Mo, trop gros pour GitHub)
```

## 8. Installation et lancement en local

1. Installer Python (même version que Colab, affichée à l'étape 14 du notebook).
2. Dans le dossier du projet :
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows : .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Le navigateur s'ouvre sur http://localhost:8501.

Pour réentraîner le modèle : ouvrir le notebook dans Colab, *Exécution → Tout exécuter* (données téléchargées depuis Kaggle, ou `creditcard.csv` téléversé), puis télécharger `model.joblib`, `model_info.json` et `requirements.txt`.

## 9. Déploiement sur Streamlit Community Cloud

1. **GitHub** : *New repository* → nom `ml-innovators-fraude`, **Public** → *uploading an existing file* → glisser `app.py`, `model.joblib`, `model_info.json`, `requirements.txt`, `README.md`, le notebook, `JOURNAL_IA.md` → *Commit changes*. Vérifier que tout est **à la racine**. Ne pas envoyer `creditcard.csv`.
2. **Streamlit** : https://share.streamlit.io → *Continue with GitHub* → *Create app* → *Yup, I have an app*.
3. Repository `votre-compte/ml-innovators-fraude`, Branch `main`, Main file path `app.py`.
4. *Advanced settings* → **Python** = version de Colab (3.13) → *Save* → *Deploy* (1 à 3 minutes).
5. Tester les exemples « Transaction normale » et « Fraude détectée par le modèle », puis copier l'adresse `https://….streamlit.app` en haut de ce README.

| Problème | Cause probable | Correction |
| --- | --- | --- |
| `ModuleNotFoundError` | bibliothèque absente de `requirements.txt` | utiliser le `requirements.txt` du notebook |
| « model.joblib introuvable » | fichier oublié ou dans un sous-dossier | le téléverser à la racine |
| `InconsistentVersionWarning` ou erreur au chargement | versions de scikit-learn / numpy différentes de Colab | recopier le `requirements.txt` du notebook |
| `No matching distribution found` | version de Python trop récente | supprimer l'app et redéployer avec la version de Python de Colab |
| GitHub refuse `model.joblib` | fichier > 25 Mo | réduire `n_estimators` de la forêt et réexécuter |
| L'application « dort » | inactive depuis plusieurs jours | cliquer *Yes, get this app back up!* |

## 10. Compatibilité vérifiée

- Tous les fichiers sont lus par des chemins relatifs à `app.py` : ils doivent être à la racine du dépôt.
- Aucune donnée personnelle, clé d'API ni mot de passe dans le dépôt.
- `model.joblib` est compressé ; le notebook affiche sa taille et prévient au-delà de 25 Mo.
- Les versions de scikit-learn (1.6.1), numpy (2.4.6) et pandas (2.2.3) sont figées à celles de l'entraînement dans Colab (Python 3.13).
- Application testée en ligne : « Transaction normale » → 0,0 %, laisser passer ; « Fraude détectée par le modèle » → 94,0 %, bloquer.
- L'application n'écrit aucun fichier et n'utilise aucune base de données.
