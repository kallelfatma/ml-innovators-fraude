# =============================================================================
# Application Streamlit · ML Innovators · Sujet 16 : fraude à la carte bancaire
# -----------------------------------------------------------------------------
# Fichiers lus (à la racine du dépôt GitHub, à côté de ce fichier) :
#   - model.joblib     : Pipeline complet (imputation + log + échelle + modèle + seuil)
#   - model_info.json  : nom du modèle, seuil, scores sur le test, colonnes, exemples
#                        (facultatif : l'application fonctionne sans lui)
# Lancer en local : streamlit run app.py
# =============================================================================
import io
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Chemins et valeurs par défaut -------------------------------------------
DOSSIER = Path(__file__).parent
CHEMIN_MODELE = DOSSIER / "model.joblib"
CHEMIN_INFOS = DOSSIER / "model_info.json"
COLONNES_PAR_DEFAUT = [f"V{i}" for i in range(1, 29)] + ["Amount"]
MONTANT_MAX = 100_000.0

# --- Configuration de la page (doit être le premier appel Streamlit) ---------
st.set_page_config(page_title="Détection de fraude CB", page_icon="💳", layout="wide")

# --- Style : en-tête en dégradé, cartes de résultat colorées -----------------
st.markdown(
    """
    <style>
    .entete {background: linear-gradient(120deg, #0f2a4a 0%, #1f5f99 60%, #2f8fce 100%);
             color: #ffffff; padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;}
    .entete h1 {color: #ffffff; margin: 0; font-size: 2rem;}
    .entete p {color: #dbe9f7; margin: .4rem 0 0 0; font-size: 1.02rem;}
    .carte {padding: 1.2rem 1.5rem; border-radius: 14px; margin: .6rem 0 1rem 0;
            border-left: 8px solid; color: #1b1b1b;}
    .carte h3 {margin: 0 0 .3rem 0; color: #1b1b1b;}
    .carte p {margin: 0; color: #333333;}
    .carte-alerte {background: #fdecea; border-color: #d93025;}
    .carte-ok {background: #e6f4ea; border-color: #188038;}
    div[data-testid="stMetric"] {background: rgba(127,127,127,.08); border-radius: 12px; padding: .6rem .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Chargement du modèle et des informations (mis en cache) ------------------
@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele(chemin: str):
    """Charge model.joblib et récupère les avertissements de version éventuels."""
    with warnings.catch_warnings(record=True) as alertes:
        warnings.simplefilter("always")
        modele = joblib.load(chemin)
    messages = [str(a.message) for a in alertes if "version" in str(a.message).lower()]
    return modele, messages


@st.cache_data
def charger_infos(chemin: str) -> dict:
    """Lit model_info.json ; renvoie un dictionnaire vide s'il manque ou s'il est illisible."""
    try:
        return json.loads(Path(chemin).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def predire(modele, donnees: pd.DataFrame) -> np.ndarray:
    """Probabilité de fraude (colonne 1 de predict_proba) pour chaque ligne."""
    return modele.predict_proba(donnees)[:, 1]


# --- En-tête -----------------------------------------------------------------
st.markdown(
    """
    <div class="entete">
      <h1>💳 Détection de fraude à la carte bancaire</h1>
      <p>Aide à la décision pour le service anti-fraude : pour chaque transaction, le modèle
      estime la probabilité de fraude et propose de la <b>laisser passer</b> ou de la
      <b>bloquer pour vérification</b> (SMS, appel au client).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Gestion des erreurs de chargement : on arrête proprement ----------------
if not CHEMIN_MODELE.exists():
    st.error(
        "**Fichier `model.joblib` introuvable.** Exécutez le notebook jusqu'à l'étape 14, "
        "téléchargez `model.joblib` et placez-le **à la racine** du dépôt, à côté de `app.py`."
    )
    st.stop()

try:
    modele, alertes_version = charger_modele(str(CHEMIN_MODELE))
except Exception as erreur:  # fichier abîmé, versions incompatibles, etc.
    st.error(
        f"**Impossible de charger le modèle** : `{type(erreur).__name__}: {erreur}`\n\n"
        "Cause la plus fréquente : la version de scikit-learn ou de numpy de `requirements.txt` "
        "n'est pas celle de Colab. Recopiez le `requirements.txt` produit par le notebook."
    )
    st.stop()

if not hasattr(modele, "predict_proba"):
    st.error("Le modèle chargé ne fournit pas de probabilités (`predict_proba`) : vérifiez `model.joblib`.")
    st.stop()

infos = charger_infos(str(CHEMIN_INFOS))
COLONNES = infos.get("colonnes") or COLONNES_PAR_DEFAUT
COLONNES_V = [c for c in COLONNES if c != "Amount"]
SEUIL_MODELE = float(getattr(modele, "threshold", infos.get("seuil", 0.5)))
EXEMPLES = infos.get("exemples", {})

for message in alertes_version:
    st.warning(f"Avertissement de version : {message}")

# --- Barre latérale : modèle, seuil réglable, scores -------------------------
with st.sidebar:
    st.header("⚙️ Réglages")
    st.write(f"**Modèle** : {infos.get('modele', type(modele).__name__)}")
    seuil = st.slider(
        "Seuil d'alerte",
        min_value=0.01, max_value=0.99, value=round(min(max(SEUIL_MODELE, 0.01), 0.99), 2), step=0.01,
        help="Une transaction est signalée si sa probabilité de fraude est supérieure ou égale au seuil. "
             "Plus bas : plus de fraudes trouvées, mais plus de fausses alertes.",
    )
    st.caption(f"Seuil choisi pendant l'entraînement : {SEUIL_MODELE:.2f}")

    metriques = infos.get("metriques_test")
    if metriques:
        st.subheader("📊 Scores sur le test")
        c1, c2 = st.columns(2)
        c1.metric("Rappel", f"{metriques.get('rappel', 0):.1%}", help="Part des fraudes trouvées")
        c2.metric("Précision", f"{metriques.get('précision', 0):.1%}", help="Part des alertes justes")
        c1.metric("F1", f"{metriques.get('F1', 0):.3f}")
        c2.metric("PR-AUC", f"{metriques.get('PR-AUC', 0):.3f}")
    else:
        st.info("`model_info.json` absent : les scores ne sont pas affichés.")


def afficher_decision(proba: float, seuil_: float) -> None:
    """Carte colorée + indicateurs pour une transaction."""
    alerte = proba >= seuil_
    if alerte:
        st.markdown(
            f"""<div class="carte carte-alerte"><h3>🚨 Transaction suspecte : bloquer et vérifier</h3>
            <p>Probabilité de fraude <b>{proba:.1%}</b>, supérieure ou égale au seuil de {seuil_:.0%}.
            Contacter le client (SMS ou appel) avant d'accepter la transaction.</p></div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""<div class="carte carte-ok"><h3>✅ Transaction jugée normale : la laisser passer</h3>
            <p>Probabilité de fraude <b>{proba:.1%}</b>, inférieure au seuil de {seuil_:.0%}.</p></div>""",
            unsafe_allow_html=True,
        )
    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilité de fraude", f"{proba:.1%}")
    m2.metric("Seuil d'alerte", f"{seuil_:.0%}")
    m3.metric("Décision", "Bloquer" if alerte else "Laisser passer")
    st.progress(float(min(max(proba, 0.0), 1.0)), text="Probabilité de fraude")


def analyser_csv(fichier) -> None:
    """Lit le CSV, contrôle les colonnes et les valeurs, prédit et affiche le tableau des résultats."""
    try:
        brut = pd.read_csv(fichier)
    except Exception as erreur:
        st.error(f"Fichier illisible : `{erreur}`. Vérifiez qu'il s'agit bien d'un CSV séparé par des virgules.")
        return
    manquantes = [c for c in COLONNES if c not in brut.columns]
    if brut.empty:
        st.error("Le fichier ne contient aucune ligne.")
        return
    if manquantes:
        st.error(f"Colonnes manquantes : {', '.join(manquantes)}")
        return

    # Conversion en nombres : texte → valeur manquante ; montants négatifs → valeur manquante
    donnees = brut[COLONNES].apply(pd.to_numeric, errors="coerce")
    donnees = donnees.replace([np.inf, -np.inf], np.nan)
    negatifs = donnees["Amount"] < 0
    if negatifs.any():
        st.warning(f"{int(negatifs.sum())} montant(s) négatif(s) remplacé(s) par une valeur manquante.")
        donnees.loc[negatifs, "Amount"] = np.nan
    n_vides = int(donnees.isna().sum().sum())
    if n_vides:
        st.warning(
            f"{n_vides} valeur(s) manquante(s) ou non numérique(s) : elles sont remplacées par la "
            "médiane de l'entraînement (SimpleImputer du pipeline)."
        )
    try:
        probas = predire(modele, donnees)
    except Exception as erreur:
        st.error(f"Erreur pendant la prédiction : `{type(erreur).__name__}: {erreur}`")
        return

    sortie = brut.copy()
    sortie["proba_fraude"] = probas.round(4)
    sortie["decision"] = np.where(probas >= seuil, "Bloquer / vérifier", "Laisser passer")
    n_alertes = int((probas >= seuil).sum())

    k1, k2, k3 = st.columns(3)
    k1.metric("Transactions analysées", f"{len(sortie):,}".replace(",", " "))
    k2.metric("À vérifier", f"{n_alertes:,}".replace(",", " "))
    k3.metric("Part d'alertes", f"{n_alertes / len(sortie):.2%}")

    # Si la vraie classe est fournie, on compare les alertes aux vraies fraudes
    if "Class" in brut.columns and set(pd.unique(brut["Class"].dropna())) <= {0, 1}:
        vraies = brut["Class"].fillna(0).astype(int).to_numpy() == 1
        alertes = probas >= seuil
        st.info(
            f"Colonne `Class` trouvée : **{int((vraies & alertes).sum())} fraude(s) détectée(s) sur "
            f"{int(vraies.sum())}**, {int((~vraies & alertes).sum())} fausse(s) alerte(s) au seuil de {seuil:.0%}."
        )

    st.dataframe(
        sortie.sort_values("proba_fraude", ascending=False),
        use_container_width=True, hide_index=True,
        column_config={"proba_fraude": st.column_config.ProgressColumn(
            "Probabilité de fraude", min_value=0.0, max_value=1.0, format="%.3f")},
    )
    tampon = io.StringIO()
    sortie.to_csv(tampon, index=False)
    st.download_button("⬇️ Télécharger les résultats", tampon.getvalue().encode("utf-8"),
                       file_name="resultats_fraude.csv", mime="text/csv")


onglet_une, onglet_csv, onglet_info = st.tabs(
    ["🔍 Analyser une transaction", "📂 Analyser un fichier CSV", "ℹ️ À propos"]
)

# =============================================================================
# Onglet 1 : une transaction (formulaire)
# =============================================================================
with onglet_une:
    options = list(EXEMPLES) + ["Saisie libre"]
    choix = st.selectbox(
        "Partir d'un exemple (valeurs pré-remplies) ou d'une saisie libre",
        options,
        help="Les exemples viennent du jeu de test : vous pouvez ensuite modifier chaque valeur.",
    )
    valeurs = EXEMPLES.get(choix, {})

    with st.form(f"formulaire-{choix}"):
        col_montant, col_aide = st.columns([1, 2])
        montant = col_montant.number_input(
            "Montant de la transaction (€)",
            min_value=0.0, max_value=MONTANT_MAX,
            value=float(min(max(valeurs.get("Amount", 50.0), 0.0), MONTANT_MAX)),
            step=1.0, format="%.2f",
        )
        col_aide.info(
            "`V1` à `V28` sont des variables **anonymisées** par la banque (ACP). "
            "Elles sont pré-remplies avec l'exemple choisi ; laissées à 0, elles valent une "
            "transaction « moyenne »."
        )
        saisies = {}
        with st.expander("Variables V1 à V28", expanded=(choix == "Saisie libre")):
            grille = st.columns(4)
            for i, nom in enumerate(COLONNES_V):
                saisies[nom] = grille[i % 4].number_input(
                    nom, value=float(valeurs.get(nom, 0.0)), format="%.4f",
                    min_value=-100.0, max_value=100.0,
                )
        envoye = st.form_submit_button("🔎 Prédire", type="primary", use_container_width=True)

    if envoye:
        ligne = pd.DataFrame([{**saisies, "Amount": montant}])[COLONNES]
        if not np.isfinite(ligne.to_numpy(dtype=float)).all():
            st.error("Une valeur saisie n'est pas un nombre valide.")
        else:
            try:
                st.session_state["resultat"] = {"proba": float(predire(modele, ligne)[0]), "exemple": choix}
            except Exception as erreur:
                st.session_state.pop("resultat", None)
                st.error(f"Erreur pendant la prédiction : `{type(erreur).__name__}: {erreur}`")

    # Le résultat est gardé en mémoire : il reste affiché et suit le seuil de la barre latérale
    resultat = st.session_state.get("resultat")
    if resultat:
        st.subheader("Résultat")
        st.caption(f"Transaction analysée : {resultat['exemple']}")
        afficher_decision(resultat["proba"], seuil)

# =============================================================================
# Onglet 2 : un fichier CSV (plusieurs transactions)
# =============================================================================
with onglet_csv:
    st.write(
        f"Le fichier doit contenir les colonnes **`{COLONNES[0]}` … `{COLONNES[-2]}` et `Amount`** "
        "(séparateur virgule). Les colonnes en plus (`Time`, `Class`…) sont ignorées ; si `Class` "
        "est présente, l'application compare ses alertes aux vraies fraudes."
    )
    if EXEMPLES:
        modele_csv = pd.DataFrame(list(EXEMPLES.values()))[COLONNES]
        st.download_button(
            "⬇️ Télécharger un fichier d'exemple", modele_csv.to_csv(index=False).encode("utf-8"),
            file_name="exemple_transactions.csv", mime="text/csv",
        )

    fichier = st.file_uploader("Choisir un fichier CSV", type=["csv"])
    if fichier is not None:
        analyser_csv(fichier)

# =============================================================================
# Onglet 3 : à propos
# =============================================================================
with onglet_info:
    st.markdown(
        f"""
**Objectif** : aider le service anti-fraude à décider, transaction par transaction, de laisser passer
ou de bloquer pour vérification. Classification binaire très déséquilibrée (0,17 % de fraudes).

**Données** : *Credit Card Fraud Detection* (Worldline et ULB, Kaggle, licence ODbL) : 284 807
transactions de cartes européennes sur deux jours de septembre 2013, dont 492 fraudes.

**Entrées du modèle** : `Amount` (montant en euros) et `V1` à `V28` (variables anonymisées par ACP).
`Time` est exclue. **Cible** : `Class` (1 = fraude).

**Calcul** : la transaction passe dans le pipeline enregistré (valeur manquante → médiane,
`log(1 + montant)`, mise à l'échelle), puis le modèle **{infos.get('modele', 'retenu')}** donne une
probabilité de fraude. Si elle atteint le seuil, l'application conseille de bloquer.

**Limites** : peu de fraudes pour apprendre, données de 2013, variables anonymisées donc décision
difficile à expliquer. **Une alerte doit toujours être vérifiée par un analyste.**

*Projet ML Innovators (Fatma Kallel, Lina Masmoudi, Sirine Daoud), L3 GLSI, IIT Sfax.*
        """
    )
    if infos.get("versions"):
        st.caption("Versions d'entraînement : " + " · ".join(f"{k} {v}" for k, v in infos["versions"].items()))

st.divider()
st.caption("ML Innovators · Outil pédagogique d'aide à la décision : ne remplace pas la vérification humaine.")
