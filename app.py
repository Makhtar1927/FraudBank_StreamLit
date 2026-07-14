import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

FICHIER_DONNEES = "scenario1_propre.csv"

# ----------------------------------------------------------------- palette (glassmorphism dark)
SURFACE = "#0d1117"
INK = "#e6edf3"
INK2 = "#c9d1d9"
MUTED = "#8b949e"
GRID = "rgba(255,255,255,0.08)"
BASELINE = "rgba(255,255,255,0.15)"
BLEU = "#58a6ff"
BLEU_CLAIR = "rgba(88,166,255,0.25)"
BLEU_FONCE = "#1f6feb"
STATUT = {"Normal": "#3fb950", "Suspect": "#d29922", "Fraude": "#f85149"}
SEQUENTIEL = ["#1f3a5f", "#1f5fa8", "#1f6feb", "#388bfd", "#58a6ff", "#79c0ff", "#a5d6ff"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK2,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "#161b22",
    "axes.facecolor": "#161b22",
})


def fmt(n):
    return f"{n:,.0f}".replace(",", " ")


def _base(figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(BASELINE)
        ax.spines[cote].set_linewidth(0.8)
    ax.tick_params(length=0, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


# ----------------------------------------------------------------- graphiques
def fig_target(df):
    ordre = [c for c in ("Normal", "Suspect", "Fraude") if c in df["Target"].unique()]
    valeurs = df["Target"].value_counts().reindex(ordre)
    fig, ax = _base((6.4, 3.6))
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines["left"].set_visible(False)
    ax.bar(range(len(ordre)), valeurs, width=0.5,
           color=[STATUT[c] for c in ordre], zorder=2)
    for i, v in enumerate(valeurs):
        ax.annotate(fmt(v), (i, v), ha="center", va="bottom",
                    fontsize=10, fontweight=500, color=INK2, xytext=(0, 4),
                    textcoords="offset points")
    ax.set_xticks(range(len(ordre)))
    ax.set_xticklabels(ordre, color=INK2, fontsize=10)
    ax.set_ylim(0, valeurs.max() * 1.15)
    fig.tight_layout()
    return fig


def fig_villes(df):
    villes = df["Localisation"].value_counts().head(10).sort_values()
    fig, ax = _base((6.4, 3.9))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.spines["bottom"].set_visible(False)
    ax.barh(villes.index, villes.values, height=0.55, color=BLEU, zorder=2)
    for i, v in enumerate(villes.values):
        ax.annotate(fmt(v), (v, i), va="center", fontsize=9,
                    color=INK2, xytext=(5, 0), textcoords="offset points")
    ax.tick_params(axis="y", labelcolor=INK2, labelsize=9.5)
    ax.set_xticks([])
    ax.set_xlim(0, villes.max() * 1.12)
    fig.tight_layout()
    return fig


def fig_boxplot(df):
    types_tx = sorted(df["Type de transaction"].astype(str).unique())
    donnees = [df.loc[(df["Type de transaction"] == t) & (df["Montant"] > 0), "Montant"]
               for t in types_tx]
    fig, ax = _base((9.6, 3.8))
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_yscale("log")
    ax.boxplot(donnees, widths=0.45, patch_artist=True,
               boxprops=dict(facecolor=BLEU_CLAIR, edgecolor=BLEU, linewidth=1.1),
               medianprops=dict(color=BLEU_FONCE, linewidth=1.8),
               whiskerprops=dict(color=BASELINE, linewidth=1),
               capprops=dict(color=BASELINE, linewidth=1),
               flierprops=dict(marker="o", markersize=3,
                               markerfacecolor=MUTED, markeredgecolor="none",
                               alpha=0.45))
    ax.set_xticklabels(types_tx, color=INK2, fontsize=10)
    ax.yaxis.set_major_formatter(lambda x, _: fmt(x))
    ax.yaxis.set_minor_formatter(lambda x, _: "")
    ax.set_ylabel("Montant (FCFA) — échelle log", fontsize=9.5)
    fig.tight_layout()
    return fig


def fig_confusion(cm, classes):
    cmap = LinearSegmentedColormap.from_list("bleu", SEQUENTIEL)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), facecolor=SURFACE)
    ax.imshow(cm, cmap=cmap)
    seuil = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            couleur = "#ffffff" if cm[i, j] > seuil else INK
            ax.text(j, i, fmt(cm[i, j]), ha="center", va="center",
                    fontsize=11, color=couleur)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, color=INK2, fontsize=9.5)
    ax.set_yticklabels(classes, color=INK2, fontsize=9.5)
    ax.set_xlabel("Prédiction", fontsize=9.5, color=INK2)
    ax.set_ylabel("Vraie valeur", fontsize=9.5, color=INK2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def fig_importance(modele, features):
    imp = pd.Series(modele.feature_importances_, index=features).sort_values()
    noms = {"Montant": "Montant", "Heure": "Heure", "Jour_semaine": "Jour de la semaine",
            "Mois": "Mois", "Localisation_enc": "Localisation",
            "Type de transaction_enc": "Type de transaction"}
    fig, ax = _base((5.6, 3.6))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.spines["bottom"].set_visible(False)
    ax.barh([noms.get(f, f) for f in imp.index], imp.values, height=0.5,
            color=BLEU, zorder=2)
    for i, v in enumerate(imp.values):
        ax.annotate(f"{v:.3f}", (v, i), va="center", fontsize=9,
                    color=INK2, xytext=(5, 0), textcoords="offset points")
    ax.set_xticks([])
    ax.set_xlim(0, imp.max() * 1.18)
    fig.tight_layout()
    return fig


def fig_probas(probas, classes):
    fig, ax = _base((6.0, 2.2))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.spines["bottom"].set_visible(False)
    couleurs = [STATUT.get(c, BLEU) for c in classes]
    ax.barh(classes, probas, height=0.5, color=couleurs, zorder=2)
    for i, v in enumerate(probas):
        ax.annotate(f"{v:.0%}", (v, i), va="center", fontsize=10,
                    fontweight=500, color=INK2, xytext=(6, 0),
                    textcoords="offset points")
    ax.tick_params(axis="y", labelcolor=INK2, labelsize=10)
    ax.set_xticks([])
    ax.set_xlim(0, 1.12)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- données et modèle
@st.cache_data
def charger_donnees():
    df = pd.read_csv(FICHIER_DONNEES)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


@st.cache_resource
def entrainer_modele(df):
    df_ml = df.copy()
    df_ml["Heure"] = df_ml["Date"].dt.hour
    df_ml["Jour_semaine"] = df_ml["Date"].dt.dayofweek
    df_ml["Mois"] = df_ml["Date"].dt.month

    encodeurs = {}
    for col in ["Localisation", "Type de transaction"]:
        le = LabelEncoder()
        df_ml[col + "_enc"] = le.fit_transform(df_ml[col].astype(str))
        encodeurs[col] = le

    le_target = LabelEncoder()
    df_ml["Target_enc"] = le_target.fit_transform(df_ml["Target"].astype(str))

    features = ["Montant", "Heure", "Jour_semaine", "Mois",
                "Localisation_enc", "Type de transaction_enc"]
    X = df_ml[features]
    y = df_ml["Target_enc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    modele = RandomForestClassifier(n_estimators=200, random_state=42,
                                    class_weight="balanced")
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)

    metriques = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "matrice": confusion_matrix(y_test, y_pred),
        "rapport": classification_report(y_test, y_pred,
                                         target_names=le_target.classes_),
        "features": features,
    }
    return modele, encodeurs, le_target, metriques


# ----------------------------------------------------------------- style
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

/* ── Fond global dégradé sombre ── */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #0f1923 40%, #111827 100%) !important;
    min-height: 100vh;
}

/* Fond de la sidebar si présente */
section[data-testid="stSidebar"] {
    background: rgba(13, 17, 23, 0.85) !important;
    border-right: 1px solid rgba(255,255,255,0.06);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(13, 17, 23, 0.6) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255,255,255,0.05);
}

.block-container { padding-top: 2.4rem; max-width: 1180px; }

/* ── Hero ── */
.hero { margin-bottom: 1rem; }
.hero h1 {
    font-size: 1.85rem; font-weight: 700;
    background: linear-gradient(90deg, #e6edf3 0%, #79c0ff 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em; margin: 0;
}
.hero p { color: #8b949e; margin: 0.3rem 0 0 0; font-size: 0.95rem; }
.hero .puce {
    display: inline-block;
    background: rgba(88,166,255,0.15);
    color: #79c0ff;
    border: 1px solid rgba(88,166,255,0.3);
    border-radius: 100px; padding: 2px 14px;
    font-size: 0.78rem; font-weight: 600;
    margin-left: 10px; vertical-align: 3px;
}

/* ── Cartes glassmorphism ── */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(22, 27, 34, 0.65) !important;
    backdrop-filter: blur(16px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(16px) saturate(160%) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 18px !important;
    box-shadow:
        0 4px 24px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255,255,255,0.06) !important;
    transition: box-shadow 0.25s ease, border-color 0.25s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(88, 166, 255, 0.2) !important;
    box-shadow:
        0 6px 32px rgba(0, 0, 0, 0.5),
        0 0 0 1px rgba(88,166,255,0.1),
        inset 0 1px 0 rgba(255,255,255,0.08) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div > div[data-testid="stVerticalBlock"] {
    padding: 0.5rem 0.6rem;
}

.card-titre {
    font-size: 0.95rem; font-weight: 600;
    color: #e6edf3;
    margin: 0 0 0.1rem 0.2rem;
}
.card-sous-titre {
    font-size: 0.8rem; color: #6e7681;
    margin: -2px 0 0.4rem 0.2rem;
}

/* ── Métriques ── */
[data-testid="stMetric"] {
    background: rgba(22, 27, 34, 0.7) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 16px 22px 14px 22px !important;
    box-shadow: 0 2px 16px rgba(0,0,0,0.35) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 24px rgba(0,0,0,0.5), 0 0 0 1px rgba(88,166,255,0.15) !important;
}
[data-testid="stMetricLabel"] p { color: #8b949e !important; font-size: 0.82rem !important; }
[data-testid="stMetricValue"] { color: #e6edf3 !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { color: #3fb950 !important; }

/* ── Onglets ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    height: 44px; padding: 0 20px;
    color: #8b949e; font-weight: 500;
    background: transparent;
    border-radius: 8px 8px 0 0;
    transition: color 0.2s ease, background 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: #c9d1d9; background: rgba(255,255,255,0.04); }
.stTabs [aria-selected="true"] { color: #58a6ff !important; }
.stTabs [data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, #1f6feb, #58a6ff) !important;
    height: 2px; border-radius: 2px 2px 0 0;
}
.stTabs [data-baseweb="tab-border"] { background: transparent !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* ── Boutons ── */
.stFormSubmitButton button, .stButton button {
    background: linear-gradient(135deg, #1f6feb 0%, #58a6ff 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 100px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em;
    box-shadow: 0 2px 12px rgba(31, 111, 235, 0.4) !important;
    transition: all 0.2s ease !important;
}
.stFormSubmitButton button:hover, .stButton button:hover {
    background: linear-gradient(135deg, #388bfd 0%, #79c0ff 100%) !important;
    box-shadow: 0 4px 20px rgba(88, 166, 255, 0.55) !important;
    transform: translateY(-1px);
}
[data-testid="stForm"] { border: none !important; padding: 0 !important; }

/* ── Inputs ── */
[data-testid="stTextInput"] input,
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background: rgba(22, 27, 34, 0.8) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e6edf3 !important;
    transition: border-color 0.2s ease;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
    border-color: rgba(88,166,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.12) !important;
}

/* ── Slider ── */
[data-testid="stSlider"] [role="slider"] {
    background: #58a6ff !important;
    box-shadow: 0 0 8px rgba(88,166,255,0.6) !important;
}

/* ── Résultat de prédiction ── */
.resultat {
    border-radius: 12px;
    padding: 16px 20px;
    font-weight: 600;
    font-size: 1.02rem;
    margin: 0.5rem 0 0.9rem 0;
    backdrop-filter: blur(8px);
    letter-spacing: 0.01em;
}
.resultat.normal  {
    background: rgba(63, 185, 80, 0.12);
    color: #3fb950;
    border: 1px solid rgba(63,185,80,0.3);
    box-shadow: 0 0 20px rgba(63,185,80,0.1);
}
.resultat.suspect {
    background: rgba(210, 153, 34, 0.12);
    color: #d29922;
    border: 1px solid rgba(210,153,34,0.3);
    box-shadow: 0 0 20px rgba(210,153,34,0.1);
}
.resultat.fraude  {
    background: rgba(248, 81, 73, 0.12);
    color: #f85149;
    border: 1px solid rgba(248,81,73,0.3);
    box-shadow: 0 0 20px rgba(248,81,73,0.1);
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.06);
}

/* ── Code block ── */
.stCode {
    background: rgba(13,17,23,0.9) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(255,255,255,0.1);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(88,166,255,0.3); }
</style>
"""


def carte_titre(titre, sous_titre=None):
    st.markdown(f'<p class="card-titre">{titre}</p>', unsafe_allow_html=True)
    if sous_titre:
        st.markdown(f'<p class="card-sous-titre">{sous_titre}</p>',
                    unsafe_allow_html=True)


# ----------------------------------------------------------------- page
def main():
    st.set_page_config(page_title="Détection de fraude bancaire",
                       page_icon="🛡", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    df = charger_donnees()
    modele, encodeurs, le_target, metriques = entrainer_modele(df)

    st.markdown(
        '<div class="hero"><h1>Détection de fraude bancaire'
        '<span class="puce">Random Forest</span></h1>'
        '<p>Transactions bancaires sénégalaises — Scénario 1</p></div>',
        unsafe_allow_html=True)

    onglet_donnees, onglet_modele, onglet_prediction = st.tabs(
        ["Données", "Modèle", "Prédiction"])

    # ------------------------------------------------------------- Données
    with onglet_donnees:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions", fmt(len(df)))
        c2.metric("Fraudes", fmt((df["Target"] == "Fraude").sum()))
        c3.metric("Villes", df["Localisation"].nunique())
        c4.metric("Montant moyen", fmt(df["Montant"].mean()) + " FCFA")

        st.write("")
        gauche, droite = st.columns(2)
        with gauche, st.container(border=True):
            carte_titre("Répartition des transactions",
                        "Statut attribué à chaque opération")
            st.pyplot(fig_target(df), use_container_width=True)
        with droite, st.container(border=True):
            carte_titre("Top 10 des localisations",
                        "Nombre de transactions par ville")
            st.pyplot(fig_villes(df), use_container_width=True)

        with st.container(border=True):
            carte_titre("Montants par type de transaction",
                        "Distribution en FCFA — les points isolés sont des montants extrêmes")
            st.pyplot(fig_boxplot(df), use_container_width=True)

        with st.container(border=True):
            carte_titre("Aperçu des données", f"{fmt(len(df))} lignes après nettoyage")
            st.dataframe(df.head(100), height=280)

    # ------------------------------------------------------------- Modèle
    with onglet_modele:
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{metriques['accuracy']:.1%}")
        c2.metric("F1-macro", f"{metriques['f1_macro']:.3f}")
        c3.metric("Données de test", fmt(metriques["matrice"].sum()))

        st.write("")
        gauche, droite = st.columns(2)
        with gauche, st.container(border=True):
            carte_titre("Matrice de confusion",
                        "La diagonale contient les prédictions correctes")
            st.pyplot(fig_confusion(metriques["matrice"], le_target.classes_),
                      use_container_width=True)
        with droite, st.container(border=True):
            carte_titre("Importance des variables",
                        "Contribution de chaque variable à la décision")
            st.pyplot(fig_importance(modele, metriques["features"]),
                      use_container_width=True)

        with st.container(border=True):
            carte_titre("Rapport de classification",
                        "Precision : fiabilité des alertes — Recall : taux de détection")
            st.code(metriques["rapport"], language=None)

    # ------------------------------------------------------------- Prédiction
    with onglet_prediction:
        gauche, droite = st.columns([5, 4])

        with gauche, st.container(border=True):
            carte_titre("Simuler une transaction",
                        "Le modèle évalue le risque de la transaction saisie")
            with st.form("formulaire"):
                montant = st.number_input("Montant (FCFA)", min_value=0.0,
                                          value=50000.0, step=1000.0)
                ville = st.selectbox("Localisation",
                                     sorted(df["Localisation"].astype(str).unique()))
                type_tx = st.selectbox("Type de transaction",
                                       sorted(df["Type de transaction"].astype(str).unique()))
                heure = st.slider("Heure", 0, 23, 12)
                jours = ["Lundi", "Mardi", "Mercredi", "Jeudi",
                         "Vendredi", "Samedi", "Dimanche"]
                jour = st.selectbox("Jour de la semaine", jours)
                mois = st.slider("Mois", 1, 12, 6)
                envoyer = st.form_submit_button("Évaluer la transaction")

        with droite:
            if envoyer:
                entree = pd.DataFrame([{
                    "Montant": montant,
                    "Heure": heure,
                    "Jour_semaine": jours.index(jour),
                    "Mois": mois,
                    "Localisation_enc": encodeurs["Localisation"].transform([ville])[0],
                    "Type de transaction_enc":
                        encodeurs["Type de transaction"].transform([type_tx])[0],
                }])
                prediction = le_target.classes_[modele.predict(entree)[0]]
                probas = modele.predict_proba(entree)[0]

                with st.container(border=True):
                    carte_titre("Résultat")
                    classe_css = prediction.lower()
                    st.markdown(
                        f'<div class="resultat {classe_css}">'
                        f'Transaction classée : {prediction}</div>',
                        unsafe_allow_html=True)
                    st.pyplot(fig_probas(probas, list(le_target.classes_)),
                              use_container_width=True)
            else:
                with st.container(border=True):
                    carte_titre("Résultat")
                    st.markdown(
                        '<p class="card-sous-titre">Renseignez la transaction '
                        'puis cliquez sur « Évaluer la transaction ».</p>',
                        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
