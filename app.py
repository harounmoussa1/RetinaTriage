"""
Démonstration : système neuro-flou explicable d'aide au diagnostic de la rétinopathie diabétique.

Lancement (depuis la racine du projet) :   streamlit run app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fuzzy_system import FuzzyPriority, VAR_NAMES, plot_memberships, plot_surface  # noqa: E402
from gradcam import compute_gradcam  # noqa: E402
from model import RetinaModel  # noqa: E402
from preprocessing import load_rgb, load_rgb_bytes  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
LABEL_STYLE = {
    "Contrôle annuel": ("#2e7d32", "Pas de signe inquiétant : dépistage habituel dans un an."),
    "Contrôle rapproché": ("#ef6c00", "À revoir dans les prochains mois par un ophtalmologue."),
    "Consultation urgente": ("#c62828", "À adresser rapidement à un ophtalmologue."),
}

st.set_page_config(page_title="Rétinopathie diabétique — neuro-flou", page_icon="👁️", layout="wide")


# ---------------------------------------------------------------------------
# Ressources chargées une seule fois
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model():
    return RetinaModel(ROOT / "models")


@st.cache_resource
def get_fuzzy():
    return FuzzyPriority()


@st.cache_data(show_spinner="Calcul de la surface de décision…")
def surface_png(age: int) -> bytes:
    import io

    fig = plot_surface(get_fuzzy(), ages=(age,), n=31)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Barre latérale : entrées (EF1, EF3)
# ---------------------------------------------------------------------------
st.sidebar.title("Patient")
samples = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) \
    if SAMPLES_DIR.exists() else []

source = st.sidebar.radio("Image du fond d'œil", ["Téléverser une image", "Exemple"] if samples
                          else ["Téléverser une image"])
raw, image_name = None, None
if source == "Exemple":
    choice = st.sidebar.selectbox("Exemple", samples, format_func=lambda p: p.stem)
    raw, image_name = load_rgb(choice), choice.stem
else:
    upload = st.sidebar.file_uploader("Image JPEG ou PNG", type=["png", "jpg", "jpeg"])
    if upload is not None:
        try:
            raw, image_name = load_rgb_bytes(upload.getvalue()), upload.name
        except ValueError as err:
            st.sidebar.error(str(err))

age = st.sidebar.slider("Ancienneté du diabète (années)", 0, 30, 10,
                        help="Non présente dans les images : saisie par le médecin.")
show_cam = st.sidebar.checkbox("Afficher la carte Grad-CAM", value=True)

st.sidebar.divider()
model = get_model()
cfg = model.config
st.sidebar.caption(f"Modèle : {cfg['model_name']} ({cfg['img_size']} px)  \n"
                   f"Test : kappa {cfg['test_qwk']:.3f} · exactitude {cfg['test_acc']:.1%}")

# ---------------------------------------------------------------------------
# En-tête
# ---------------------------------------------------------------------------
st.title("Aide au diagnostic de la rétinopathie diabétique")
st.caption("CNN (EfficientNet) + système d'inférence flou de Mamdani · ENISo — Logique floue et réseaux de neurones")
st.warning("Outil pédagogique d'aide à la décision : il ne remplace pas le diagnostic d'un ophtalmologue.",
           icon="⚠️")

tab_diag, tab_fuzzy, tab_about = st.tabs(["Diagnostic", "Système flou", "À propos"])
fuzzy = get_fuzzy()

# ---------------------------------------------------------------------------
# Onglet 1 : diagnostic (EF2, EF4, EF5)
# ---------------------------------------------------------------------------
with tab_diag:
    if raw is None:
        st.info("Choisissez une image du fond d'œil dans la barre latérale pour lancer l'analyse.")
    else:
        pred = model.predict(raw)
        result = fuzzy.infer(pred.S, pred.C, age)
        color, advice = LABEL_STYLE[result.label]

        col_img, col_cnn, col_prio = st.columns([1.25, 1, 1], gap="large")

        with col_img:
            st.subheader("Image")
            if show_cam:
                _, overlay = compute_gradcam(model, pred)
                c1, c2 = st.columns(2)
                c1.image(pred.image, caption="Après prétraitement", width="stretch")
                c2.image(overlay, caption=f"Grad-CAM (grade {pred.grade})", width="stretch")
                st.caption("Zones chaudes (rouge) : régions qui ont le plus pesé dans la décision du CNN.")
            else:
                st.image(pred.image, caption="Après prétraitement", width="stretch")
            st.caption(f"{image_name} · analyse en {pred.seconds:.2f} s")

        with col_cnn:
            st.subheader("Réseau de neurones")
            st.metric("Grade prédit", model.class_names[pred.grade])
            probs = pd.DataFrame({"Probabilité": pred.probs},
                                 index=[n.replace(" - ", " · ") for n in model.class_names])  # "0 · Pas de RD"…
            st.bar_chart(probs, horizontal=True, height=210, color="#3b6ea5")
            m1, m2 = st.columns(2)
            m1.metric("Sévérité S", f"{pred.S:.2f} / 4", help="S = Σ k·p_k : grade moyen pondéré par les probabilités.")
            m2.metric("Confiance C", f"{pred.C:.0%}", help="C = max p_k : probabilité du grade le plus probable.")

        with col_prio:
            st.subheader("Prise en charge")
            st.markdown(
                f"""<div style="border-left:8px solid {color};padding:0.8rem 1rem;border-radius:6px;
                background:{color}14;margin-bottom:0.6rem">
                <div style="font-size:0.9rem;opacity:0.8">Priorité (système flou)</div>
                <div style="font-size:2.2rem;font-weight:700;color:{color}">{result.priority:.0f} / 100</div>
                <div style="font-size:1.25rem;font-weight:600;color:{color}">{result.label}</div>
                <div style="font-size:0.9rem;margin-top:0.3rem">{advice}</div></div>""",
                unsafe_allow_html=True)
            st.progress(result.priority / 100)
            st.caption(f"Ancienneté du diabète prise en compte : {age} ans")

        st.divider()
        col_rules, col_mu = st.columns([1.6, 1], gap="large")

        with col_rules:
            st.subheader("Pourquoi cette priorité ? Règles activées")
            for r in result.active_rules:
                condition, conclusion = r.text.split(" ALORS ")
                st.progress(r.strength, text=f"**Règle {r.number}** · force **{r.strength:.2f}** — "
                                             f"{condition} ALORS **{conclusion}**")
            st.caption("Force = degré de vérité de la règle (minimum des degrés de ses conditions). "
                       "La priorité finale combine toutes les règles actives (centre de gravité).")

        with col_mu:
            st.subheader("Degrés d'appartenance")
            for var, value, fmt in (("S", pred.S, "{:.2f}"), ("C", pred.C, "{:.2f}"), ("A", age, "{} ans")):
                degrees = {t: d for t, d in result.memberships[var].items() if d > 0}
                parts = " · ".join(f"**{t}** {d:.2f}" for t, d in degrees.items())
                st.markdown(f"{VAR_NAMES[var].capitalize()} = {fmt.format(value)} → {parts}")

# ---------------------------------------------------------------------------
# Onglet 2 : système flou (EF6)
# ---------------------------------------------------------------------------
with tab_fuzzy:
    st.subheader("Fonctions d'appartenance")
    if raw is not None:
        st.caption("Traits pointillés : valeurs de l'image analysée. Zone grise : sortie agrégée avant défuzzification.")
        fig = plot_memberships(fuzzy, result)
    else:
        fig = plot_memberships(fuzzy)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader(f"Surface de décision pour une ancienneté de {age} ans")
    st.image(surface_png(age), width=720)
    st.caption("Priorité P en fonction de la sévérité S et de la confiance C. "
               "Changez l'ancienneté dans la barre latérale pour voir la surface se déplacer.")

    st.subheader("Base de règles")
    st.dataframe(pd.DataFrame([{"N°": i, "Sévérité S": s, "Confiance C": c, "Ancienneté A": a,
                                "Priorité": p, "Origine": o}
                               for i, (s, c, a, p, o) in enumerate(fuzzy.rules, start=1)]),
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Onglet 3 : à propos
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
**Chaîne de traitement**
1. **Prétraitement** : recadrage de la rétine, mise au carré, {cfg['img_size']} × {cfg['img_size']} px, CLAHE.
2. **CNN** ({cfg['model_name']}, apprentissage par transfert sur APTOS 2019) : probabilités des 5 grades,
   puis **S** = Σ k·p_k (sévérité attendue) et **C** = max p_k (confiance).
3. **Système flou de Mamdani** : S, C et l'ancienneté du diabète A → priorité P sur 100
   (ET = min, agrégation = max, défuzzification par centre de gravité).
4. **Grad-CAM** : zones de l'image qui ont influencé le CNN.

**Performances du CNN sur l'ensemble de test** : kappa quadratique pondéré {cfg['test_qwk']:.3f},
exactitude {cfg['test_acc']:.1%}.

**Limites** : l'ancienneté du diabète est saisie à la main ; un seul jeu de données ; aucune validation clinique.

*Haroun Moussa, Helmi Soudana — ENISo, 2026–2027.*
""")
