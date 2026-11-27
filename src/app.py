"""POINT 5 DE L'ENONCE : l'interface Streamlit.

Lancer (depuis la racine du projet) :
    streamlit run src/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from config import DOSSIER_IMAGES, DOSSIER_PDF, TOP_K
from etape1_extraction import extraire
from etape2_decoupage import decouper
from etape3_indexation import indexer, preparer_embeddings
from etape4a_images_clip import indexer_images
from etape4b_descriptions import ajouter_descriptions, decrire_images
from etape5_rag import preparer_chercheur, repondre
from etape6_agent import creer_agent, demander

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")


@st.cache_resource(show_spinner="Chargement du modele d'embeddings BGE-M3...")
def embeddings():
    return preparer_embeddings()


@st.cache_resource(show_spinner="Preparation de l'agent LangChain...")
def agent():
    embeddings()
    return creer_agent()


@st.cache_resource(show_spinner="Ouverture de l'index...")
def chercheur():
    embeddings()
    return preparer_chercheur(TOP_K)


def indexer_pdf(fichier, avec_descriptions: bool) -> None:
    """Le pipeline complet (etapes 1 a 4) lance sur le PDF charge par l'utilisateur."""
    DOSSIER_PDF.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_PDF / fichier.name
    chemin.write_bytes(fichier.getvalue())

    with st.status(f"Indexation de {fichier.name}...", expanded=True) as statut:
        st.write("1/4 — Extraction du texte, des images et des tableaux...")
        pages = extraire(chemin, DOSSIER_IMAGES / chemin.stem)
        st.write(f"     {len(pages)} pages, {sum(len(p['images']) for p in pages)} images, "
                 f"{sum(len(p['tableaux']) for p in pages)} tableaux")

        st.write("2/4 — Decoupage en passages...")
        passages = decouper(pages, source=fichier.name)
        st.write(f"     {len(passages)} passages")

        st.write("3/4 — Embeddings et stockage dans PGVector...")
        embeddings()
        indexer(passages)

        st.write("4/4 — Indexation des images avec CLIP...")
        nb = indexer_images(pages, source=fichier.name)
        st.write(f"     {nb} images")

        if avec_descriptions:
            st.write("Bonus — Description des figures par le modele de vision (patience)...")
            ajouter_descriptions(decrire_images(pages), source=fichier.name)

        statut.update(label=f"{fichier.name} est indexe.", state="complete")


# ---------------------------- Barre laterale ----------------------------
with st.sidebar:
    st.header("📄 Document")
    fichier = st.file_uploader("Charger un PDF", type="pdf")
    avec_desc = st.checkbox("Decrire les figures (modele de vision)", value=False,
                            help="Rend les schemas interrogeables par leur contenu. "
                                 "Prend plusieurs minutes.")
    if fichier and st.button("Indexer ce PDF", type="primary"):
        indexer_pdf(fichier, avec_desc)
        st.success("Indexation terminee.")

    st.divider()
    st.header("⚙️ Mode")
    mode_agent = st.toggle(
        "Mode agent (LangChain)", value=True,
        help="L'agent choisit lui-meme ses outils : texte, tableaux, schemas ou CLIP. "
             "Desactive = RAG simple de l'etape 5.")

    st.divider()
    st.caption("Les reponses proviennent uniquement du document indexe. "
               "Le systeme ne pilote aucun equipement.")

# ---------------------------- Zone principale ----------------------------
st.title("🔧 MaintiDoc")
st.caption("Assistant documentaire — reponses fondees sur le document, avec la page de chaque source.")

if "historique" not in st.session_state:
    st.session_state.historique = []

for echange in st.session_state.historique:
    with st.chat_message("user"):
        st.write(echange["question"])
    with st.chat_message("assistant"):
        if echange["appels"] is not None:
            trace = " → ".join(f"{a['outil']}(« {a['requete']} »)" for a in echange["appels"])
            st.caption("🛠️ " + (trace or "aucun outil appele"))
        st.write(echange["reponse"])

        # Si une figure a ete trouvee, on l'affiche : c'est le « multimodal » visible
        for chemin in [s.get("chemin") for s in echange["sources"] if s.get("chemin")][:1]:
            if Path(chemin).exists():
                st.image(chemin, width=430)

        if echange["sources"]:
            with st.expander(f"Sources ({len(echange['sources'])} passages)"):
                for s in echange["sources"]:
                    st.markdown(f"**Page {s['page']}** · {s['type']} · score {s['score']:.2f}")
                    st.text(s["extrait"])

question = st.chat_input("Pose ta question sur le document...")
if question:
    with st.spinner("Recherche et redaction..."):
        if mode_agent:
            reponse, appels, resultats = demander(agent(), question)
        else:
            reponse, resultats = repondre(chercheur(), question)
            appels = None

    sources = [{**r.node.metadata, "score": r.score,
                "extrait": r.node.get_content()[:400]} for r in resultats]
    st.session_state.historique.append(
        {"question": question, "reponse": reponse, "sources": sources, "appels": appels})
    st.rerun()