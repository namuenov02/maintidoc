"""ETAPE 2 : decouper le texte en passages (chunks) avec leurs metadonnees.

Lancer :  python src/etape2_decoupage.py   (apres l'etape 1)
"""
import json
import sys
from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

sys.path.insert(0, str(Path(__file__).parent))
from config import CHEVAUCHEMENT, FICHIER_EXTRACTION, FICHIER_PASSAGES, TAILLE_CHUNK


def construire_documents(pages: list[dict], source: str) -> tuple[list[Document], list[Document]]:
    """Un Document LlamaIndex par page de texte, et un par tableau.
    Chaque Document porte sa carte d'identite : source, page, type."""
    textes, tableaux = [], []
    for p in pages:
        if p["texte"].strip():
            textes.append(Document(
                text=p["texte"],
                metadata={"source": source, "page": p["page"], "type": "texte"},
            ))
        for t in p["tableaux"]:
            tableaux.append(Document(
                text=t,
                metadata={"source": source, "page": p["page"], "type": "tableau"},
            ))
    return textes, tableaux


def decouper(pages: list[dict], source: str) -> list[dict]:
    """Renvoie la liste des passages : texte decoupe + tableaux entiers, avec metadonnees."""
    textes, tableaux = construire_documents(pages, source)

    # SentenceSplitter coupe de preference entre deux PHRASES, jamais au milieu d'un mot.
    decoupeur = SentenceSplitter(chunk_size=TAILLE_CHUNK, chunk_overlap=CHEVAUCHEMENT)
    noeuds = decoupeur.get_nodes_from_documents(textes)

    passages = [{"texte": n.text, **n.metadata} for n in noeuds]
    passages += [{"texte": d.text, **d.metadata} for d in tableaux]
    return passages


if __name__ == "__main__":
    pages = json.loads(FICHIER_EXTRACTION.read_text(encoding="utf-8"))
    source = "attention_is_all_you_need.pdf"
    resultat = decouper(pages, source)

    FICHIER_PASSAGES.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")

    textes = [r for r in resultat if r["type"] == "texte"]
    tableaux = [r for r in resultat if r["type"] == "tableau"]
    longueurs = [len(r["texte"]) for r in textes]

    print(f"{len(textes)} passages de texte + {len(tableaux)} tableaux = {len(resultat)} elements")
    print(f"Longueur des passages : min {min(longueurs)}, "
          f"moyenne {sum(longueurs) // len(longueurs)}, max {max(longueurs)} caracteres\n")

    print("--- Exemple de passage (page, type, debut du texte) ---")
    for r in resultat[6:8]:
        print(f"[page {r['page']} | {r['type']}]")
        print(r["texte"][:250].replace("\n", " "), "...\n")

    print(f"Resultat enregistre dans {FICHIER_PASSAGES}")