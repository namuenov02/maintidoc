"""ETAPE 1 : ouvrir le PDF et en sortir le texte, les images et les tableaux.

Lancer :  python src/etape1_extraction.py
"""
import json
import sys
from pathlib import Path

import pymupdf
from llama_index.readers.file import PyMuPDFReader

sys.path.insert(0, str(Path(__file__).parent))
from config import DOSSIER_IMAGES, FICHIER_EXTRACTION, PDF_PAR_DEFAUT

TAILLE_IMAGE_MINI = 10_000   # octets : en dessous, c'est un logo ou un filet, pas une figure


def extraire(chemin_pdf: Path, dossier_images: Path = DOSSIER_IMAGES) -> list[dict]:
    """Renvoie une liste de dictionnaires, un par page :
    {"page": 3, "texte": "...", "images": ["data/images/page3_img1.png"], "tableaux": ["| a | b |..."]}
    """
    dossier_images.mkdir(parents=True, exist_ok=True)

    # 1) LE TEXTE, via LlamaIndex. load_data renvoie un Document par page, DANS L'ORDRE.
    #    On numerote nous-memes plutot que de lire une metadonnee dont le nom change
    #    d'une version a l'autre : plus robuste.
    documents = PyMuPDFReader().load_data(chemin_pdf)
    textes = {i: d.text for i, d in enumerate(documents, start=1)}

    doc = pymupdf.open(chemin_pdf)
    pages = []

    for page in doc:
        numero = page.number + 1      # PyMuPDF compte a partir de 0, les humains a partir de 1

        # 2) LES IMAGES : on les enregistre en PNG a cote du projet
        images = []
        for i, info in enumerate(page.get_images(full=True), start=1):
            xref = info[0]            # identifiant interne de l'image dans le PDF
            pixmap = pymupdf.Pixmap(doc, xref)
            if pixmap.n - pixmap.alpha >= 4:        # image CMJN -> on convertit en RVB
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
            donnees = pixmap.tobytes("png")
            if len(donnees) < TAILLE_IMAGE_MINI:    # filtre anti-logo
                continue
            nom = dossier_images / f"page{numero}_img{i}.png"
            nom.write_bytes(donnees)
            images.append(str(nom).replace("\\", "/"))

        # 3) LES TABLEAUX : PyMuPDF repere les grilles et les rend en Markdown,
        #    ce qui conserve le lien ligne/colonne (un tableau aplati en texte brut
        #    devient une suite de nombres sans structure, donc inexploitable).
        tableaux = []
        for t in page.find_tables().tables:
            try:
                tableaux.append(t.to_markdown())
            except Exception:
                pass

        pages.append({
            "page": numero,
            "texte": textes.get(numero, ""),
            "images": images,
            "tableaux": tableaux,
        })

    doc.close()
    return pages


if __name__ == "__main__":
    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF_PAR_DEFAUT
    pages = extraire(chemin)

    FICHIER_EXTRACTION.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_EXTRACTION.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(pages)} pages lues dans {chemin.name}\n")
    print("page | caracteres | images | tableaux")
    print("-----|------------|--------|---------")
    for p in pages:
        print(f"{p['page']:>4} | {len(p['texte']):>10} | {len(p['images']):>6} | {len(p['tableaux']):>8}")
    print(f"\nTotal : {sum(len(p['images']) for p in pages)} images, "
          f"{sum(len(p['tableaux']) for p in pages)} tableaux")
    print(f"Resultat enregistre dans {FICHIER_EXTRACTION}")

    # Verification a l'oeil : le texte de la page 3 est-il lisible ?
    print("\n--- Debut du texte de la page 3 ---")
    print(pages[2]["texte"][:400])