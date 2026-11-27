"""ETAPE 4a : rendre les IMAGES cherchables avec CLIP.

Lancer :  python src/etape4a_images_clip.py   (apres les etapes 1 et 3)
"""
import json
import sys
from pathlib import Path

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.vector_stores.postgres import PGVectorStore
from PIL import Image
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))
from config import (APPAREIL_EMBEDDINGS, BASE, DIM_IMAGE, FICHIER_EXTRACTION,
                    MODELE_CLIP_IMAGE, MODELE_CLIP_TEXTE, TABLE_IMAGES)

_clip_image = None
_clip_texte = None


def charger_clip():
    """Charge les deux encodeurs CLIP une seule fois."""
    global _clip_image, _clip_texte
    if _clip_image is None:
        print(f"Chargement de CLIP sur {APPAREIL_EMBEDDINGS} (~1 Go au premier lancement)...")
        _clip_image = SentenceTransformer(MODELE_CLIP_IMAGE, device=APPAREIL_EMBEDDINGS)
        _clip_texte = SentenceTransformer(MODELE_CLIP_TEXTE, device=APPAREIL_EMBEDDINGS)
    return _clip_image, _clip_texte


def magasin_images() -> PGVectorStore:
    """Table SEPAREE pour les images : leurs vecteurs font 512 nombres,
    ceux du texte en font 1024. On ne peut pas melanger deux dimensions
    dans la meme table, ni comparer des vecteurs de deux espaces differents."""
    return PGVectorStore.from_params(**BASE, table_name=TABLE_IMAGES, embed_dim=DIM_IMAGE)


def indexer_images(pages: list[dict], source: str) -> int:
    clip_image, _ = charger_clip()
    images = [(chemin, p["page"]) for p in pages for chemin in p["images"]]
    if not images:
        print("Aucune image a indexer.")
        return 0

    vecteurs = clip_image.encode([Image.open(c).convert("RGB") for c, _ in images],
                                 normalize_embeddings=True)

    noeuds = [
        TextNode(
            text=f"Figure de la page {page}",     # texte d'affichage ; le vecteur vient de l'IMAGE
            embedding=v.tolist(),
            metadata={"source": source, "page": page, "type": "image", "chemin": chemin},
        )
        for (chemin, page), v in zip(images, vecteurs)
    ]
    magasin = magasin_images()
    magasin.clear()
    magasin.add(noeuds)
    return len(noeuds)


def chercher_image(requete: str, k: int = 3) -> list[dict]:
    """Cherche une image a partir d'une phrase en francais. C'est la fonction
    que l'agent de l'etape 6 utilisera comme outil."""
    _, clip_texte = charger_clip()
    vecteur = clip_texte.encode(requete, normalize_embeddings=True).tolist()
    resultat = magasin_images().query(VectorStoreQuery(query_embedding=vecteur, similarity_top_k=k))
    return [
        {"page": n.metadata["page"], "chemin": n.metadata["chemin"], "score": float(s)}
        for n, s in zip(resultat.nodes, resultat.similarities)
    ]


if __name__ == "__main__":
    pages = json.loads(FICHIER_EXTRACTION.read_text(encoding="utf-8"))
    nombre = indexer_images(pages, source="attention_is_all_you_need.pdf")
    print(f"{nombre} images indexees dans la table data_{TABLE_IMAGES}\n")

    for question in [
        "schema de l'architecture complete du Transformer, encodeur et decodeur",
        "schema du mecanisme d'attention multi-tetes",
    ]:
        print(f"Question : {question}")
        for r in chercher_image(question):
            print(f"  score {r['score']:.3f} | page {r['page']} | {r['chemin']}")
        print()