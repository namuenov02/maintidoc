"""ETAPE 4b : faire DECRIRE chaque image par un modele de vision, puis indexer la description.

Lancer :  python src/etape4b_descriptions.py   (apres l'etape 3 ; compte quelques minutes)
"""
import io
import json
import re
import sys
from pathlib import Path

import ollama
import psycopg2
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import (BASE, FICHIER_DESCRIPTIONS, FICHIER_EXTRACTION, MODELE_VISION,
                    TABLE_TEXTE)
from etape3_indexation import magasin_texte, preparer_embeddings

CONSIGNE = """Tu decris une figure extraite d'un document technique, pour qu'on puisse la retrouver plus tard par une recherche.
Legende trouvee sur la meme page (elle peut concerner plusieurs figures) : {legende}

Ecris en francais, en 4 a 6 phrases, sans liste a puces :
1. Quel type de figure c'est et ce qu'elle represente. Si la legende la nomme, reprends ce nom exact.
2. Les principaux blocs et etiquettes que tu lis, chacun une seule fois, dans l'ordre du flux.

Ne decris que ce qui est visible. Si tu n'es pas sur, dis-le."""


def legende_de_la_page(texte: str) -> str:
    """Recupere la ligne « Figure N: ... » ecrite sur la page. Elle aide beaucoup
    le petit modele de vision, qui sinon invente souvent le nom de la figure."""
    trouve = re.findall(r"Figure \d+:.*", texte)
    return " ".join(trouve) if trouve else "aucune legende trouvee"


def reduire(chemin: str, cote_max: int = 768) -> bytes:
    """Un VLM decoupe l'image en carreaux, chacun coutant des tokens. Une image
    trop grande depasse la fenetre de contexte : on la reduit d'abord."""
    image = Image.open(chemin).convert("RGB")
    image.thumbnail((cote_max, cote_max))
    tampon = io.BytesIO()
    image.save(tampon, format="PNG")
    return tampon.getvalue()


def decrire(chemin: str, legende: str) -> str:
    reponse = ollama.chat(
        model=MODELE_VISION,
        messages=[{"role": "user",
                   "content": CONSIGNE.format(legende=legende),
                   "images": [reduire(chemin)]}],
        options={
            "temperature": 0,      # la description doit etre stable, pas creative
            "num_ctx": 4096,
            "num_predict": 350,    # un petit modele peut boucler sans fin : on borne
            "repeat_penalty": 1.3, # il repete les memes blocs sans cette penalite
        },
    )
    return reponse["message"]["content"].strip()


def decrire_images(pages: list[dict]) -> list[dict]:
    descriptions = []
    for p in pages:
        for chemin in p["images"]:
            print(f"Description de {chemin} (page {p['page']})...")
            texte = decrire(chemin, legende_de_la_page(p["texte"]))
            print(f"  -> {texte[:200]}...\n")
            descriptions.append({"texte": texte, "page": p["page"], "chemin": chemin})
    return descriptions


def ajouter_descriptions(descriptions: list[dict], source: str) -> VectorStoreIndex:
    """Ajoute les descriptions dans la table des passages de texte.
    On supprime d'abord les anciennes pour ne pas creer de doublons si on relance."""
    with psycopg2.connect(**BASE) as cnx:
        with cnx.cursor() as cur:
            cur.execute(
                f"DELETE FROM data_{TABLE_TEXTE} WHERE metadata_->>'type' = 'description_image'"
            )

    index = VectorStoreIndex.from_vector_store(magasin_texte())
    index.insert_nodes([
        TextNode(text=d["texte"],
                 metadata={"source": source, "page": d["page"],
                           "type": "description_image", "chemin": d["chemin"]})
        for d in descriptions
    ])
    return index


if __name__ == "__main__":
    preparer_embeddings()          # BGE-M3 doit etre charge pour vectoriser les descriptions

    pages = json.loads(FICHIER_EXTRACTION.read_text(encoding="utf-8"))
    descriptions = decrire_images(pages)
    FICHIER_DESCRIPTIONS.write_text(json.dumps(descriptions, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

    index = ajouter_descriptions(descriptions, source="attention_is_all_you_need.pdf")
    print(f"{len(descriptions)} descriptions ajoutees a la table data_{TABLE_TEXTE}\n")

    # Meme question qu'a l'etape 4a : on pourra comparer CLIP et descriptions
    from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
    filtre = MetadataFilters(filters=[ExactMatchFilter(key="type", value="description_image")])
    for question in ["schema de l'architecture complete du Transformer, encodeur et decodeur",
                     "schema du mecanisme d'attention multi-tetes"]:
        print(f"Question : {question}")
        for r in index.as_retriever(similarity_top_k=2, filters=filtre).retrieve(question):
            print(f"  score {r.score:.3f} | page {r.node.metadata['page']} "
                  f"| {r.node.metadata['chemin']}")
        print()