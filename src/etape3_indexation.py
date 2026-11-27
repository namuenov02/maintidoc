"""ETAPE 3 : transformer chaque passage en VECTEUR (embedding) et le stocker dans PGVector.

Lancer :  python src/etape3_indexation.py
(il faut avoir lance l'etape 2 ET `docker compose up -d` avant)
"""
import json
import sys
from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

sys.path.insert(0, str(Path(__file__).parent))
from config import (APPAREIL_EMBEDDINGS, BASE, DIM_TEXTE, FICHIER_PASSAGES,
                    MODELE_EMBEDDING, TABLE_TEXTE)

_modele = None


def charger_modele() -> HuggingFaceEmbedding:
    """Charge BGE-M3 une seule fois (il pese ~2 Go, on evite de le recharger)."""
    global _modele
    if _modele is None:
        print(f"Chargement de {MODELE_EMBEDDING} sur {APPAREIL_EMBEDDINGS} "
              f"(le premier lancement telecharge ~2 Go)...")
        _modele = HuggingFaceEmbedding(
            model_name=MODELE_EMBEDDING,
            device=APPAREIL_EMBEDDINGS,
            max_length=512,
        )
    return _modele


def preparer_embeddings() -> HuggingFaceEmbedding:
    """Installe le modele dans la configuration globale de LlamaIndex.
    Settings est une sorte de 'variable globale' : tous les composants
    LlamaIndex iront y chercher le modele au lieu qu'on le passe partout."""
    modele = charger_modele()
    Settings.embed_model = modele
    return modele


def demo_similarite(modele) -> None:
    """Demonstration a montrer au prof : des phrases de meme sens ont des vecteurs proches."""
    import torch
    phrases = [
        "Comment remplacer la courroie ?",
        "Procedure for changing the drive belt",      # meme sens, autre langue
        "Les horaires de la cantine",                 # sans aucun rapport
    ]
    vecteurs = [torch.tensor(modele.get_text_embedding(p)) for p in phrases]
    cos = torch.nn.functional.cosine_similarity
    print(f"\nUn embedding = {len(vecteurs[0])} nombres. Les 5 premiers : "
          f"{[round(v, 3) for v in vecteurs[0][:5].tolist()]}")
    print("Similarite cosinus (1 = meme sens, 0 = sans rapport) :")
    print(f"  FR vs EN meme sens  : {cos(vecteurs[0], vecteurs[1], dim=0):.2f}")
    print(f"  FR vs sujet different : {cos(vecteurs[0], vecteurs[2], dim=0):.2f}\n")


def magasin_texte() -> PGVectorStore:
    """La table PGVector qui contient les passages de texte.
    PGVector cree la table automatiquement si elle n'existe pas.
    ATTENTION : embed_dim doit correspondre EXACTEMENT au modele (1024 pour BGE-M3),
    sinon Postgres refuse l'insertion."""
    return PGVectorStore.from_params(**BASE, table_name=TABLE_TEXTE, embed_dim=DIM_TEXTE)


def indexer(passages: list[dict]) -> VectorStoreIndex:
    """Calcule les embeddings et remplit la table. On vide d'abord pour eviter
    les doublons si on relance le script."""
    noeuds = [
        TextNode(text=p["texte"], metadata={k: v for k, v in p.items() if k != "texte"})
        for p in passages
    ]
    magasin = magasin_texte()
    magasin.clear()
    contexte = StorageContext.from_defaults(vector_store=magasin)
    print(f"Calcul des embeddings de {len(noeuds)} passages et ecriture dans PGVector...")
    return VectorStoreIndex(noeuds, storage_context=contexte, show_progress=True)


def charger_index() -> VectorStoreIndex:
    """Rouvre l'index deja construit, sans tout recalculer."""
    preparer_embeddings()
    return VectorStoreIndex.from_vector_store(magasin_texte())


if __name__ == "__main__":
    modele = preparer_embeddings()
    demo_similarite(modele)

    passages = json.loads(FICHIER_PASSAGES.read_text(encoding="utf-8"))
    index = indexer(passages)

    # Test immediat : une question EN FRANCAIS sur un document EN ANGLAIS
    question = "Pourquoi divise-t-on par la racine de dk dans le calcul de l'attention ?"
    print(f"\nQuestion test : {question}\n")
    for r in index.as_retriever(similarity_top_k=3).retrieve(question):
        extrait = r.node.get_content()[:110].replace("\n", " ")
        print(f"  score {r.score:.3f} | page {r.node.metadata['page']} "
              f"({r.node.metadata['type']}) | {extrait}...")