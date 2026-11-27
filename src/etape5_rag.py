"""ETAPE 5 : la chaine RAG complete. Question -> recherche -> prompt -> LLM -> reponse sourcee.

Lancer :  python src/etape5_rag.py
          python src/etape5_rag.py "la question desiree"
"""
import sys
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).parent))
from config import MODELE_REDACTION, TOP_K
from etape3_indexation import charger_index

PROMPT = """Tu es MaintiDoc, un assistant documentaire. Reponds a la question en t'appuyant UNIQUEMENT sur les extraits ci-dessous.

Regles :
- Apres chaque information, indique sa source entre crochets, par exemple [p. 4].
- Si les extraits ne contiennent pas la reponse, reponds exactement :
  « Je ne trouve pas cette information dans les documents. »
- N'invente rien, n'ajoute aucune connaissance exterieure.
- Les nombres entre crochets DANS les extraits, comme [3], sont des references
  bibliographiques du document : ne les confonds pas avec des numeros de page.
- Reponds en francais, en 3 a 6 phrases.

EXTRAITS :
{extraits}

QUESTION : {question}

REPONSE :"""


def preparer_chercheur(k: int = TOP_K):
    """Un 'retriever' : il prend une question et renvoie les k passages les plus proches."""
    return charger_index().as_retriever(similarity_top_k=k)


def formater_extraits(resultats) -> str:
    """Chaque extrait est precede de sa carte d'identite, que le LLM recopiera
    dans ses citations. Si on ne lui donne pas la page, il ne peut pas la citer."""
    blocs = []
    for r in resultats:
        m = r.node.metadata
        blocs.append(f"[SOURCE : page {m['page']} | type {m['type']}]\n{r.node.get_content().strip()}")
    return "\n\n".join(blocs)


def repondre(chercheur, question: str) -> tuple[str, list]:
    """Les trois temps du RAG, visibles en trois lignes."""
    resultats = chercheur.retrieve(question)                               # 1. RECHERCHE
    prompt = PROMPT.format(extraits=formater_extraits(resultats),          # 2. PROMPT
                           question=question)
    reponse = ollama.generate(model=MODELE_REDACTION, prompt=prompt,       # 3. GENERATION
                              options={"temperature": 0.1, "num_ctx": 4096})
    return reponse["response"].strip(), resultats


if __name__ == "__main__":
    chercheur = preparer_chercheur()

    questions = sys.argv[1:] or [
        "Pourquoi divise-t-on par la racine de dk dans le calcul de l'attention ?",
        "Quel score BLEU le grand Transformer obtient-il en anglais vers allemand ?",
        "Combien de tetes d'attention utilise le modele de base ?",
        # PIEGE VOLONTAIRE : la reponse n'est pas dans le document.
        # Le systeme DOIT repondre qu'il ne trouve pas.
        "Quelle est la pression recommandee pour les pneus d'une voiture ?",
    ]

    for q in questions:
        texte, sources = repondre(chercheur, q)
        print("=" * 78)
        print(f"QUESTION : {q}\n")
        print(texte, "\n")
        print("Passages utilises : " + ", ".join(
            f"p.{s.node.metadata['page']} ({s.node.metadata['type']}, {s.score:.2f})"
            for s in sources))
        print()