"""ETAPE 6 : rendre le RAG AGENTIQUE avec LangChain.

Lancer :  python src/etape6_agent.py
          python src/etape6_agent.py "ta question"
"""
import sys
from pathlib import Path

import ollama
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

sys.path.insert(0, str(Path(__file__).parent))
from config import MODELE_AGENT, MODELE_REDACTION
from etape3_indexation import charger_index
from etape4a_images_clip import chercher_image
from etape5_rag import PROMPT

CONSIGNES = """Tu es MaintiDoc, un assistant documentaire.

- Tu ne connais RIEN du document sans tes outils : appelle TOUJOURS au moins un outil avant de repondre.
- Choisis l'outil adapte : le texte pour les explications, les tableaux pour les chiffres et les resultats,
  les schemas pour les figures et les architectures.
- Tu peux appeler plusieurs outils si la question le demande.
- N'ajoute aucune information absente des resultats des outils.
- Si les outils ne renvoient rien d'utile, reponds : « Je ne trouve pas cette information dans les documents. »
- Reponds en francais."""

_index = None
_sources = []          # passages trouves pendant la question en cours (pour l'affichage)


def index():
    global _index
    if _index is None:
        _index = charger_index()
    return _index


def chercher(requete: str, types: list[str], k: int) -> str:
    """Recherche dans PGVector, limitee a certains types de passages.
    Le filtre sur les metadonnees est ce qui permet d'avoir trois outils
    distincts sur une seule et meme table."""
    filtre = MetadataFilters(
        filters=[MetadataFilter(key="type", value=types, operator=FilterOperator.IN)]
    )
    resultats = index().as_retriever(similarity_top_k=k, filters=filtre).retrieve(requete)
    _sources.extend(resultats)
    if not resultats:
        return "Aucun resultat."

    blocs = []
    for r in resultats:
        m = r.node.metadata
        entete = f"[SOURCE : page {m['page']} | {m['type']} | score {r.score:.2f}]"
        if m.get("chemin"):
            entete += f"\nFIGURE TROUVEE, fichier : {m['chemin']}"
        # On coupe a 1200 caracteres : la fenetre de contexte d'un modele 3B
        # fait 4096 tokens, il ne faut pas la saturer avec un seul passage.
        blocs.append(f"{entete}\n{r.node.get_content()[:1200]}")
    return "\n\n".join(blocs)


# ---------------------------------------------------------------------------
# LES OUTILS. Le texte entre triple guillemets est CRUCIAL : c'est la seule
# chose que le LLM lit pour decider quel outil appeler. Une description vague
# donne un agent qui choisit mal. C'est le vrai prompt de l'agent.
# ---------------------------------------------------------------------------

@tool
def rechercher_texte(requete: str) -> str:
    """Cherche dans le TEXTE du document : definitions, explications, methodes, raisonnements.
    La requete doit etre une phrase courte decrivant l'information recherchee."""
    return chercher(requete, ["texte"], k=3)


@tool
def rechercher_tableaux(requete: str) -> str:
    """Cherche dans les TABLEAUX du document : scores, resultats chiffres,
    comparaisons de modeles, hyperparametres."""
    return chercher(requete, ["tableau", "texte"], k=3)


@tool
def rechercher_schemas(requete: str) -> str:
    """Cherche parmi les descriptions des FIGURES et SCHEMAS du document
    (architecture, diagrammes). Le resultat indique le fichier image correspondant."""
    return chercher(requete, ["description_image"], k=2)


@tool
def rechercher_image_par_apparence(requete: str) -> str:
    """Cherche une FIGURE par son APPARENCE visuelle avec CLIP, sans passer par
    une description ecrite. Utile quand la question decrit a quoi ressemble
    l'image plutot que ce qu'elle explique."""
    resultats = chercher_image(requete, k=2)
    if not resultats:
        return "Aucun resultat."
    return "\n".join(
        f"[SOURCE : page {r['page']} | image CLIP | score {r['score']:.2f}]\n"
        f"FIGURE TROUVEE, fichier : {r['chemin']}"
        for r in resultats
    )


OUTILS = [rechercher_texte, rechercher_tableaux, rechercher_schemas,
          rechercher_image_par_apparence]


def creer_agent():
    """POURQUOI llama3.2:3b et pas qwen2.5:3b ici ? Parce que les deux modeles ne
    sont pas bons a la meme chose a cette taille : Llama 3.2 choisit mieux ses
    outils, Qwen 2.5 redige mieux et cite mieux ses pages. On utilise donc
    chacun pour ce qu'il sait faire. C'est un choix a assumer et a expliquer."""
    llm = ChatOllama(model=MODELE_AGENT, temperature=0.1, num_ctx=4096)
    return create_agent(llm, tools=OUTILS, system_prompt=CONSIGNES)


def demander(agent, question: str, historique: list | None = None):
    """Renvoie (reponse, liste des outils appeles, passages trouves)."""
    messages = (historique or []) + [{"role": "user", "content": question}]
    _sources.clear()

    # recursion_limit borne la boucle ReAct : sans limite, un agent peut tourner
    # indefiniment. 12 etapes = environ 5 appels d'outils au maximum.
    etat = agent.invoke({"messages": messages}, {"recursion_limit": 12})

    appels, resultats = [], []
    for m in etat["messages"]:
        for appel in getattr(m, "tool_calls", None) or []:
            appels.append({"outil": appel["name"], "requete": appel["args"].get("requete", "")})
        if getattr(m, "type", None) == "tool":
            resultats.append(m.content)

    if not resultats or all(r == "Aucun resultat." for r in resultats):
        return "Je ne trouve pas cette information dans les documents.", appels, list(_sources)

    # Le redacteur final reprend le prompt de l'etape 5 : memes garanties
    # (ancrage, citation des pages, refus si absent).
    prompt = PROMPT.format(extraits="\n\n".join(resultats), question=question)
    reponse = ollama.generate(model=MODELE_REDACTION, prompt=prompt,
                              options={"temperature": 0.1, "num_ctx": 4096})
    return reponse["response"].strip(), appels, list(_sources)


if __name__ == "__main__":
    agent = creer_agent()
    questions = sys.argv[1:] or [
        "Pourquoi divise-t-on par la racine de dk dans l'attention ?",
        "Quel score BLEU le grand Transformer obtient-il en anglais vers francais ?",
        "Montre-moi le schema de l'architecture du Transformer.",
        "Quelle est la pression recommandee pour les pneus d'une voiture ?",
    ]
    for q in questions:
        reponse, appels, _ = demander(agent, q)
        print("=" * 78)
        print(f"QUESTION : {q}")
        for a in appels:
            print(f"  -> l'agent appelle {a['outil']}(« {a['requete']} »)")
        if not appels:
            print("  -> l'agent n'a appele aucun outil")
        print(f"\n{reponse}\n")