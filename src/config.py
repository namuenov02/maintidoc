"""Configuration centrale du projet MaintiDoc.
"""
from pathlib import Path

# ---------- Chemins ----------
RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_PDF = DOSSIER_DATA / "pdf"
DOSSIER_IMAGES = DOSSIER_DATA / "images"

PDF_PAR_DEFAUT = DOSSIER_PDF / "attention_is_all_you_need.pdf"
FICHIER_EXTRACTION = DOSSIER_DATA / "extraction.json"
FICHIER_PASSAGES = DOSSIER_DATA / "passages.json"
FICHIER_DESCRIPTIONS = DOSSIER_DATA / "descriptions.json"

# ---------- Base vectorielle PGVector ----------
BASE = dict(host="localhost", port="5432",
            database="maintidoc", user="maintidoc", password="maintidoc")

TABLE_TEXTE = "maintidoc_passages"   # texte + tableaux + descriptions d'images
TABLE_IMAGES = "maintidoc_images"    # vecteurs CLIP des images

# ---------- Modeles ----------
# Embeddings TEXTE : BGE-M3, multilingue (question en francais -> document en anglais)
MODELE_EMBEDDING = "BAAI/bge-m3"
DIM_TEXTE = 1024                      # BGE-M3 produit des vecteurs de 1024 nombres

# Embeddings IMAGE : CLIP, images et textes dans le MEME espace
MODELE_CLIP_IMAGE = "clip-ViT-B-32"
MODELE_CLIP_TEXTE = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
DIM_IMAGE = 512                       # CLIP ViT-B/32 produit des vecteurs de 512 nombres

# LLM via Ollama
MODELE_REDACTION = "qwen2.5:3b"       # redige la reponse finale
MODELE_AGENT = "llama3.2:3b"          # choisit les outils ( agent de tool calling)
MODELE_VISION = "qwen2.5vl:3b"        # decrit les images

# ---------- Choix materiel ----------
# My RTX 3050 = 4 Go de VRAM : je crois que c impossible d'y loger BGE-M3 ET un LLM en meme temps.
# Decision : embeddings sur CPU,
#            generation sur GPU via Ollama.
APPAREIL_EMBEDDINGS = "cpu"           # on peut changer "cuda" apres mais c'est recomande  si on as plus de 8 Go de VRAM

# ---------- Parametres de decoupage et de recherche ----------
TAILLE_CHUNK = 256                    # en tokens
CHEVAUCHEMENT = 32
TOP_K = 4                             # passages donnes au LLM