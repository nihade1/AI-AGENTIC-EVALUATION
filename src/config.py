import os

# --- Dossiers (calculés automatiquement à partir de l'emplacement de ce fichier) ---
# Ce fichier est dans src/, donc la racine du projet est le dossier parent.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")          # où sont les PDF
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")   # où sera stockée la base vectorielle

# --- Modèles Ollama ---
LLM_MODEL = "llama3.2:3b"             # le modèle qui génère les réponses (plus rapide que le 8b)
EMBEDDING_MODEL = "nomic-embed-text"  # le modèle qui transforme le texte en vecteurs

# --- Découpage des documents (chunking) ---
CHUNK_SIZE = 1000      # taille d'un morceau de texte (en caractères)
CHUNK_OVERLAP = 150    # chevauchement entre deux morceaux (pour ne pas couper une idée en deux)

# --- Limite de pages par PDF ---
# 150 => les gros guides (EC2, S3) sont coupés à 150 pages ;
#        les petits (RDS 59, ELB 69) passent en entier car ils font moins de 150 pages.
MAX_PAGES_PER_PDF = 150

# --- Base vectorielle ---
COLLECTION_NAME = "aws_docs"

# --- Recherche (retrieval) ---
TOP_K = 6   # nombre de morceaux les plus pertinents à récupérer pour une question
