"""
test_search.py
--------------
Petit test de la base vectorielle : on pose une question, et on regarde quels
morceaux de documents Chroma juge les plus pertinents (avec leur source + page).
Ça vérifie que la Phase 2 (vectorisation) fonctionne bien, SANS avoir besoin du LLM.

    python test_search.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")  # affichage correct des accents sous Windows

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

import config

# On rouvre la base vectorielle déjà créée (pas besoin de re-vectoriser).
embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
vectorstore = Chroma(
    embedding_function=embeddings,
    persist_directory=config.CHROMA_DIR,
    collection_name=config.COLLECTION_NAME,
)

# Quelques questions de test (en ANGLAIS, car nos documents sont en anglais).
questions = [
    "What is Amazon S3?",
    "How does Elastic Load Balancing distribute traffic?",
    "What are the different S3 storage classes?",
]

for question in questions:
    print("\n" + "=" * 75)
    print("QUESTION :", question)
    print("=" * 75)
    # similarity_search renvoie les k chunks les plus proches du sens de la question
    resultats = vectorstore.similarity_search(question, k=config.TOP_K)
    for j, doc in enumerate(resultats, start=1):
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        extrait = doc.page_content[:220].replace("\n", " ")
        print(f"\n[{j}] {source} (page {page})")
        print("    ", extrait, "...")
