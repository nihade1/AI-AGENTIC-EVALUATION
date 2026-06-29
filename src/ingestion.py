import os
import glob
import time

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from . import config


def charger_pdf(chemin, max_pages):
    """Lit un PDF et renvoie une liste de Documents (un par page non vide).

    Chaque Document garde en mémoire SA source (nom du fichier) et SON numéro
    de page : c'est ce qui permettra plus tard de dire 'cette réponse vient
    de tel document, page X'.
    """
    reader = PdfReader(chemin)
    nom = os.path.basename(chemin)
    documents = []
    for i, page in enumerate(reader.pages):
        if i >= max_pages:          # on s'arrête à la limite de pages
            break
        texte = page.extract_text() or ""
        if texte.strip():           # on ignore les pages vides
            documents.append(Document(
                page_content=texte,
                metadata={"source": nom, "page": i + 1},
            ))
    print(f"  - {nom:20s} : {len(documents)} pages chargées (limite {max_pages})")
    return documents


def main():
    print("=== PHASE 2 : Prétraitement + vectorisation ===\n")

    # 1) CHARGEMENT des PDF -----------------------------------------------------
    print("1) Chargement des documents PDF...")
    chemins = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.pdf")))
    if not chemins:
        print(f"  Aucun PDF trouvé dans {config.DATA_DIR}. Ajoute des fichiers et relance.")
        return

    documents = []
    for chemin in chemins:
        documents.extend(charger_pdf(chemin, config.MAX_PAGES_PER_PDF))
    print(f"  => {len(documents)} pages au total.\n")

    # 2) DÉCOUPAGE en chunks ----------------------------------------------------
    print("2) Découpage du texte en morceaux (chunks)...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"  => {len(chunks)} chunks créés.\n")

    # 3) + 4) EMBEDDINGS + STOCKAGE dans Chroma ---------------------------------
    print("3) Vectorisation et stockage dans Chroma (ça peut prendre quelques minutes)...")
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)

    # On ouvre la base vectorielle...
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
        collection_name=config.COLLECTION_NAME,
    )
    # ...et on vide une éventuelle base précédente, pour éviter les doublons si
    # tu relances le script plusieurs fois.
    try:
        vectorstore.delete_collection()
    except Exception:
        pass
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
        collection_name=config.COLLECTION_NAME,
    )

    # On ajoute les chunks par lots de 100, avec un affichage de progression.
    debut = time.time()
    taille_lot = 100
    for i in range(0, len(chunks), taille_lot):
        lot = chunks[i:i + taille_lot]
        vectorstore.add_documents(lot)
        fait = min(i + taille_lot, len(chunks))
        print(f"  {fait}/{len(chunks)} chunks vectorisés...")
    duree = time.time() - debut

    print(f"\n[OK] Base vectorielle créée dans '{config.CHROMA_DIR}'")
    print(f"     {len(chunks)} chunks vectorisés en {duree:.0f} secondes.")


if __name__ == "__main__":
    main()
