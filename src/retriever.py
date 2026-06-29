from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from . import config


def get_vectorstore():
    """Ouvre (sans re-vectoriser) la base Chroma sauvegardée sur le disque."""
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    return Chroma(
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
        collection_name=config.COLLECTION_NAME,
    )


def get_retriever(k=None):
    """Renvoie un retriever qui ramène les k morceaux les plus pertinents."""
    k = k or config.TOP_K
    return get_vectorstore().as_retriever(search_kwargs={"k": k})
