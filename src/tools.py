from langchain_core.tools import tool

from .retriever import get_retriever

# On prépare le retriever une seule fois (réutilisé à chaque appel de l'outil).
_retriever = get_retriever()


@tool
def search_aws_docs(query: str) -> str:
    """Search the AWS documentation knowledge base for information about AWS services.
    Use this tool for ANY question about Amazon S3, Elastic Load Balancing (ELB),
    or Amazon RDS. The input should be a clear search query in English."""
    docs = _retriever.invoke(query)
    if not docs:
        return "No relevant documents found in the knowledge base."

    # On renvoie les passages AVEC leur source (fichier + page) pour la traçabilité.
    blocs = []
    for d in docs:
        source = d.metadata.get("source", "?")
        page = d.metadata.get("page", "?")
        blocs.append(f"[Source: {source}, page {page}]\n{d.page_content}")
    return "\n\n".join(blocs)


@tool
def list_available_topics() -> str:
    """List the AWS topics/services available in the knowledge base.
    Use this when the user asks what you can help with, or what documents you have."""
    return (
        "The knowledge base covers these AWS services:\n"
        "- Amazon S3 (object storage)\n"
        "- Elastic Load Balancing / ELB (load balancing)\n"
        "- Amazon RDS (relational databases)"
    )


# La liste des outils, prête à être donnée à l'agent.
TOOLS = [search_aws_docs, list_available_topics]
