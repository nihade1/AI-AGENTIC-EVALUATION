import sys
sys.stdout.reconfigure(encoding="utf-8")  # accents corrects sous Windows

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

import config
from retriever import get_retriever

# 1) Le LLM qui génère la réponse (temperature=0 => réponses stables, peu "créatives")
llm = ChatOllama(model=config.LLM_MODEL, temperature=0)

# 2) Le retriever qui cherche dans la base vectorielle
retriever = get_retriever()

# 3) Le "prompt" : le mode d'emploi qu'on donne au LLM.
#    On lui dit de répondre UNIQUEMENT à partir du contexte fourni (anti-hallucination).
prompt = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions about AWS.
Use ONLY the context below to answer. If the answer is not in the context,
say that you don't have enough information.

Context:
{context}

Question: {question}

Answer:"""
)


def repondre(question):
    """Applique la chaîne RAG complète et renvoie (réponse, documents sources)."""
    # a) chercher les passages pertinents
    docs = retriever.invoke(question)
    # b) les assembler en un seul bloc de contexte
    contexte = "\n\n".join(d.page_content for d in docs)
    # c) demander au LLM de répondre à partir de ce contexte
    message = prompt.format(context=contexte, question=question)
    reponse = llm.invoke(message)
    return reponse.content, docs


if __name__ == "__main__":
    question = "What is Amazon S3 and what are its main features?"
    print("QUESTION :", question, "\n")

    reponse, docs = repondre(question)

    print("REPONSE DU LLM :\n")
    print(reponse)
    print("\n--- SOURCES UTILISEES ---")
    for d in docs:
        print(f"  - {d.metadata['source']} (page {d.metadata['page']})")
