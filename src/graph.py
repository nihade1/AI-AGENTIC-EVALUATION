from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from . import config
from .tools import TOOLS

# --- Deux usages du LLM ---
# 1) un LLM "avec outils" pour le nœud agent (il peut décider d'appeler un outil)
llm_with_tools = ChatOllama(model=config.LLM_MODEL, temperature=0).bind_tools(TOOLS)
# 2) un LLM "simple" pour générer la réponse, juger la pertinence, reformuler
llm = ChatOllama(model=config.LLM_MODEL, temperature=0)

MAX_REWRITES = 2  # nombre maximum de reformulations (anti-boucle infinie)


# ============================================================
#  LE STATE : ce qui circule entre les nœuds
# ============================================================
class AgentState(TypedDict):
    # la liste des messages (question, réponses, appels d'outils, résultats...).
    # add_messages = on AJOUTE à la liste au lieu de l'écraser.
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # combien de fois on a déjà reformulé la question (pour s'arrêter à temps)
    rewrites: int


def _derniere_question(messages):
    """Retrouve la dernière question posée par l'utilisateur (HumanMessage)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content
    return messages[0].content


# ============================================================
#  LES NŒUDS (chaque nœud est une fonction qui reçoit le state)
# ============================================================
def agent(state: AgentState):
    """L'agent lit la conversation et DÉCIDE : répondre directement, ou appeler un outil."""
    reponse = llm_with_tools.invoke(state["messages"])
    return {"messages": [reponse]}


def generate(state: AgentState):
    """Génère la réponse finale à partir des passages récupérés par l'outil."""
    question = _derniere_question(state["messages"])
    contexte = state["messages"][-1].content  # dernier message = résultat de l'outil
    prompt = (
        "You are a helpful AWS assistant. Answer the question using ONLY the context "
        "below. Cite the sources (file + page) when useful. If the context is not "
        "sufficient, say you don't have enough information.\n\n"
        f"Context:\n{contexte}\n\nQuestion: {question}\n\nAnswer:"
    )
    reponse = llm.invoke(prompt)
    return {"messages": [reponse]}


def rewrite(state: AgentState):
    """Reformule la question pour mieux chercher, puis on rebouclera vers l'agent."""
    question = _derniere_question(state["messages"])
    prompt = (
        "The previous document search was not relevant. Rewrite the following question "
        "to be clearer and more specific for searching AWS documentation. "
        "Return ONLY the rewritten question, nothing else.\n\n"
        f"Question: {question}"
    )
    meilleure = llm.invoke(prompt)
    nb = state.get("rewrites", 0) + 1
    return {"messages": [HumanMessage(content=meilleure.content)], "rewrites": nb}


# ============================================================
#  LES DÉCISIONS (arêtes conditionnelles = des fonctions qui
#  renvoient le NOM du prochain nœud)
# ============================================================
def faut_il_chercher(state: AgentState):
    """Après l'agent : a-t-il demandé d'utiliser un outil ?"""
    dernier = state["messages"][-1]
    if getattr(dernier, "tool_calls", None):
        return "retrieve"        # oui -> on exécute l'outil
    return "end"                 # non -> réponse directe, on termine


def documents_pertinents(state: AgentState):
    """Après la recherche : les passages sont-ils pertinents ? -> generate ou rewrite."""
    # garde-fou : si on a déjà trop reformulé, on répond avec ce qu'on a.
    if state.get("rewrites", 0) >= MAX_REWRITES:
        return "generate"

    question = _derniere_question(state["messages"])
    contexte = state["messages"][-1].content
    prompt = (
        "You are a grader. Is the following context relevant and useful to answer the "
        "question? Answer with a single word: 'yes' or 'no'.\n\n"
        f"Question: {question}\n\nContext:\n{contexte[:2000]}\n\nRelevant (yes/no):"
    )
    verdict = llm.invoke(prompt).content.strip().lower()
    return "generate" if "yes" in verdict else "rewrite"


# ============================================================
#  CONSTRUCTION DU GRAPHE
# ============================================================
def build_agent():
    workflow = StateGraph(AgentState)

    # On déclare les nœuds
    workflow.add_node("agent", agent)
    workflow.add_node("retrieve", ToolNode(TOOLS))  # ToolNode exécute les outils tout seul
    workflow.add_node("generate", generate)
    workflow.add_node("rewrite", rewrite)

    # On déclare les arêtes (le chemin)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent", faut_il_chercher, {"retrieve": "retrieve", "end": END}
    )
    workflow.add_conditional_edges(
        "retrieve", documents_pertinents, {"generate": "generate", "rewrite": "rewrite"}
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("rewrite", "agent")  # la boucle : on retourne à l'agent

    # La MÉMOIRE : permet de se souvenir de la conversation (par thread_id)
    memoire = MemorySaver()
    return workflow.compile(checkpointer=memoire)


def ask(app, question, thread_id="demo"):
    """Pose une question à l'agent et renvoie sa réponse finale (texte)."""
    config_thread = {"configurable": {"thread_id": thread_id}}
    entree = {"messages": [HumanMessage(content=question)], "rewrites": 0}
    resultat = app.invoke(entree, config_thread)
    return resultat["messages"][-1].content


# ============================================================
#  DÉMO (lancée avec : python -m src.graph)
# ============================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    app = build_agent()
    question = "What are the main S3 storage classes and when should I use them?"
    print("QUESTION :", question, "\n")
    reponse = ask(app, question)
    print("REPONSE DE L'AGENT :\n")
    print(reponse)
