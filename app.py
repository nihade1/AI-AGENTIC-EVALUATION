"""
app.py
------
PHASE 9 : interface web (Gradio) pour la démonstration et l'évaluation.

Deux onglets :
  - 💬 Chat  : discuter avec l'agent (idéal pour la vidéo de démo).
  - 📊 Évaluation : un bouton qui lance les 20 questions et remplit un tableau.

    python app.py
puis ouvrir l'adresse affichée (http://127.0.0.1:7860) dans le navigateur.
"""
import gradio as gr
import pandas as pd

from src.graph import build_agent, ask
from evaluation.evaluate import (
    QUESTIONS_SIMPLES,
    QUESTIONS_COMPLEXES,
    poser_question,
    sauvegarder_resultats,
)

# On construit l'agent une seule fois au démarrage.
agent_app = build_agent()

COLONNES = ["#", "Type", "Question", "Temps (s)", "Documents récupérés"]


# ------------------------------------------------------------------
# Onglet CHAT
# ------------------------------------------------------------------
def repondre_chat(message, historique):
    """Répond à un message et met à jour l'historique de la conversation.

    thread_id fixe => l'agent SE SOUVIENT de la conversation (mémoire)."""
    reponse = ask(agent_app, message, thread_id="gradio-session")
    historique = (historique or []) + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reponse},
    ]
    return "", historique


# ------------------------------------------------------------------
# Onglet ÉVALUATION
# ------------------------------------------------------------------
def lancer_evaluation():
    """Lance les 20 questions ; remplit le tableau au fur et à mesure (générateur)."""
    questions = ([("Simple", q) for q in QUESTIONS_SIMPLES]
                 + [("Complexe", q) for q in QUESTIONS_COMPLEXES])
    total = len(questions)
    resultats, lignes = [], []

    for i, (categorie, question) in enumerate(questions, start=1):
        reponse, duree, sources = poser_question(agent_app, question, i)
        src = "; ".join(sources)
        resultats.append({"numero": i, "type": categorie, "question": question,
                          "temps_s": round(duree, 1), "sources": src, "reponse": reponse})
        lignes.append([i, categorie, question, round(duree, 1), src or "-"])
        df = pd.DataFrame(lignes, columns=COLONNES)
        yield df, f"⏳ En cours... question {i}/{total} terminée ({duree:.0f}s)"

    # À la fin : on enregistre les fichiers de résultats.
    sauvegarder_resultats(resultats)
    df = pd.DataFrame(lignes, columns=COLONNES)
    yield df, (f"✅ Terminé ! {total} questions traitées. "
               f"Résultats complets enregistrés dans **resultats_evaluation.md** et **.csv**.")


# ------------------------------------------------------------------
# Construction de l'interface
# ------------------------------------------------------------------
with gr.Blocks(title="Assistant AWS — Agentic RAG") as demo:
    gr.Markdown(
        "# 🤖 Assistant AWS — Agentic RAG\n"
        "Agent construit avec **LangGraph + Ollama**, sur la documentation officielle "
        "AWS (**S3**, **Elastic Load Balancing**, **RDS**)."
    )

    with gr.Tab("💬 Discuter avec l'agent"):
        chatbot = gr.Chatbot(height=420, label="Conversation")
        question = gr.Textbox(placeholder="Pose ta question sur AWS (en anglais)...",
                              label="Ta question", autofocus=True)
        question.submit(repondre_chat, [question, chatbot], [question, chatbot])
        gr.Examples(
            examples=[
                "What is Amazon S3?",
                "What are the different S3 storage classes?",
                "How does Elastic Load Balancing distribute traffic?",
                "How do I get started with Amazon RDS?",
            ],
            inputs=question,
        )

    with gr.Tab("📊 Évaluation (20 questions)"):
        gr.Markdown(
            "Lance les **10 questions simples + 10 complexes**. "
            "⚠️ Cela prend environ **1 heure** sur CPU. Le tableau se remplit au fur "
            "et à mesure ; les réponses complètes sont enregistrées dans les fichiers de résultats."
        )
        bouton = gr.Button("▶️ Lancer l'évaluation", variant="primary")
        statut = gr.Markdown("")
        tableau = gr.Dataframe(headers=COLONNES, wrap=True, interactive=False)
        bouton.click(lancer_evaluation, outputs=[tableau, statut])


if __name__ == "__main__":
    demo.launch()
