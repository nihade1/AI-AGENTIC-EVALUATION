"""
evaluation.py
-------------
PHASE 8 : évaluation du système sur 20 questions (10 simples + 10 complexes).

Pour chaque question, on mesure :
  - le TEMPS de réponse (en secondes),
  - les DOCUMENTS récupérés (fichier + page) -> pertinence,
  - la RÉPONSE générée -> qualité (à apprécier/noter manuellement dans le rapport).

Les résultats sont enregistrés dans :
  - resultats_evaluation.md   (lisible, à coller dans le rapport)
  - resultats_evaluation.csv  (données brutes)

Usage :
    python -m evaluation.evaluate     -> lance les 20 questions (long : ~1h sur CPU)
    python -m evaluation.evaluate 1   -> lance seulement 1 question simple + 1 complexe (test rapide)
"""
import csv
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage, ToolMessage

from src.graph import build_agent

# Les résultats sont écrits dans ce dossier (evaluation/), à côté de ce script.
RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------
# Les 20 questions de test
# ------------------------------------------------------------------
QUESTIONS_SIMPLES = [
    "What is Amazon S3?",
    "What is an S3 bucket?",
    "What are the S3 storage classes?",
    "What is Elastic Load Balancing?",
    "What types of load balancers does Elastic Load Balancing offer?",
    "What is Amazon RDS?",
    "Which database engines does Amazon RDS support?",
    "What is an Availability Zone?",
    "What is Amazon S3 used for?",
    "What is a target in Elastic Load Balancing?",
]

QUESTIONS_COMPLEXES = [
    "How do the different S3 storage classes compare, and when should each one be used?",
    "How does Elastic Load Balancing achieve high availability across Availability Zones?",
    "What are the main steps to get started with Amazon RDS?",
    "How does an Application Load Balancer route incoming traffic to its targets?",
    "Which S3 features help manage and reduce storage costs over time?",
    "How can I control and secure access to my S3 buckets and objects?",
    "What is the difference between the load balancer types, and which is best for HTTP traffic?",
    "How does Amazon RDS support high availability and backups?",
    "How does Amazon S3 ensure data durability and availability?",
    "What should I consider when choosing a storage class for infrequently accessed data?",
]


# ------------------------------------------------------------------
# Fonctions utilitaires
# ------------------------------------------------------------------
def extraire_sources(messages):
    """Récupère la liste des documents utilisés (fichier + page), sans doublons.

    Les outils renvoient des passages préfixés par '[Source: fichier, page X]',
    on les retrouve ici avec une expression régulière.
    """
    sources = []
    for m in messages:
        if isinstance(m, ToolMessage):
            for fichier, page in re.findall(r"\[Source: ([^,]+), page (\d+)\]", m.content):
                etiquette = f"{fichier} p.{page}"
                if etiquette not in sources:
                    sources.append(etiquette)
    return sources


def poser_question(app, question, numero):
    """Pose une question à l'agent, mesure le temps, renvoie (réponse, temps, sources)."""
    debut = time.time()
    etat = app.invoke(
        {"messages": [HumanMessage(content=question)], "rewrites": 0},
        {"configurable": {"thread_id": f"eval-{numero}"}},  # thread isolé par question
    )
    duree = time.time() - debut
    reponse = etat["messages"][-1].content
    sources = extraire_sources(etat["messages"])
    return reponse, duree, sources


# ------------------------------------------------------------------
# Sauvegarde des résultats (réutilisée par la ligne de commande ET l'interface)
# ------------------------------------------------------------------
def sauvegarder_resultats(resultats):
    """Écrit les résultats dans resultats_evaluation.csv et .md. Renvoie (md, csv)."""
    chemin_csv = os.path.join(RESULTS_DIR, "resultats_evaluation.csv")
    with open(chemin_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["numero", "type", "question", "temps_s", "sources", "reponse"])
        writer.writeheader()
        writer.writerows(resultats)

    chemin_md = os.path.join(RESULTS_DIR, "resultats_evaluation.md")
    with open(chemin_md, "w", encoding="utf-8") as f:
        f.write("# Résultats de l'évaluation\n\n")
        f.write("| # | Type | Question | Temps (s) | Documents récupérés |\n")
        f.write("|---|------|----------|-----------|---------------------|\n")
        for r in resultats:
            f.write(f"| {r['numero']} | {r['type']} | {r['question']} | {r['temps_s']} | {r['sources'] or '-'} |\n")
        f.write("\n\n## Réponses détaillées\n\n")
        for r in resultats:
            f.write(f"### {r['numero']}. ({r['type']}) {r['question']}\n\n")
            f.write(f"- **Temps :** {r['temps_s']} s\n")
            f.write(f"- **Documents :** {r['sources'] or 'aucun'}\n\n")
            f.write(f"{r['reponse']}\n\n---\n\n")
    return chemin_md, chemin_csv


# ------------------------------------------------------------------
# Programme principal
# ------------------------------------------------------------------
def main():
    limite = int(sys.argv[1]) if len(sys.argv) > 1 else None
    simples = QUESTIONS_SIMPLES[:limite] if limite else QUESTIONS_SIMPLES
    complexes = QUESTIONS_COMPLEXES[:limite] if limite else QUESTIONS_COMPLEXES

    app = build_agent()
    resultats = []
    numero = 0

    for categorie, questions in [("Simple", simples), ("Complexe", complexes)]:
        for question in questions:
            numero += 1
            print(f"[{numero}] ({categorie}) {question}")
            reponse, duree, sources = poser_question(app, question, numero)
            print(f"     -> {duree:.1f}s | sources: {', '.join(sources) if sources else 'aucune'}\n")
            resultats.append({
                "numero": numero,
                "type": categorie,
                "question": question,
                "temps_s": round(duree, 1),
                "sources": "; ".join(sources),
                "reponse": reponse,
            })

    # --- Sauvegarde des résultats (CSV + Markdown) ---
    chemin_md, chemin_csv = sauvegarder_resultats(resultats)

    # --- Petit résumé chiffré ---
    temps_simple = [r["temps_s"] for r in resultats if r["type"] == "Simple"]
    temps_complexe = [r["temps_s"] for r in resultats if r["type"] == "Complexe"]
    moy = lambda L: round(sum(L) / len(L), 1) if L else 0
    print("=" * 60)
    print(f"Terminé. {len(resultats)} questions traitées.")
    print(f"Temps moyen (simples)  : {moy(temps_simple)} s")
    print(f"Temps moyen (complexes): {moy(temps_complexe)} s")
    print(f"Résultats enregistrés dans :\n  - {chemin_md}\n  - {chemin_csv}")


if __name__ == "__main__":
    main()
