import os
import sys
sys.stdout.reconfigure(encoding="utf-8")

from src import config
from src.graph import build_agent

app = build_agent()
graphe = app.get_graph()

# 1) Le schéma en TEXTE (toujours disponible, même sans internet)
print("=== Schéma Mermaid du graphe (copiable sur https://mermaid.live) ===\n")
print(graphe.draw_mermaid())

# 2) L'IMAGE PNG (le rendu passe par un service en ligne -> nécessite internet)
try:
    png = graphe.draw_mermaid_png()
    chemin = os.path.join(config.BASE_DIR, "graph.png")
    with open(chemin, "wb") as f:
        f.write(png)
    print(f"\n[OK] Image du graphe enregistrée : {chemin}")
except Exception as e:
    print(f"\n[Info] PNG non généré automatiquement ({type(e).__name__}).")
    print("      Copie le texte Mermaid ci-dessus sur https://mermaid.live pour le visualiser/exporter.")
