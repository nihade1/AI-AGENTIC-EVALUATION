# Agentic RAG — Système RAG Agentique avec LangGraph

**Projet de fin de module — Master IIBDCC (SMA et IAD)**
**Auteur :OUASSEKSSOU Nihade** 

## Présentation

Ce projet implémente un système **RAG Agentique** complet (Retrieval-Augmented Generation) en
utilisant **LangGraph** pour construire **manuellement** le graphe de raisonnement de l'agent.
Contrairement à `create_agent` de LangChain qui fournit un agent pré-construit, ce projet définit
explicitement chaque nœud, chaque transition et la logique de décision de l'agent.

Le système répond à des questions sur les services **AWS** (Amazon S3, Elastic Load Balancing,
Amazon RDS) en s'appuyant sur la **documentation officielle vectorisée**, et s'exécute **100 % en
local** grâce à Ollama. L'agent intègre un mécanisme d'**auto-correction** : si les documents
récupérés ne sont pas pertinents, il **reformule la question** et relance la recherche.

> ⚠️ Les documents sources sont en anglais, les questions doivent donc être posées **en anglais**.

## Architecture du graphe

```
[START]
   │
[agent]            ← Le LLM décide : répondre directement ou appeler un outil
   │
   ├── pas d'outil ──────────────────────────────────→ [END]
   │
[retrieve]         ← Recherche sémantique dans ChromaDB (ToolNode)
   │
[grade]            ← Le LLM juge la pertinence des documents récupérés
   │
   ├── docs pertinents ──→ [generate] ──→ [END]
   │
   └── non pertinents ───→ [rewrite] ──→ (retour à [agent], max 2 fois)
```

![Graphe de l'agent](graph.png)

## Nœuds du graphe

| Nœud | Rôle |
|------|------|
| `agent` | Le LLM décide : répondre directement ou appeler l'outil de recherche |
| `retrieve` | Interroge ChromaDB via similarité sémantique (top-k = 6) |
| `grade` *(décision `documents_pertinents`)* | Demande au LLM d'évaluer la pertinence des documents → `generate` ou `rewrite` |
| `generate` | Génère la réponse finale à partir du contexte filtré, en citant les sources (fichier + page) |
| `rewrite` | Reformule la question et reboucle vers l'agent (anti-boucle : 2 reformulations max) |

## Stack technique

| Composant | Technologie |
|-----------|-------------|
| Orchestration agentique | LangGraph |
| LLM | Ollama — **Llama 3.2 3B** (local) |
| Embeddings | `nomic-embed-text` (Ollama, local) |
| Base vectorielle | ChromaDB (persistance locale) |
| Chargement documents | pypdf |
| Mémoire conversationnelle | LangGraph `MemorySaver` (thread_id) |
| Interface web | Gradio |
| Langage | Python 3.10+ |

## Structure du projet

```
AI-AGENTIC-EVALUATION/
│
├── requirements.txt              # Dépendances Python
├── app.py                        # Point d'entrée — interface web Gradio (chat + évaluation)
├── visualize.py                  # Génère l'image du graphe (graph.png)
│
├── data/                         # Documents PDF sources (S3, ELB, RDS)
│
├── chroma_db/                    # Base ChromaDB persistée (non versionnée)
│
├── src/
│   ├── config.py                 # Configuration centrale (modèles, chemins, paramètres)
│   ├── ingestion.py              # Chargement, chunking, vectorisation des PDF
│   ├── retriever.py              # Ouverture de la base vectorielle (helper partagé)
│   ├── tools.py                  # Outils de l'agent (recherche docs + liste des thèmes)
│   └── graph.py                  # Construction et compilation du graphe (l'agent)
│
└── evaluation/
    ├── evaluate.py               # Script d'évaluation automatique (20 questions)
    ├── resultats_evaluation.md   # Résultats (lisibles)
    └── resultats_evaluation.csv  # Résultats (données brutes)
```

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/AI-AGENTIC-EVALUATION.git
cd AI-AGENTIC-EVALUATION
```

### 2. Créer l'environnement virtuel

```bash
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les modèles Ollama

Aucune clé API n'est nécessaire : tout tourne en local via [Ollama](https://ollama.com/).

```bash
ollama pull llama3.2:3b        # le LLM (génération des réponses)
ollama pull nomic-embed-text   # le modèle d'embeddings (recherche)
```

## Utilisation

Toutes les commandes se lancent depuis la **racine du projet**.

### Construire le vectorstore (première fois)

```bash
python -m src.ingestion
```

### Mode interactif (interface web Gradio)

```bash
python app.py
```

```
============================================================
  Assistant AWS — Agentic RAG (LangGraph + Ollama)
  Ouvre http://127.0.0.1:7860 dans le navigateur.
============================================================

Question : What is Amazon S3?

Recherche en cours...
------------------------------------------------------------
Amazon S3 (Simple Storage Service) est un service de stockage
d'objets... [Source: s3-userguide.pdf, page 1]
------------------------------------------------------------
```

### Visualiser le graphe LangGraph

```bash
python visualize.py
```

### Lancer l'évaluation complète (20 questions)

```bash
python -m evaluation.evaluate        # les 20 questions
python -m evaluation.evaluate 1      # test rapide (1 simple + 1 complexe)
```

### Autres commandes

```bash
python -m src.graph          # tester l'agent en ligne de commande
```

## Base documentaire

Les sources suivantes (documentation officielle AWS, en anglais) sont vectorisées depuis le
dossier `data/` :

| Document | Thème |
|----------|-------|
| `s3-userguide.pdf` | Amazon S3 — stockage d'objets |
| `elb-ug.pdf` | Elastic Load Balancing — répartition de charge |
| `rds-gsg.pdf` | Amazon RDS — bases de données relationnelles |

Les grands guides sont limités à **150 pages** (`MAX_PAGES_PER_PDF`) pour borner le temps de
vectorisation. Des PDF supplémentaires placés dans `data/` seront automatiquement ingérés au
prochain `python -m src.ingestion`.

## Évaluation du système

Le système a été évalué sur **20 questions (10 simples + 10 complexes)**. Pour chaque question on
mesure le **temps de réponse**, les **documents récupérés** (pertinence) et la **réponse générée**
(qualité). Les résultats détaillés sont dans `evaluation/resultats_evaluation.md` / `.csv`.

| Catégorie | Temps moyen* |
|-----------|--------------|
| Questions simples | ~71 s |
| Questions complexes | ~103 s |
| Pertinence des documents | Bonne (le bon guide est récupéré pour chaque question) |

\* Temps mesurés sur **CPU** avec `llama3.2:3b` (modèle choisi pour sa rapidité).

## Fonctionnement de la mémoire

L'agent maintient un historique conversationnel via le **checkpointing LangGraph**
(`MemorySaver`). Chaque session est identifiée par un `thread_id` : le même identifiant permet à
l'agent de se souvenir des échanges précédents au sein d'une même conversation.

```python
from src.graph import build_agent, ask

app = build_agent()

# Même thread_id = l'agent se souvient du contexte
answer1 = ask(app, "What is Amazon S3?", thread_id="session-1")
answer2 = ask(app, "What are its storage classes?", thread_id="session-1")
```

## Limites et pistes d'amélioration

- **Corpus réduit** : seules les premières pages des grands guides sont vectorisées (limite de
  150 pages) pour borner le temps de vectorisation ; le corpus pourrait être étendu.
- **Pas de fallback web** : l'agent ne s'appuie que sur la base locale. Un outil de recherche web
  (ex. DuckDuckGo) pourrait servir de repli quand aucun document pertinent n'est trouvé.
- **Pas de reranking** : ajouter un cross-encoder pour affiner le classement des passages
  récupérés (au-delà du simple top-k) améliorerait la précision.
- **Embeddings mono-langue** : `nomic-embed-text` est optimisé pour l'anglais ; un modèle
  multilingue serait nécessaire pour interroger en français.
- **Évaluation manuelle** : la qualité des réponses est appréciée manuellement ; intégrer un
  framework comme RAGAS rendrait l'évaluation plus rigoureuse.
