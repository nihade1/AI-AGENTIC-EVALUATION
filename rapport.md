# Rapport – Système Agentic RAG sur la documentation AWS

**Master IIBDCC (SMA & IAD)** — Évaluation de fin de module
**Encadrante :** Prof. RETAL Sara
**Étudiant :** Nihade Ouassekssou
**Date :** 28 juin 2026

---

## 1. Introduction et objectif

Les systèmes **RAG** (Retrieval-Augmented Generation) améliorent les réponses des modèles de
langage en s'appuyant sur une base documentaire externe, ce qui réduit les hallucinations et
permet de répondre à partir de sources précises. L'approche **Agentic RAG** va plus loin : elle
ajoute des capacités de **raisonnement, de décision et d'utilisation d'outils**.

L'objectif de ce projet est de concevoir un agent intelligent capable de répondre à des
questions sur les services **AWS** (Amazon S3, Elastic Load Balancing, Amazon RDS) à partir de
la documentation officielle. Conformément à la consigne, l'agent est construit **avec
LangGraph** (et non avec `create_agent` de LangChain), afin de bâtir manuellement la boucle de
raisonnement. L'ensemble fonctionne **localement** grâce à **Ollama**, sans service payant.

## 2. Démarche suivie

Le projet a été réalisé de manière incrémentale, en validant chaque étape avant de passer à la
suivante :

1. **Construction de la base documentaire.** Quatre guides officiels AWS (PDF) ont d'abord été
   réunis. Un problème a été identifié : les documents étaient **mixtes** (un en français, trois
   en anglais). Or le modèle d'embeddings utilisé associait mal une question française à un
   document anglais. La solution retenue a été d'**uniformiser le corpus en anglais** (trois
   guides : S3, ELB, RDS), ce qui a rendu la recherche fiable. *(Les questions se posent donc en
   anglais.)*

2. **Prétraitement et vectorisation.** Les PDF sont chargés, le texte est découpé en
   **morceaux (chunks)** d'environ 1000 caractères avec un chevauchement de 150, puis chaque
   morceau est transformé en **vecteur** et stocké dans une base **Chroma**.

3. **Développement des outils**, puis **construction du graphe LangGraph** (l'agent), avec son
   état et sa mémoire.

4. **Visualisation** du graphe, puis **évaluation** quantitative du système.

**Technologies :** Python, Ollama (`llama3.2:3b` pour la génération, `nomic-embed-text` pour les
embeddings), LangChain, LangGraph, Chroma (base vectorielle) et Gradio (interface web).

## 3. Fonctionnement du système

### 3.1 Prétraitement et vectorisation
Le script `ingestion.py` lit les PDF (en limitant le nombre de pages pour maîtriser le temps de
calcul), découpe le texte avec `RecursiveCharacterTextSplitter`, génère les embeddings via
Ollama et les enregistre dans Chroma. Chaque morceau conserve sa **source** (fichier + numéro de
page), ce qui assure la **traçabilité** des réponses. Au total, **757 morceaux** ont été
vectorisés.

### 3.2 Les outils de l'agent
Deux outils ont été créés (`tools.py`) :
- `search_aws_docs` : recherche les passages pertinents dans la base vectorielle ;
- `list_available_topics` : indique les services couverts par la base.

### 3.3 L'agent LangGraph
Le cœur du système (`graph.py`) est un **graphe** dont l'exécution est illustrée ci-dessous :

![Graphe de l'agent](graph.png)

- **State (l'état)** : une structure qui circule entre les étapes ; elle contient l'historique
  des messages et un compteur de reformulations.
- **Nœuds :**
  - `agent` : le LLM **décide** s'il doit chercher (appeler un outil) ou répondre directement ;
  - `retrieve` : exécute l'outil de recherche ;
  - `generate` : rédige la réponse finale à partir des passages, en citant les sources ;
  - `rewrite` : reformule la question si les passages ne sont pas pertinents.
- **Arêtes conditionnelles (les décisions)** : `faut_il_chercher` (faut-il appeler un outil ?)
  et `documents_pertinents` (les passages sont-ils pertinents ? → `generate` ou `rewrite`).
- **Boucle et garde-fou** : si les documents sont jugés non pertinents, l'agent **reformule** et
  recommence (au maximum 2 fois) afin d'éviter une boucle infinie.
- **Mémoire** : un `MemorySaver` (checkpointer) permet à l'agent de **se souvenir de la
  conversation** (identifiée par un `thread_id`).

Ce fonctionnement illustre les quatre piliers de l'Agentic RAG : **décision**, **utilisation
d'outils**, **jugement de la pertinence** et **planification** (reformulation/itération).

### 3.4 Interface
Une interface web (`app.py`, Gradio) offre deux onglets : un **chat** pour dialoguer avec
l'agent et un onglet **évaluation** qui lance automatiquement les 20 questions de test.

## 4. Résultats de l'évaluation

Le système a été évalué sur **10 questions simples** et **10 questions complexes**. Pour chaque
question, trois éléments sont mesurés : le **temps de réponse**, les **documents récupérés**
(pertinence) et la **réponse générée** (qualité).

| Indicateur | Résultat |
|---|---|
| Questions traitées | 20 / 20 (réponse obtenue pour chacune) |
| Temps moyen – questions simples | ~71 s |
| Temps moyen – questions complexes | ~103 s |
| Pertinence des documents | Bonne : le bon guide est récupéré pour chaque question |

**Analyse.** La **pertinence documentaire** est satisfaisante : les questions sur S3, ELB et RDS
récupèrent bien les passages des guides correspondants, avec citation des pages. La **qualité**
des réponses est globalement bonne, surtout sur les questions factuelles (définitions, listes).
Les **questions complexes** sont plus lentes car l'agent effectue plusieurs appels au modèle
(décision, jugement, génération) et produit des réponses plus détaillées. Le temps de réponse
relativement élevé s'explique par l'exécution **locale sur CPU** (sans carte graphique).

## 5. Limites et pistes d'amélioration

- **Modèle de langage.** Le modèle `llama3.2:3b`, choisi pour sa rapidité sur CPU, synthétise
  moins bien qu'un modèle plus grand ; certaines réponses restent superficielles (ex. les étapes
  détaillées de démarrage de RDS). Utiliser `llama3.1:8b` améliorerait la qualité, au prix de la
  vitesse.
- **Recherche.** Augmenter le nombre de passages récupérés (`TOP_K`) ou ajouter un
  **re-classement** (re-ranking) permettrait de mieux capter les contenus très précis.
- **Multilinguisme.** Adopter un modèle d'embeddings multilingue (ex. `bge-m3`) autoriserait des
  questions en français sur des documents anglais, et permettrait d'enrichir le corpus dans les
  deux langues.
- **Performance.** L'exécution sur GPU réduirait fortement les temps de réponse.
- **Corpus.** La base a été volontairement réduite (premières pages des grands guides) pour
  limiter le temps de vectorisation ; elle pourrait être étendue à davantage de services AWS.

## 6. Conclusion

Ce projet a permis de concevoir un **agent Agentic RAG complet et fonctionnel** : de la
construction de la base documentaire jusqu'à l'évaluation, en passant par la création d'outils et
la modélisation explicite du raisonnement avec **LangGraph** (état, nœuds, décisions, mémoire).
Le système répond correctement aux questions AWS en citant ses sources, et l'évaluation confirme
la pertinence de la recherche. Les limites identifiées (qualité du modèle local, vitesse,
multilinguisme) ouvrent des pistes d'amélioration concrètes et réalistes.
