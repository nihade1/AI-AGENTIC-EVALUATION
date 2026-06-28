"""
test_setup.py
-------------
Petit script de vérification : confirme qu'Ollama, le LLM et le modèle
d'embeddings sont bien installés et fonctionnent.
À lancer UNE fois après l'installation :  python test_setup.py
"""

from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1) On teste le LLM (le modèle qui génère les réponses)
print("Test du LLM (llama3.1:8b)...")
llm = ChatOllama(model="llama3.1:8b")
reponse = llm.invoke("Dis bonjour en une seule phrase.")
print("  -> Réponse du LLM :", reponse.content)

# 2) On teste le modèle d'embeddings (qui transforme le texte en vecteurs)
print("\nTest des embeddings (nomic-embed-text)...")
emb = OllamaEmbeddings(model="nomic-embed-text")
vecteur = emb.embed_query("Amazon S3 est un service de stockage d'objets.")
print("  -> Taille du vecteur d'embedding :", len(vecteur), "nombres")

print("\n[OK] Tout fonctionne ! Tu peux passer a la suite.")
