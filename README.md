# MaintiDoc — Plateforme RAG Multimodale, Agentique & Sécurisée (Étapes 1 à 7)

Projet intégrateur indépendant d'assistance documentaire pour le **droit marocain** : le corpus `data/documents/juridique_marocain/` contient 29 textes juridiques (constitution, codes, lois, dahirs, décrets, bulletins officiels) en français et en arabe. La plateforme combine **stockage vectoriel persistant Qdrant**, **recherche hybride texte + tableaux + images avec fusion RRF**, **orchestration agentique LangChain / LangGraph**, **intégration MCP réelle (serveur + client stdio)** et **validation humaine obligatoire avant toute création de ticket**.

> **Périmètre :** les 7 étapes de la feuille de route sont implémentées dans le code (hors client Telegram/Discord). Sont inclus : adaptation/calibration ciblée du reranker (`scripts/tune_reranker.py`), boucle contrôlée de réécriture de requête, chemin rapide MCP sans appel LLM sur requêtes purement opérationnelles, et observabilité des latences par étape. Restent à valider en conditions réelles : build Docker (daemon indisponible lors des tests), OCR sur PDF réellement scanné, et évaluation LLM complète `run_evaluation.py --mode answer`. La couche MCP (équipements `SAN-LAB`, historique, tickets) reste une **démonstration agentique fictive** indépendante du corpus juridique. Les données MCP/tickets sont **simulées** ; Telegram/Discord restent hors périmètre.

---

## 1. Architecture du projet

```text
MaintiDoc_SAN/
├── streamlit_app.py                   # Application web active (auth, RBAC, UI professionnelle)
├── app.py                              # Prototype Streamlit historique conservé (4 espaces)
├── config/
│   ├── settings.py                     # Paramètres centralisés (.env / variables d'env)
│   └── logging_config.py               # Journalisation console + fichier logs/maintidoc.log
├── data/
│   ├── documents/                      # Corpus PDF juridique marocain (juridique_marocain/**)
│   ├── raw/                            # PDF sources pour scripts/index_documents.py
│   ├── processed/                      # Ancien manifeste prototype (historique)
│   ├── qdrant/                         # Ancienne base prototype (historique)
│   ├── demo_maintenance/               # Base MCP stdio historique (equipment, history, tickets, audit)
│   └── evaluation/                     # Dataset + rapports d'évaluation
├── storage/
│   ├── qdrant/                         # Qdrant local persistant actif (maintidoc_text / maintidoc_images)
│   ├── processed/                      # Registre documentaire + manifestes + images (architecture active)
│   ├── mcp/                            # Données MCP simulées actives (equipment, tickets)
│   ├── tickets/                        # Brouillons/tickets applicatifs
│   ├── auth_users.json                 # Comptes bcrypt (admin / technician)
│   └── audit.jsonl                     # Journal d'audit applicatif
├── src/
│   ├── ingestion/
│   │   ├── pdf_extractor.py            # Extraction PyMuPDF (chunks texte, tableaux, schémas PNG)
│   │   └── ocr_helper.py               # OCR optionnel via Tesseract (pytesseract) si disponible
│   ├── embeddings/
│   │   ├── text_embedder.py            # BGE-M3 (CPU) si installé, sinon hashing FR déterministe
│   │   └── visual_embedder.py          # CLIP ViT-B/32 (CPU) si installé, sinon repli visuel léger
│   ├── vectorstore/
│   │   └── qdrant_store.py             # Collections séparées maintidoc_text & maintidoc_visual
│   ├── retrieval/
│   │   ├── hybrid_search.py            # Recherche texte + visuel, fusion RRF (k=60), contexte
│   │   ├── reranker.py                 # Reranker lexical multilingue FR/EN (+ hook CrossEncoder)
│   │   └── citations.py                # Validation structurelle des citations (id + page)
│   ├── llm/
│   │   ├── ollama_llm.py               # Client Ollama qwen3-vl:4b-instruct (JSON robuste, timeout)
│   │   ├── fallback_llm.py             # Répondeur extractif local si Ollama est éteint
│   │   └── factory.py                  # Sélection séquentielle automatique du LLM
│   ├── agents/
│   │   └── workflow.py                 # Graphe d'état LangGraph (9 nœuds, boucles & garde-fous)
│   ├── mcp/
│   │   ├── demo_db.py                  # Persistance JSON atomique et idempotente (données fictives)
│   │   ├── server.py                   # Serveur MCP stdio (SDK mcp>=2, lecture/écriture, audit, validation humaine)
│   │   └── client.py                   # Client MCP officiel ClientSession (stdio, timeouts, traces)
│   └── services/
│       ├── indexing_service.py         # Indexation incrémentale SHA-256 sans réindexation inutile
│       └── runtime.py                  # Assemblage séquentiel mémoire-optimisé (16 Go RAM CPU)
├── tests/
│   ├── test_step1_qdrant.py            # Tests Étape 1 (persistance, collections, dédup SHA-256)
│   ├── test_step2_hybrid_retrieval.py  # Tests Étape 2 (recherche hybride, RRF, rerank, citations)
│   ├── test_step3_langgraph.py         # Tests Étape 3 (routage 4 intentions, abstention, limites)
│   ├── test_step4_mcp.py               # Tests Étape 4 (client/serveur MCP réel, validation humaine)
│   └── test_e2e_streamlit_and_demo.py  # Test E2E scénario 1..10 + AppTest Streamlit
├── .env.example
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

---

## 2. Adaptation matérielle (Windows, 16 Go RAM, sans GPU NVIDIA)

- **Aucun serveur Docker requis** : Qdrant fonctionne en mode local persistant sur disque (`storage/qdrant/`).
- **Modèle Ollama unique (application active `streamlit_app.py`)** : **`qwen3-vl:4b-instruct`** est utilisé à la fois pour le texte (`MAINTIDOC_LLM_MODEL`) et la vision (`MAINTIDOC_VISION_LLM_MODEL`), avec `think=false`, `num_ctx=4096` (texte) / `6144` (vision), `num_predict=256` (texte) / `1024` (vision) et un prompt borné à ~3600 tokens estimés / 5 preuves max. Ce modèle unique évite le chargement/swap de deux modèles dans Ollama ; il n'est sollicité en mode vision que si une image est déposée dans l'UI/CLI ou si la question demande explicitement une analyse d'image. Les images sont compressées (max 768 px, JPEG q80) et une seule image est jointe à la fois. Le reranker cross-encoder et BGE-M3 restent activés. **Requis : Ollama >= 0.12.7.**
- **Traitements strictement séquentiels** : extraction PDF $\rightarrow$ embeddings texte $\rightarrow$ embeddings visuels $\rightarrow$ génération LLM.
- **Image utilisateur** : l'espace question propose un dépôt d'image (png/jpg/jpeg/webp). Elle est transmise à `qwen3-vl:4b-instruct` comme donnée visuelle, jamais comme instruction, et ne remplace pas les citations documentaires.
- **Recherche image à la demande** : la branche CLIP/Qdrant `maintidoc_images` ne tourne que si `MAINTIDOC_VISUAL_SEARCH_ENABLED=true` et que la question est explicitement visuelle ou qu'une `visual_query` est fournie (`MAINTIDOC_VISUAL_SEARCH_ON_DEMAND=true`).
- **Mode dégradé automatique (`auto`)** :
  - Si `sentence-transformers` est installé : utilise `BAAI/bge-m3` et `sentence-transformers/clip-ViT-B-32` sur CPU. Sinon : bascule automatiquement sur les embedders légers déterministes sans bloquer l'application.
  - Pour le prototype `app.py` : si Ollama tourne avec `qwen3-vl:4b-instruct`, utilise `OllamaLLM` (texte + 1 schéma pertinent max) ; sinon bascule sur `ExtractiveLLM` local cité. L'app active `streamlit_app.py` utilise `OllamaService` avec le routage texte/vision décrit ci-dessus.

---

## 3. Installation et lancement sous Windows (PowerShell + VS Code)

Ouvrez un terminal **PowerShell** dans le dossier `MaintiDoc_SAN` :

```powershell
# 1. Se placer dans le dossier du projet
cd .\MaintiDoc_SAN

# 2. Créer l'environnement virtuel Python (.venv)
python -m venv .venv

# 3. Activer l'environnement virtuel dans PowerShell
# (Si PowerShell bloque les scripts : Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
.\.venv\Scripts\Activate.ps1

# 4. Mettre à jour pip et installer les dépendances principales
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. (Optionnel — si vous voulez activer BGE-M3 + CLIP sur CPU ; prévoir ~2.5 Go disque et 4-6 Go RAM)
# pip install sentence-transformers

# 6. Copier le fichier de configuration par défaut (optionnel)
Copy-Item .env.example .env
```

### Vérifier Ollama et les modèles (dans un autre terminal PowerShell)

```powershell
ollama list
# Modèle unique texte + vision (Ollama >= 0.12.7 requis) :
ollama pull qwen3-vl:4b-instruct
# L'ancien modèle texte-only n'est plus nécessaire :
# ollama rm qwen3:4b-instruct-2507-q4_K_M
```

### Lancer les tests automatisés

```powershell
pytest -q
```

### Vérifications rapides avant l'interface

```powershell
python scripts/healthcheck.py
python scripts/index_documents.py --list
python scripts/ask_question.py "ça va ?" --roles technician
python scripts/run_evaluation.py --mode retrieval --top-pages 5
python scripts/run_evaluation.py --mode answer --max-questions 2 --roles admin
python scripts/tune_reranker.py --mode calibration
# Fine-tuning complet CrossEncoder + calibration domaine :
# python scripts/tune_reranker.py --mode full --epochs 2
```

### Lancer l'application web Streamlit

```powershell
streamlit run streamlit_app.py
```

L'application active s'ouvre sur `http://localhost:8501`. Le prototype historique reste disponible via `streamlit run app.py` (port différent si besoin).

---

## 4. Scénario de démonstration pas-à-pas (Soutenance de samedi)

1. **Indexation du corpus** : lancer `python scripts/index_documents.py` (scanne `data/documents/**/*.pdf` récursivement — 29 textes juridiques) ou importer un PDF via l'interface. Observer les compteurs Qdrant et recliquer une seconde fois pour démontrer que la réindexation inutile est évitée (`SHA-256`).
2. **Espace Question — Assistant documentaire** :
   - Poser : *« Quelle est la durée du stage pour devenir notaire selon la loi n° 32-09 ? »* $\rightarrow$ vérifier la réponse, les citations (`Pxx-TABxx` / `Pxx-TEXT-xx`) et ouvrir le panneau des preuves + trace LangGraph.
   - Poser : *« Quelle durée de conservation des documents prévoit la loi n° 43-05 ? »* (réponse attendue : dix ans).
   - Poser : *« Quel est l'historique des interventions de l'équipement SAN-LAB-2000 ? »* $\rightarrow$ routage automatique vers MCP `get_equipment_history()`.
   - Poser : *« Quels sont les tickets de maintenance ouverts actuellement ? »* $\rightarrow$ routage automatique vers MCP `get_open_tickets()`.
   - Poser : *« Préparer un ticket pour SAN-LAB-2000 : Alerte AL-04 capacité volume VOL-DB à 91 %, vérification tendance requise »* $\rightarrow$ vérifier que le système affiche un **récapitulatif** et **bloque toute écriture** en attendant votre clic sur **Confirmer**.
3. **Espace 3 — Historique des équipements** : sélectionner `SAN-LAB-2000` ou `SAN-LAB-2001` et consulter les interventions via MCP.
4. **Espace 4 — Tickets de maintenance** : vérifier l'apparition du ticket créé (`TKT-003`), tester une seconde création identique pour observer la **prévention anti-doublon MCP**, et consulter le journal de traçabilité des appels MCP.

---

## 5. Limites connues et honnêteté technique

- Les données d'équipements (`SAN-LAB-2000`, `SAN-LAB-2001`), d'historique (`INC-104`..`INC-130`) et de tickets (`TKT-001`..) sont **fictives** et stockées localement dans `data/demo_maintenance/` — elles illustrent la couche agentique MCP, indépendante du corpus juridique.
- Le corpus juridique (`data/documents/juridique_marocain/`) contient des textes officiels marocains en français et en arabe ; les PDF les plus anciens sont des scans BO dont la couche texte peut contenir des artefacts d'OCR.
- La validation des citations vérifie structurellement que chaque couple `(id, page)` cité appartient aux preuves réellement transmises au LLM ; la vérification sémantique fine reste soumise à l'opérateur humain.
- L'OCR sur images scannées (`pytesseract`) nécessite l'installation du binaire Windows **Tesseract-OCR** pour être actif sur les pages sans couche texte.
- Sur CPU seul (16 Go RAM sans GPU), les questions texte et vision utilisent le même modèle `qwen3-vl:4b-instruct` sans `think`, ce qui évite le swap entre deux modèles Ollama. Une analyse vision explicite reste plus lente (typiquement plusieurs dizaines de secondes à quelques minutes selon la charge) ; une seule image maximum est alors envoyée par requête.
