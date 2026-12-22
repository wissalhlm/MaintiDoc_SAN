# MaintiDoc Automobile — Assistant RAG Multimodal de Diagnostic & Maintenance

Plateforme d'assistance documentaire **automobile** : le corpus `data/documents/automobile/` contient 16 documents techniques (guides HELLA, manuels de maintenance, schémas électriques) couvrant les axes éclairage, capteurs, climatisation, échappement/post-traitement et électricité/faisceaux. La plateforme combine **stockage vectoriel persistant Qdrant**, **recherche hybride texte + images avec fusion RRF**, **reranking cross-encoder**, **orchestration agentique LangGraph**, **outils MCP (équipements, historique, tickets avec validation humaine)** et une interface **Streamlit** authentifiée.

> **Périmètre :** l'ensemble des 7 étapes de la feuille de route est implémenté. La couche MCP (véhicules `VEH-2000` à `VEH-2009`, historique, ordres de réparation) est une **démonstration agentique fictive** adossée à une base **SQLite** (`storage/mcp/demo.db`) ; le serveur MCP expose exactement 3 outils en stdio ou streamable-http. Un client **Telegram** (Bot API) et une **API FastAPI** sont fournis ; le déploiement multi-services utilise **Docker Compose** (interface, API, Qdrant, MCP, MLflow).

---

## 1. Architecture du projet

```text
MaintiDoc_SAN/
├── streamlit_app.py                   # Application web active (auth, RBAC, UI professionnelle)
├── app.py                              # Prototype Streamlit historique conservé (4 espaces)
├── config/
│   ├── settings.py                     # Paramètres centralisés (.env / variables d'env)
│   ├── domain.py                       # Chargeur de config métier (domain.yaml)
│   ├── domain.yaml                     # Domaine automobile : axes, prompts, retrieval, MCP
│   └── logging_config.py               # Journalisation console + fichier logs/maintidoc.log
├── data/
│   ├── documents/
│   │   ├── automobile/                 # Corpus PDF automobile (16 documents techniques)
│   │   └── _hors_sujet/                # Documents exclus du domaine (non indexés)
│   ├── corpus.csv                      # Registre métier des documents (document_id AUTO-*)
│   └── evaluation/                     # Dataset de questions automobiles + rapports
├── storage/
│   ├── qdrant/                         # Qdrant local persistant (collections texte + images)
│   ├── processed/                      # Registre documentaire + manifestes + images
│   ├── images/                         # Images extraites (chemins relatifs storage/)
│   ├── mcp/                            # Données MCP simulées (equipment.json, tickets.json)
│   ├── tickets/                        # Brouillons/tickets applicatifs
│   ├── auth_users.json                 # Comptes bcrypt (admin / technician)
│   ├── audit.jsonl                     # Journal d'audit applicatif
│   └── models/                         # Modèles reranker adaptés éventuels
├── src/
│   ├── ingestion/
│   │   ├── pdf_pipeline.py             # Extraction PyMuPDF : texte, tableaux, OCR, tuiles schémas
│   │   ├── corpus_catalog.py           # Métadonnées corpus.csv (document_id AUTO-*)
│   │   └── metadata_manager.py         # Registre documentaire + manifestes JSON
│   ├── embeddings/
│   │   ├── text_embedder.py            # BGE-M3 (CPU) si installé, sinon hashing FR déterministe
│   │   └── visual_embedder.py          # CLIP ViT-B/32 (CPU) si installé, sinon repli visuel léger
│   ├── vectorstore/
│   │   ├── qdrant_store.py             # Collections texte + visuel, recherche, RBAC
│   │   └── indexer.py                  # Indexation incrémentale SHA-256 (DocumentIndexer)
│   ├── retrieval/
│   │   ├── retrieval.py                # Recherche hybride, RRF, reranker cross-encoder
│   │   ├── reranker_adapter.py         # Calibration / fine-tuning du reranker domaine
│   │   └── citations.py                # Validation structurelle des citations
│   ├── llm/
│   │   ├── ollama_client.py            # Client Ollama (texte + vision, JSON robuste)
│   │   ├── response_generator.py       # Génération de réponse + repli extractif local
│   │   └── prompt_templates.py         # Prompt système de repli (domain.yaml prioritaire)
│   ├── agents/
│   │   ├── workflow.py                 # Orchestration agentique (run_agent, intentions)
│   │   ├── nodes.py                    # Nœuds : retrieval, classification, reformulation
│   │   ├── tools.py                    # Outils MCP planifiés/exécutés
│   │   └── state.py                    # État de l'agent
│   ├── mcp/
│   │   ├── server.py                   # Serveur MCP : 3 outils (stdio + streamable-http)
│   │   ├── client.py                   # Client MCP (stdio ou MAINTIDOC_MCP_URL)
│   │   ├── demo_db.py                  # Base SQLite fictive (10 véhicules, 40 interventions)
│   │   └── approval_token.py           # Jeton HMAC lié utilisateur + contenu exact
│   ├── api/
│   │   └── app.py                      # API FastAPI : /health, /v1/ask, /v1/approve, /v1/metrics
│   ├── telegram/
│   │   └── bot.py                      # Client Telegram (Bot API httpx, bouton d'approbation)
│   ├── human_review/
│   │   └── approval_manager.py         # Approbation / rejet humain des tickets (file UI)
│   ├── evaluation/                     # Dataset, métriques, scénarios (~160), rapports
│   ├── security/                       # Authentification bcrypt, RBAC, audit, validation
│   ├── common/                         # Modèles de données + exceptions métier
│   ├── utils/                          # Helpers (tokenisation, chemins, JSON atomique)
│   └── services/
│       └── runtime.py                  # Runtime unifié (indexeur + retriever + agent + compat UI)
├── tests/                              # Tests unitaires + intégration + E2E Streamlit
├── scripts/                            # index, ask, éval, seed MCP, migration Qdrant, demos
├── .env.example
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

---

## 2. Adaptation matérielle (Windows, 16 Go RAM, sans GPU NVIDIA)

- **Aucun serveur Docker requis** : Qdrant fonctionne en mode local persistant sur disque (`storage/qdrant/`).
- **Modèle Ollama unique** : **`qwen3-vl:4b-instruct`** est utilisé à la fois pour le texte (`MAINTIDOC_LLM_MODEL`) et la vision (`MAINTIDOC_VISION_LLM_MODEL`), avec `think=false`, `num_ctx` réduit, `num_predict` borné et un prompt limité aux preuves récupérées. Il n'est sollicité en mode vision que si une image est déposée dans l'UI ou si la question demande explicitement une analyse d'image. Les images sont compressées (max 768 px, JPEG q80) et une seule image est jointe à la fois. Le reranker cross-encoder et BGE-M3 restent activés. **Requis : Ollama >= 0.12.7.**
- **Traitements strictement séquentiels** : extraction PDF → embeddings texte → embeddings visuels → génération LLM.
- **Recherche image à la demande** : la branche CLIP/Qdrant visuel ne tourne que si `MAINTIDOC_VISUAL_SEARCH_ENABLED=true` et que la question est explicitement visuelle ou qu'une `visual_query` est fournie (`MAINTIDOC_VISUAL_SEARCH_ON_DEMAND=true`).
- **Mode dégradé automatique (`auto`)** : si `sentence-transformers` est installé, utilise `BAAI/bge-m3` et `clip-ViT-B-32` sur CPU ; sinon bascule sur les embedders légers déterministes sans bloquer l'application.
- **Repli LLM** : si Ollama est indisponible, `ResponseGenerator` bascule sur un répondant extractif local qui cite les passages récupérés (statut `answered` avec citations, jamais de contenu inventé).

---

## 3. Installation et lancement sous Windows (PowerShell + VS Code)

```powershell
cd .\MaintiDoc_SAN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env   # optionnel
```

### Vérifier Ollama et les modèles

```powershell
ollama list
ollama pull qwen3-vl:4b-instruct
```

### Lancer les tests automatisés

```powershell
pytest -q
```

### Vérifications rapides avant l'interface

```powershell
python scripts/healthcheck.py
python scripts/index_documents.py --list
python scripts/ask_question.py "Quelles précautions avant de remplacer un ballast xénon ?" --roles technician
python scripts/run_evaluation.py --mode retrieval --top-pages 5
python scripts/run_evaluation.py --mode answer --max-questions 2 --roles admin
python scripts/tune_reranker.py --mode calibration
```

### Lancer l'application web Streamlit

```powershell
python -m streamlit run streamlit_app.py
```

L'application active s'ouvre sur `http://localhost:8501`. Le prototype historique reste disponible via `python -m streamlit run app.py` (port différent si besoin).

---

## 4. Scénario de démonstration pas-à-pas

1. **Indexation du corpus** : lancer `python scripts/index_documents.py` (scanne `data/documents/automobile/**/*.pdf`, exclut `_hors_sujet/`) ou importer un PDF via l'interface. Observer les compteurs Qdrant et recliquer une seconde fois pour démontrer que la réindexation inutile est évitée (`SHA-256`).
2. **Espace Question — Assistant documentaire** :
   - Poser : *« Quelles précautions de sécurité faut-il respecter avant d'intervenir sur un ballast de phare au xénon ? »* → vérifier la réponse, les citations (`AUTO-XXX:pN:element`) et le panneau des preuves.
   - Poser : *« Comment contrôler le fonctionnement d'une sonde lambda ? »* → réponse issue du guide HELLA capteurs.
   - Poser : *« Quels sont les symptômes d'un compresseur de climatisation défectueux ? »* → passage climatisation.
   - Poser : *« Quel est le rôle du FAP et des systèmes de post-traitement ? »* → documents échappement.
   - Poser : *« À quoi correspond le schéma du faisceau moteur HDI ? »* → réponse multimodale avec tuile de schéma (`AUTO-SCH-HDI-001`).
   - Poser : *« Quel est l'historique des interventions du véhicule VEH-2000 ? »* → routage MCP `get_equipment_history()`.
   - Poser : *« Préparer un ticket pour VEH-2000 : remplacement sonde lambda amont suite à défaut DTC P0135 »* → récapitulatif + **validation humaine obligatoire** avant création.
3. **Historique des véhicules** : sélectionner `VEH-2000` ou `VEH-2001` et consulter les événements via MCP.
4. **Ordres de réparation** : vérifier l'apparition du ticket créé, tester une seconde création identique pour observer la **prévention anti-doublon** (idempotence), et consulter le journal d'audit.

---

## 5. Déploiement Docker Compose (multi-services)

```bash
docker compose build
docker compose up -d            # qdrant + mcp + api + ui + mlflow
docker compose --profile telegram up -d telegram   # optionnel (nécessite TELEGRAM_BOT_TOKEN)
```

| Service | Rôle | Port |
|---|---|---|
| `ui` | Interface Streamlit (question + photo, citations cliquables, approbation d'ordre) | 8501 |
| `api` | API FastAPI `/v1/ask`, `/v1/approve`, `/v1/metrics` | 8000 |
| `qdrant` | Serveur vectoriel (collections `maintidoc_text`/`maintidoc_images`) | 6333 |
| `mcp` | Serveur MCP streamable-http (`/mcp`, `/healthz`) — 3 outils, RBAC par en-têtes | 8001 |
| `mlflow` | Suivi d'expériences (`maintidoc-rag`) | 5000 |
| `telegram` | Client Telegram (profil optionnel) | — |

- **Première migration** : au démarrage de `api`, si le serveur Qdrant est vide et qu'un index local `storage/qdrant/` existe, les collections sont migrées automatiquement (sinon : `python scripts/migrate_qdrant_to_server.py --url http://localhost:6333`).
- **Healthchecks** : chaque service expose `/health` ou `/healthz` ; `docker compose ps` doit afficher `healthy`.
- **Monitoring** : `GET /v1/metrics` (latences médiane/p95, statuts, refus d'accès, erreurs — journal `storage/metrics.jsonl`) et page **Dashboard** de l'UI ; runs MLflow pour l'évaluation.
- **Secrets** : `MAINTIDOC_APPROVAL_HMAC_SECRET`, `MAINTIDOC_ADMIN_PASSWORD`, `MAINTIDOC_TECH_PASSWORD`, `TELEGRAM_BOT_TOKEN` via `.env` (jamais dans le code).

### Client Telegram

```bash
export TELEGRAM_BOT_TOKEN=...   # via @BotFather
export MAINTIDOC_API_URL=http://localhost:8000
docker compose --profile telegram up -d telegram
# ou hors Docker : python -m src.telegram.bot
```

Le bot relaie messages **et photos** vers `/v1/ask` ; si la réponse propose un ordre de réparation, un bouton **« Approuver et créer »** déclenche `/v1/approve` (jeton HMAC émis côté API, RBAC côté serveur MCP).

---

## 6. Les 5 démonstrations

| # | Démonstration | Commande / chemin |
|---|---|---|
| 1 | **Question documentaire** (texte + citations cliquables + validation sémantique) | UI → Question, ou `python scripts/ask_question.py "..."` |
| 2 | **Question image / schéma HDI** (tuile `AUTO-SCH-HDI-001`, image citée) | UI → photo + question courte, ou scénario `IMG-*` |
| 3 | **Historique & ordres MCP** (10 véhicules fictifs SQLite, RBAC serveur) | UI → « Historique véhicules » / « Ordres », outils `get_vehicle_history`, `get_open_repair_orders` |
| 4 | **Approbation humaine d'ordre** (brouillon → jeton HMAC → création idempotente) | UI → ordre proposé → « Approuver » ; Telegram → bouton inline ; API → `POST /v1/approve` |
| 5 | **Évaluation & fine-tuning** (160 scénarios, métriques, reranker split par document, MLflow) | `python scripts/run_scenarios.py --mode all` ; `python scripts/train_reranker_step6.py` ; `python scripts/run_evaluation.py` |

Scripts reproductibles : `scripts/index_documents.py` (indexation incrémentale), `scripts/seed_mcp_db.py --reset|--verify`, `scripts/build_scenarios.py`, `scripts/migrate_qdrant_to_server.py`, `scripts/healthcheck.py`, `scripts/step2_citation_proof.py`.

---

## 7. Limites connues et honnêteté technique

- Les données véhicules (`VEH-2000` à `VEH-2009`), interventions et ordres de réparation sont **fictives**, stockées dans une base **SQLite** (`storage/mcp/demo.db` ou volume `mcp-data`) — le serveur MCP impose RBAC, jeton HMAC et idempotence à chaque appel.
- Le corpus automobile (`data/documents/automobile/`) contient des documents techniques constructeurs ; les schémas grand format (ex. faisceau HDI) sont traités par tuiles haute résolution pour préserver la lisibilité.
- La validation des citations est **sémantique** (score reranker + recouvrement lexical, seuil 0,35) : les citations non supportées sont retirées et signalées en incertitude ; une revue humaine reste recommandée.
- Le client Telegram utilise la **Bot API** (httpx) sans dépendance externe ; le bouton d'approbation repose sur un registre en mémoire (les actions non approuvées expirent au redémarrage du bot).
- Le serveur MCP en mode `streamable-http` est **sans état** (`stateless_http`) : chaque session porte l'identité via en-têtes `x-mcp-user-id`/`x-mcp-user-roles` — à ne pas exposer sans TLS/proxy authentifié en production.
- Sur CPU seul (16 Go RAM sans GPU), les questions texte et vision utilisent le même modèle `qwen3-vl:4b-instruct` ; une analyse vision explicite reste plus lente et une seule image maximum est envoyée par requête ; p95 mesuré ≈ 44 s sur les 160 scénarios d'évaluation.
- L'OCR des pages sans couche texte utilise **RapidOCR** (ONNX, local) ; aucune donnée ne quitte la machine.
- Sur CPU seul (16 Go RAM sans GPU), les questions texte et vision utilisent le même modèle `qwen3-vl:4b-instruct` ; une analyse vision explicite reste plus lente (typiquement plusieurs dizaines de secondes à quelques minutes selon la charge) et une seule image maximum est envoyée par requête.
