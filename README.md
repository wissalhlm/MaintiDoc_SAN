# MaintiDoc Automobile

Assistant documentaire de diagnostic et de maintenance automobile. Il répond aux questions à partir de documents PDF et cite ses sources.

## Fonctionnalités

- Recherche hybride dans Qdrant (texte et images), fusion RRF et reranking
- Orchestration par agents LangGraph
- Serveur MCP à 3 outils : `get_equipment_history`, `get_open_tickets`, `create_ticket`
- Création de ticket uniquement après approbation humaine
- API FastAPI, interface Gradio, bot Telegram (texte, photo, vocal, avatar)
- Suivi avec MLflow et LangSmith (optionnel)

Les véhicules, interventions et tickets de démonstration sont fictifs.

## Démarrage avec Docker

Prérequis : Docker Desktop et [Ollama](https://ollama.com) lancé sur la machine.

```bash
ollama pull qwen3-vl:4b-instruct
cp .env.example .env        # puis renseigner les secrets
docker compose up -d --build
docker compose exec api python scripts/index_documents.py
```

| Service | Adresse |
|---|---|
| Interface Gradio | http://localhost:7860 |
| API | http://localhost:8000/health |
| Qdrant | http://localhost:6333 |
| MCP | http://localhost:8001/healthz |
| MLflow | http://localhost:5000 |

Comptes : `admin` et `technician`. Les mots de passe viennent de `.env` ; sinon ils sont générés dans `storage/bootstrap_credentials.txt`.

## Documents

Les PDF ne sont pas versionnés dans Git. Placez-les dans `data/documents/automobile/`. Le dossier `_hors_sujet/` n'est pas indexé.

### Ajouter un PDF

1. Copier le fichier dans `data/documents/automobile/`.
2. Ajouter une ligne dans `data/corpus.csv` avec un `document_id` unique, le chemin, l'axe et les droits.
3. Indexer ce seul fichier :

```bash
docker compose exec api python scripts/index_documents.py "data/documents/automobile/mon_fichier.pdf"
docker compose restart api
```

Il n'est pas nécessaire de reconstruire le projet ni de réindexer les autres documents.

Commandes utiles : `--list`, `--reindex ID`, `--delete ID`.

### Voyants du tableau de bord

`voyants-tableau-de-bord.pdf` (`AUTO-VOY-001`) est un guide général. Le manuel du véhicule reste prioritaire. Exemples de questions :

- « Le voyant de pression d'huile rouge est allumé, que faire ? »
- « Mon voyant moteur clignote, puis-je continuer à rouler ? »
- « Que signifie le voyant ABS ? »

## Bot Telegram

Renseigner dans `.env` : `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USERS` (`id_telegram:username`) et `MAINTIDOC_API_SERVICE_TOKEN`.

```bash
docker compose --profile telegram up -d --build
```

Commandes : `/aide`, `/historique VEH-2000`. Le bot traite chaque message séparément (pas de mémoire de conversation) et ne gère pas les appels vocaux.

## Tests et évaluation

```bash
pip install -r requirements.txt
pytest -q
python scripts/run_evaluation.py --mode retrieval --top-pages 5
```

## Structure

```text
config/        paramètres et configuration métier (domain.yaml)
src/           agents, API, ingestion, recherche, MCP, sécurité, Telegram
scripts/       indexation, évaluation, administration
data/          corpus.csv, documents/, évaluation
docker/        Dockerfiles
tests/         tests automatisés
gradio_app.py  interface web
```

## Limites

- Sur CPU seul, les réponses peuvent être lentes.
- Les citations doivent être vérifiées avant toute intervention.
- En production, placer les services derrière TLS et remplacer tous les secrets par défaut.
