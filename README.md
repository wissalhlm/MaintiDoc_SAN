# MaintiDoc Automobile

Assistant documentaire de diagnostic et de maintenance automobile. Il répond aux questions à partir de documents PDF et cite ses sources.

## Fonctionnalités

- Recherche hybride dans Qdrant (texte et images), fusion RRF et reranking
- Orchestration par agents LangGraph
- Serveur MCP à 3 outils : `get_equipment_history`, `get_open_tickets`, `create_ticket`
- Création de ticket uniquement après approbation humaine (approuver ou rejeter)
- Historique de session, documentation réservée à l’administrateur, images des voyants
- API FastAPI, interface Gradio, bot Telegram (texte, photo, vocal, avatar)
- Suivi avec MLflow et LangSmith (optionnel)

Les véhicules, interventions et tickets de démonstration sont fictifs.

## Les agents et leur communication

Les agents ne s'envoient pas de messages entre eux. Ils lisent et complètent un **état partagé** (`AgentState`) dans un graphe LangGraph. L'orchestrateur choisit les agents par des règles, puis ils s'exécutent l'un après l'autre.

```mermaid
flowchart TD
    U["Gradio / Telegram"] --> API["API FastAPI<br/>authentification et rôle"]
    API --> O["orchestrateur<br/>choisit les agents"]
    O -->|"historique, tickets"| M["agent_maintenance"]
    O -->|"question documentaire"| D["agent_documentaire"]
    O -->|"photo, demande visuelle"| V["agent_vision"]
    M -->|"si sélectionné"| D
    M -->|"si sélectionné"| V
    D -->|"si sélectionné"| V
    M --> C["verify_answer<br/>contrôle des citations"]
    D --> C
    V --> C
    C --> R["Réponse"]
    O -->|"précision requise ou erreur"| R

    M <-.-> T[("Outils MCP et<br/>brouillons de tickets")]
    D <-.-> Q[("Qdrant")]
    D <-.-> L["Ollama"]
    V <-.-> L
```
### Séquence d'exécution d'une requête

Le diagramme suivant illustre le cycle de traitement d'une requête dans MaintiDoc Automobile. Il présente les interactions entre l'interface utilisateur, l'API FastAPI, l'orchestrateur LangGraph, les agents spécialisés, Qdrant, Ollama et les outils MCP.

```mermaid
sequenceDiagram
    autonumber
    actor U as Technicien
    participant I as Gradio / Telegram
    participant API as API FastAPI
    participant O as Orchestrateur
    participant M as Agent maintenance
    participant D as Agent documentaire
    participant V as Agent vision
    participant C as verify_answer
    participant T as Outils MCP et brouillons
    participant Q as Qdrant
    participant L as Ollama
    actor A as Admin

    U->>I: Question (texte, photo ou vocal)
    I->>API: POST /v1/ask avec jeton
    API->>O: run_agent (question, rôle)
    O->>O: Analyse et choix des agents

    opt Précision requise ou erreur
        O-->>API: Demande de précision ou erreur
    end

    opt Historique ou ticket
        O->>M: État partagé
        M->>T: Consulter ou préparer un brouillon
        T-->>M: Résultat
    end

    opt Question documentaire
        O->>D: État partagé
        D->>Q: Recherche hybride filtrée par rôle
        Q-->>D: Passages et pages
        D->>L: Question et preuves
        L-->>D: Réponse rédigée
    end

    opt Photo ou demande visuelle
        O->>V: État partagé
        V->>Q: Recherche visuelle
        Q-->>V: Preuves visuelles
        V->>L: Analyse de l'image
        L-->>V: Réponse
    end

    O->>C: État complété par les agents
    C->>C: Citations et consignes de sécurité
    C-->>API: Réponse finale
    API-->>I: Réponse, sources, brouillon éventuel
    I-->>U: Affichage

    opt Ticket en attente
        A->>API: Approuver ou rejeter
        alt Approuvé
            API->>T: Création du ticket (simulée)
        else Rejeté
            API->>T: Statut rejeté
        end
    end
```

Ce diagramme met en évidence trois points importants :

- **Orchestration conditionnelle :** seuls les agents nécessaires à la requête sont exécutés.
- **État partagé :** les agents communiquent indirectement à travers `AgentState`, sans échanges directs de messages.
- **Validation humaine :** aucun ticket n'est créé sans approbation explicite d'un administrateur.

| Agent | Rôle |
|---|---|
| `orchestrateur` | Analyse la question et sélectionne les agents |
| `agent_maintenance` | Consulte l'historique et les tickets, prépare un brouillon |
| `agent_documentaire` | Recherche les preuves et rédige la réponse citée |
| `agent_vision` | Traite les photos et les demandes visuelles |
| `verify_answer` | Vérifie les citations et complète la réponse |

Un agent peut aussi arrêter le traitement en cas d'erreur ou de demande de précision. Un brouillon de ticket attend la décision d'un administrateur (approuver ou rejeter).

## Suivre les agents dans LangSmith

Dans `.env` :

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=votre_cle
LANGSMITH_PROJECT=maintidoc
# Compte en région UE uniquement :
# LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

Puis recréer le conteneur et poser une question :

```bash
docker compose up -d api
```

Dans LangSmith, ouvrir le projet `maintidoc` puis la trace `run_agent`. Elle montre `orchestrateur`, les agents réellement sélectionnés et `verify_answer`. Les données sensibles sont masquées, ainsi que les questions et réponses liées à la maintenance.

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
