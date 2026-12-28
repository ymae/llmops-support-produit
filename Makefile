# ============================================
# Makefile - Support Produit Nexus Platform 
# ============================================

.PHONY: all help setup build start up stop down rebuild restart status ps logs logs-json test tests ingest ingest-cli evaluate clean

.DEFAULT_GOAL := help

DOCKER_COMPOSE := docker compose
SERVICES := postgres meilisearch meili-init tei-embeddings redis langfuse-db langfuse-server litellm-proxy backend-api frontend prometheus grafana node-exporter
LOG_FILE := logs/app.jsonl

all: build up ## Construit les images puis démarre l'ensemble des services

help: ## Affiche l'aide auto-générée des commandes disponibles
	@echo "=============================================================================="
	@echo "  Support Produit - Nexus Platform - Commandes Makefile"
	@echo "=============================================================================="
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'
	@echo "=============================================================================="

setup: ## Initialise l'environnement local (.env, dossier logs/ et synchronisation uv)
	@echo "--> Vérification du fichier .env..."
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "    Fichier .env créé à partir de .env.example."; \
	else \
		echo "    Fichier .env déjà présent."; \
	fi
	@echo "--> Création du dossier logs/..."
	@mkdir -p logs
	@touch logs/.gitkeep
	@echo "--> Synchronisation de l'environnement virtuel via uv..."
	uv sync
	@echo "--> Initialisation terminée avec succès."

build: ## Construit les images Docker de l'architecture via Docker Compose
	$(DOCKER_COMPOSE) build $(SERVICES)

start: up ## Alias de 'make up' : démarre l'ensemble des conteneurs en arrière-plan

up: ## Démarre l'ensemble des conteneurs Docker en arrière-plan et affiche leurs URLs
	@mkdir -p logs
	$(DOCKER_COMPOSE) up -d $(SERVICES)
	@echo "=============================================================================="
	@echo "  Frontend Streamlit    : http://localhost:8000"
	@echo "  Backend API (Swagger) : http://localhost:8080/docs"
	@echo "  LiteLLM Proxy         : http://localhost:4000"
	@echo "  Langfuse Local        : http://localhost:3000"
	@echo "  PostgreSQL Metadata   : localhost:5433"
	@echo "  Meilisearch           : http://localhost:7700"
	@echo "  Prometheus            : http://localhost:9090"
	@echo "  Grafana               : http://localhost:3001"
	@echo "  Node Exporter         : http://localhost:9100/metrics"
	@echo "=============================================================================="

stop: down ## Alias de 'make down' : arrête et supprime les conteneurs actifs

down: ## Arrête et supprime les conteneurs Docker actifs
	$(DOCKER_COMPOSE) down

rebuild: ## Reconstruit les images et redémarre tous les services applicatifs
	$(DOCKER_COMPOSE) down
	$(DOCKER_COMPOSE) build $(SERVICES)
	$(MAKE) up

restart: down up ## Redémarre complètement tous les conteneurs Docker

status: ps ## Alias de 'make ps' : affiche l'état de santé des conteneurs

ps: ## Affiche l'état des conteneurs Docker Compose
	$(DOCKER_COMPOSE) ps

logs: ## Affiche les journaux Docker en temps réel de tous les services
	$(DOCKER_COMPOSE) logs -f --tail=50

logs-json: ## Affiche les traces techniques locales du Logger JSON structuré (logs/app.jsonl)
	@if [ -f $(LOG_FILE) ]; then \
		cat $(LOG_FILE); \
	else \
		echo "Aucun fichier de log JSON trouvé dans $(LOG_FILE)."; \
	fi

test: ## Exécute la suite de tests unitaires et fonctionnels via uv run pytest
	uv run pytest -v

tests: ## Exécute les tests unitaires et d'intégration dans le conteneur dédié Docker
	$(DOCKER_COMPOSE) up -d --build backend-api
	$(DOCKER_COMPOSE) --profile test run --rm --build tests; status=$$?; \
	$(DOCKER_COMPOSE) stop backend-api; \
	exit $$status

ingest: ## Indexe les documents Markdown et les CSV (PostgreSQL + Meilisearch) via POST /api/v1/ingest
	@echo "--> Lancement du pipeline d'ingestion RAGOps..."
	@TOKEN=$$(grep -E '^API_SECRET_TOKEN=' .env 2>/dev/null | head -n1 | cut -d'=' -f2- | tr -d '"' | tr -d "'" | tr -d '\r' | xargs); \
	if [ -z "$$TOKEN" ]; then TOKEN="nexus-v1-secret-bearer-token-2026"; fi; \
	RESP=$$(curl -sS -w "\n%{http_code}" -X POST http://localhost:8080/api/v1/ingest \
		-H "Authorization: Bearer $$TOKEN"); \
	HTTP_CODE=$$(printf '%s\n' "$$RESP" | tail -n1); \
	BODY=$$(printf '%s\n' "$$RESP" | sed '$$d'); \
	if [ -n "$$BODY" ]; then \
		printf '%s\n' "$$BODY" | python3 -m json.tool 2>/dev/null || printf '%s\n' "$$BODY"; \
	fi; \
	case "$$HTTP_CODE" in \
		2*) ;; \
		*) echo "Erreur HTTP $$HTTP_CODE lors de l'ingestion."; exit 1 ;; \
	esac

ingest-cli: ## Indexe les documents Markdown et les CSV en mode CLI direct (PostgreSQL + Meilisearch)
	POSTGRES_URI=postgresql://ragops:pass_defaut_postgres@localhost:5433/metadata MEILI_URL=http://localhost:7700 LITELLM_PROXY_URL=http://localhost:4000/v1 \
		uv run python -m src.backend.core.ingestion

evaluate: ## Évalue l'assistant sur eval_tickets.csv et génère les rapports Evidently dans reports/ (il faut avant que les services soient démarrés et le corpus ingéré)
	uv run python -m src.evaluation.run_evaluation

clean: ## Nettoie les caches Python/pytest et les conteneurs Docker orphelins
	@echo "--> Nettoyage des caches Python et pytest..."
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "--> Nettoyage des conteneurs Docker orphelins..."
	-@$(DOCKER_COMPOSE) down --remove-orphans 2>/dev/null || true
	@echo "--> Nettoyage terminé."
