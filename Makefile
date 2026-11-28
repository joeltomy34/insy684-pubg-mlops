.PHONY: up down clean logs test lint format integration dashboard drift normal

up:            ## start the full stack
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example - change the passwords")
	docker compose up -d --build

down:          ## stop the stack (keeps data volumes)
	docker compose down

clean:         ## stop and delete all volumes (models, runs, predictions)
	docker compose down -v

logs:
	docker compose logs -f trainer api monitor

drift:         ## restart the simulator with drift injected
	LOCUST_DRIFT=true docker compose up -d --force-recreate simulator

normal:        ## restart the simulator with normal traffic
	LOCUST_DRIFT=false docker compose up -d --force-recreate simulator

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check --fix .

test:
	pytest -v

integration:
	docker build -f api/Dockerfile -t pubg-mlops-api:test . && pytest -v -m integration

dashboard:     ## regenerate the Grafana dashboard JSON from code
	python infra/grafana/build_dashboard.py
