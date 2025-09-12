train:
	docker run --rm -it \
      -v "$$PWD/rasa_bot:/app" \
      -w /app \
      -e HOME=/tmp \
      -e XDG_CACHE_HOME=/tmp \
      -e RASA_CACHE_DB=/tmp/rasa_cache.db \
      --user 0 \
      rasa/rasa:3.6.20-full train

build:
	docker compose build

build-nc:
	docker compose build --no-cache

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f


