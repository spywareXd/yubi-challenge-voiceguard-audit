IMAGE ?= voiceguard

.PHONY: run test serve local-run local-test lint

# build the image and run the full pipeline on 100k synthetic calls
run:
	docker build --target app -t $(IMAGE) . && docker run --rm $(IMAGE)

# run the test suite inside the pinned container
test:
	docker build --target test -t $(IMAGE)-test . && docker run --rm $(IMAGE)-test

serve:
	docker build --target app -t $(IMAGE) . && docker run --rm -p 8000:8000 $(IMAGE) serve

local-run:
	uv run python -m voiceguard run

local-test:
	uv run pytest

lint:
	uv run ruff check src tests
