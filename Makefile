# Required .PHONY targets
.PHONY: all clean test

.PHONY: init install install-pre-commit build lock upgrade

# Run this command to setup the project
init: install install-pre-commit build

# Installs main and dev dependencies
install:
	uv sync --all-extras --all-groups --locked

# Install pre-commit hooks
install-pre-commit:
	uv run pre-commit install --install-hooks

# Build the package
build:
	uv build

# Lock the dependency versions
lock:
	uv lock

# Upgrade all dependencies given the dependency constraints
upgrade:
	uv lock --upgrade
	make install
	@if ! git diff --exit-code --quiet uv.lock; then \
		uv run pre-commit autoupdate; \
		fi

.PHONY: ci format qa test docs

# Run a local CI pipeline
ci: format build qa docs test

# Formats and fixes code
format:
	uv run ruff check src/ tests/ --fix --preview
	uv run ruff format src/ tests/


# Code quality checks
qa:
	uv run ruff check src/ tests/ --preview
	uv run lint-imports
	uv run mypy src/ tests/
	uv run pyright
	uv run ty check --exit-zero

# Run tests and compute coverage
test:
	uv run pytest

# Build the documentation and break on any warnings/errors
docs:
	uv run mkdocs build --strict

.PHONY: wip-push
wip-push:
	git add . && git commit -m "wip [no ci]" && git push
