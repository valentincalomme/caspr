.PHONY: init
# Set up the project by installing all dependencies and hooks
init: lock install install-prek

.PHONY: ci
# Run a local CI pipeline
ci: format qa build docs test validate-coverage

.PHONY: install
# Install all dependencies and extras
install:
	@uv sync --all-extras --all-groups --locked

.PHONY: install-prek
# Install pre-commit hooks
install-prek:
	@uv run prek install --overwrite --prepare-hooks

.PHONY: build
# Build the package
build:
	@uv build

.PHONY: lock
# Lock the dependency versions
lock:
	@uv lock

.PHONY: upgrade
# Upgrade all dependencies given the dependency constraints
upgrade:
	@uv lock --upgrade
	make install
	@uv run prek auto-update --verbose

.PHONY: prek
# Run pre-commit hooks on all files
prek:
	@uv run prek run --all-files

.PHONY: format
# Formats and fixes files
format: format-toml format-yaml format-makefile format-python

.PHONY: format-python
# Formats and fixes Python files
format-python:
	@uv run ruff check --fix --preview
	@uv run ruff format --preview

.PHONY: format-toml
# Formats and fixes toml files
format-toml:
	@RUST_LOG=warn taplo format

.PHONY: format-yaml
# Formats and fixes yaml files
format-yaml:
	@uv run prek run yamlfmt

.PHONY: format-makefile
# Format makefile files
format-makefile:
	@uv run prek run mbake-format

.PHONY: test
# Run tests and compute coverage
test:
	@uv run pytest -vvv

.PHONY: validate-coverage
# Validate that the code coverage meets the required thresholds
validate-coverage:
	@coverage report --fail-under=80 --include="src/caspr/*"
	@coverage report --fail-under=100 --include="tests/*"

.PHONY: docs
# Build the documentation and break on any warnings/errors
docs:
	@uv run zensical build --strict

.PHONY: qa
# Quality assurance checks
qa: lint qa-dependencies qa-typecheck

.PHONY: lint
# Code quality checks
lint: lint-toml lint-makefile lint-python

.PHONY: lint-python
# Lint python files
lint-python:
	@uv run ruff format --preview --check
	@uv run ruff check --preview

.PHONY: lint-toml
# Lint toml files
lint-toml:
	@RUST_LOG=warn taplo format --check
	@RUST_LOG=warn taplo lint

.PHONY: lint-makefile
# Lint makefile files
lint-makefile:
	@uv run prek run mbake-validate

.PHONY: qa-dependencies
# Dependency checks
qa-dependencies:
	@uv run deptry src/ tests/

.PHONY: qa-typecheck
# Type checks
qa-typecheck:
	@uv run mypy src/ tests/
	@uv run ty check --exit-zero

.PHONY: clean
# Clean up caches, build artifacts, and temporary files
clean:
	@echo "Cleaning up..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	@rm -rf build/ dist/ site/ *.egg-info .coverage.* htmlcov/ 2>/dev/null || true
	@echo "Cleanup complete!"

.PHONY: all
# Run all the necessary steps to set up, build, and validate the project
all: init ci

.PHONY: help
# Display this help message
help:
	@echo "Available targets:"
	@grep -E '^.PHONY:|^# ' Makefile | sed 's/^\.PHONY: /  /' | \
		sed 's/^# /    /' | paste - - | column -t -s$$'\t'
