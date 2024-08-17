#---------------------------------------- Setup ---------------------------------------#

SRC_DIR = src/
TESTS_DIR = tests/

MODULES = ${SRC_DIR} ${TESTS_DIR}

# Required .PHONY targets
.PHONY: all clean

#-------------------------------- Installation scripts --------------------------------#

.PHONY: init install setup-precommit sync lock ${SUPPORTED_PLATFORMS}

# Run this command to setup the project
init: install

# Installs main and dev dependencies
install:
	rye sync --all-features --no-lock

build:
	rye build

# Synchronizes local dependencies with the locked versions
sync:
	rye sync --all-features

# Lock the dependency versions on all supported platforms
lock:
	rye lock --update-all

# Upgrade all dependencies given the dependency constraints
upgrade:
	rye sync --update-all

#------------------------------------- CI scripts -------------------------------------#

.PHONY: ci fix qa test docs

# Run a local CI pipeline
ci: qa docs test

# Runs pre-commit hooks to check for quality assurance issues
qa:
	pre-commit run --all-files

# Run tests (including doctests) and compute coverage
test:
	pytest --cov=${SRC_DIR} --doctest-modules

# Build the documentation and break on any warnings/errors
docs:
	mkdocs build --strict

# Fixes issues in the codebase
fix:
	ruff check ${modules} --fix
	ruff format ${modules}

#----------------------------------- Utility scripts ----------------------------------#

wip-push:
	git add . && git commit -m "wip [no ci]" && git push
