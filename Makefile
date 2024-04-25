#---------------------------------------- Setup ---------------------------------------#

SRC_DIR = src/
TOOLS_DIR = tools/
TESTS_DIR = tests/

MODULES = ${SRC_DIR} ${TESTS_DIR} ${TOOLS_DIR}

OS := $(shell python tools/get_os.py)
SUPPORTED_PLATFORMS = windows macos linux

# Required .PHONY targets
.PHONY: all clean

#-------------------------------- Installation scripts --------------------------------#

.PHONY: init install setup-precommit sync lock ${SUPPORTED_PLATFORMS}

# Run this command to setup the project
init: install

# Installs main and dev dependencies
install:
	uv pip install -e . -r requirements-${OS}-dev.txt
	make setup-precommit

setup-precommit:
	pre-commit install --install-hooks --overwrite \
		--hook-type pre-commit \
		--hook-type pre-merge-commit \
		--hook-type  pre-push

# Synchronizes local dependencies with the locked versions
sync:
	uv pip sync requirements-${OS}-dev.txt
	uv pip install -e .

# Lock the dependency versions on all supported platforms
lock: ${SUPPORTED_PLATFORMS}

${SUPPORTED_PLATFORMS}:
	uv pip compile pyproject.toml \
	-o requirements-$@.txt --python-platform $@
	uv pip compile pyproject.toml \
	 -o requirements-$@-dev.txt --all-extras --python-platform $@

# Upgrade all dependencies given the dependency constraints
upgrade:
	rm -f requirements-*.txt
	uv pip install -e . --upgrade
	make lock
	make setup-precommit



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

# Run CI locally using act
act-ci:
# See: https://nektosact.com/missing_functionality/docker_context.html
	export DOCKER_HOST=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
	act -w .github/workflows/ci.yml --matrix os:ubuntu --container-architecture linux/amd64
