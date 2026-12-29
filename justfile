# All commands for working on the code. `just` lists them. The Git hooks and CI call these too, and repeat nothing

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

zensical := "uvx zensical@0.1.8"

# List the commands
default:
    @just --list

# Style, types and tests
check: lint typecheck test

# Everything that CI runs
ci: check docs citations

# Look for problems with the style, and change nothing
lint:
    uv run ruff format --check
    uv run ruff check

# Format the code, and repair what can be repaired
fix:
    uv run ruff check --fix
    uv run ruff format

# Check the types
typecheck:
    uv run ty check

# Run the tests. One folder: just test tests/core --no-cov
test *args:
    uv run pytest {{ args }}

# Build the tutorial
docs:
    {{ zensical }} build --strict

# Look at the tutorial in a browser, at localhost:8000
serve-docs:
    {{ zensical }} serve

# Check the specs, and whether tests, code and thesis match them
specs:
    uv run --no-project python specs/check_specs.py

# Check the sources, figures and punctuation of the paper
citations:
    uv run --no-project python paper/check_citations.py
