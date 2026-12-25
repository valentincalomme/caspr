"""Records what was run and what came out. The only package that knows MLflow, and it knows nothing of the rest."""

import os

# Before MLflow is imported: by default it reports how it is used to its makers
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
