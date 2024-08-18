"""Command line application."""

import typer

import caspr

app = typer.Typer()


@app.command()
def about() -> None:
    """Display copywriter's tagline."""
    typer.echo(caspr.__doc__)


@app.command()
def version() -> None:
    """Display copywriter's version."""
    typer.echo(caspr.__version__)
