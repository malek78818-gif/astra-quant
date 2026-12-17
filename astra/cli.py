"""Command-line entry point (`astra`)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from astra.config.settings import load_settings
from astra.core.logging import configure_logging
from astra.data.quality import QualityEngine

app = typer.Typer(help="Astra Quant research CLI (simulation only, no brokerage connectivity).")


@app.callback()
def main() -> None:
    """Astra Quant."""


@app.command()
def dq(
    file: Path = typer.Argument(..., exists=True, help="CSV file to check"),
    dataset: str = typer.Option("daily_bars", help="daily_bars | option_quotes"),
    actions: Path | None = typer.Option(None, exists=True, help="Corporate-actions CSV for reconciliation"),
    config: Path = typer.Option(Path("config/default.yaml"), help="Settings file"),
    issues_out: Path | None = typer.Option(None, help="Write all issues to this CSV"),
) -> None:
    """Run the data-quality engine on a file and print a summary. Exit code 2 on critical issues."""
    settings = load_settings(config)
    configure_logging(settings.log_level)
    df = pd.read_csv(file)
    ca = pd.read_csv(actions) if actions else None
    report = QualityEngine(settings.quality, settings.calendar).run(dataset, df, corporate_actions=ca)
    typer.echo(json.dumps(report.summary(), indent=2, default=str))
    if issues_out:
        report.issues_frame().to_csv(issues_out, index=False)
    raise typer.Exit(code=0 if report.passed else 2)


db_app = typer.Typer(help="Database management.")
app.add_typer(db_app, name="db")


@db_app.command("upgrade")
def db_upgrade(revision: str = typer.Argument("head")) -> None:
    """Apply Alembic migrations (uses ASTRA_DATABASE_URL or the settings file)."""
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), revision)
    typer.echo(f"database at {revision}")


if __name__ == "__main__":
    app()
