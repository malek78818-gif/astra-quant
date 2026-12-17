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


ingest_app = typer.Typer(help="Fetch from configured providers, run data-quality checks, store with lineage.")
app.add_typer(ingest_app, name="ingest")


def _provider(name: str, config: Path) -> tuple[object, object]:
    from astra.data.providers.registry import build_providers

    settings = load_settings(config)
    configure_logging(settings.log_level)
    providers = build_providers(settings)
    if name not in providers:
        raise typer.BadParameter(f"Provider '{name}' is not enabled in {config}")
    return settings, providers[name]


def _store(settings: object, batch: object, dry_run: bool, corporate_actions: object = None) -> None:
    from astra.config.settings import Settings
    from astra.data.ingest import IngestService
    from astra.data.providers.base import RawBatch
    from astra.db.session import make_engine, session_scope

    assert isinstance(settings, Settings) and isinstance(batch, RawBatch)
    engine_ = QualityEngine(settings.quality, settings.calendar)
    if dry_run:
        rep = engine_.run_batch(batch, corporate_actions=corporate_actions)  # type: ignore[arg-type]
        typer.echo(json.dumps({"lineage": batch.lineage(), "dq": rep.summary()}, indent=2, default=str))
        return
    with session_scope(make_engine(settings.database_url)) as s:
        res = IngestService(s, engine_).ingest(batch, corporate_actions=corporate_actions)  # type: ignore[arg-type]
        typer.echo(json.dumps({"batch_id": res.batch_id, "rows": res.rows, "dq_status": res.dq_status,
                               "dq": res.report.summary()}, indent=2, default=str))


@ingest_app.command("equities")
def ingest_equities(
    symbols: str = typer.Option(..., help="Comma-separated tickers"),
    start: str = typer.Option(...), end: str = typer.Option(...),
    provider: str = typer.Option("sharadar"),
    fundamentals: bool = typer.Option(True, help="Also fetch as-reported fundamentals"),
    dry_run: bool = typer.Option(False, help="Fetch and check only; write nothing"),
    config: Path = typer.Option(Path("config/default.yaml")),
) -> None:
    """Prices, corporate actions, reference data (and fundamentals) for a list of tickers."""
    import pandas as pd_

    from astra.data.providers.sharadar import SharadarProvider

    settings, prov = _provider(provider, config)
    assert isinstance(prov, SharadarProvider)
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()]
    s0, e0 = pd_.Timestamp(start).date(), pd_.Timestamp(end).date()
    actions = prov.fetch_corporate_actions(syms, s0, e0)
    bars = prov.fetch_daily_bars(syms, s0, e0)
    _store(settings, actions, dry_run)
    _store(settings, bars, dry_run, corporate_actions=actions.data)
    if fundamentals:
        _store(settings, prov.fetch_fundamentals(syms, s0, e0), dry_run)
    if not dry_run:
        from astra.data.reference import apply_sharadar_tickers
        from astra.db.session import make_engine, session_scope

        with session_scope(make_engine(settings.database_url)) as s:  # type: ignore[attr-defined]
            apply_sharadar_tickers(s, prov.fetch_tickers(syms))


@ingest_app.command("options")
def ingest_options(
    underlying: str = typer.Option(...), on: str = typer.Option(..., help="Trading date YYYY-MM-DD"),
    provider: str = typer.Option("thetadata"), max_dte: int | None = typer.Option(None),
    dry_run: bool = typer.Option(False), config: Path = typer.Option(Path("config/default.yaml")),
) -> None:
    """One day's end-of-day option chain for an underlying."""
    import pandas as pd_

    from astra.data.providers.thetadata import ThetaDataProvider

    settings, prov = _provider(provider, config)
    assert isinstance(prov, ThetaDataProvider)
    _store(settings, prov.fetch_option_chain(underlying, pd_.Timestamp(on).date(), max_dte=max_dte), dry_run)


paper_app = typer.Typer(help="Hypothetical paper trading on published data. No real orders exist.")
app.add_typer(paper_app, name="paper")


def _session(config: Path):  # type: ignore[no-untyped-def]
    from astra.db.session import make_engine, session_scope

    settings = load_settings(config)
    configure_logging(settings.log_level)
    return session_scope(make_engine(settings.database_url))


@paper_app.command("open")
def paper_open(name: str, cash: float = typer.Option(100_000.0), benchmark: str | None = typer.Option("SPY"),
               config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Open a hypothetical account."""
    from astra.paper import LABEL, PaperLedger

    with _session(config) as s:
        aid = PaperLedger.open_account(s, name, cash, benchmark=benchmark)
    typer.echo(json.dumps({"account_id": aid, "label": LABEL}))


@paper_app.command("order")
def paper_order(account: str, symbol: str, qty: float, decided: str = typer.Option(..., help="Decision date"),
                reason: str = typer.Option("manual"), config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Record a hypothetical market-on-open order (fills at the next published open)."""
    import pandas as pd_

    from astra.paper import LABEL, FramePriceSource, PaperLedger

    with _session(config) as s:
        led = PaperLedger(s, account, FramePriceSource(pd_.DataFrame(columns=["symbol", "session_date", "open",
                                                                               "close", "volume"])))
        oid = led.create_order(symbol, qty, pd_.Timestamp(decided).date(), reason=reason)
    typer.echo(json.dumps({"order_id": oid, "label": LABEL}))


@paper_app.command("process")
def paper_process(account: str, session_date: str = typer.Option(..., "--date"),
                  snapshot: str = typer.Option(..., help="Snapshot id to read published prices from"),
                  config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Apply corporate actions, fill pending orders at the open and mark at the close for one session."""
    import pandas as pd_

    from astra.data.pit_store import PointInTimeStore
    from astra.paper import PaperLedger
    from astra.paper.ledger import StorePriceSource

    with _session(config) as s:
        led = PaperLedger(s, account, StorePriceSource(PointInTimeStore(s, snapshot)))
        typer.echo(json.dumps(led.process(pd_.Timestamp(session_date).date()), indent=2, default=str))


@paper_app.command("status")
def paper_status(account: str, config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Equity curve and positions of a hypothetical account."""
    import pandas as pd_

    from astra.paper import LABEL, FramePriceSource, PaperLedger

    with _session(config) as s:
        led = PaperLedger(s, account, FramePriceSource(pd_.DataFrame(columns=["symbol", "session_date", "open",
                                                                               "close", "volume"])))
        cash, pos = led.state()
        curve = led.equity_curve()
    typer.echo(json.dumps({"label": LABEL, "cash": cash, "positions": pos,
                           "last_marks": curve.tail(5).to_dict("records")}, indent=2, default=str))


snapshot_app = typer.Typer(help="Frozen data snapshots (every research read goes through one).")
app.add_typer(snapshot_app, name="snapshot")


@snapshot_app.command("create")
def snapshot_create(cutoff: str | None = typer.Option(None, help="Availability cutoff (ISO time, default now UTC)"),
                    description: str | None = typer.Option(None),
                    config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Freeze every batch retrieved up to the cutoff. Fails if a batch has open critical DQ issues."""
    from astra.data.snapshot import create_snapshot

    t = pd.Timestamp(cutoff) if cutoff else pd.Timestamp.now(tz="UTC")
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    with _session(config) as s:
        snap = create_snapshot(s, t.to_pydatetime(), description=description)
        out = {"snapshot_id": snap.snapshot_id, "cutoff": str(snap.cutoff_available_at),
               "batches": len(snap.batch_ids), "content_hash": snap.content_hash}
    typer.echo(json.dumps(out, indent=2))


@snapshot_app.command("list")
def snapshot_list(config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """List snapshots, newest first."""
    from sqlalchemy import select

    from astra.db import models as m

    with _session(config) as s:
        rows = s.execute(select(m.DataSnapshot).order_by(m.DataSnapshot.created_at.desc())).scalars().all()
        out = [{"snapshot_id": r.snapshot_id, "cutoff": str(r.cutoff_available_at), "batches": len(r.batch_ids),
                "description": r.description} for r in rows]
    typer.echo(json.dumps(out, indent=2))


@app.command()
def dashboard(port: int = typer.Option(8501)) -> None:
    """Start the Streamlit dashboard (reads the database in ASTRA_DATABASE_URL)."""
    import subprocess
    import sys

    target = Path(__file__).parent / "dashboard" / "app.py"
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(target),
                                      "--server.port", str(port)]))


if __name__ == "__main__":
    app()
