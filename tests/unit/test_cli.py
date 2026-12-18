import json
from pathlib import Path

from typer.testing import CliRunner

from astra.cli import app
from tests.conftest import make_bars

ROOT = Path(__file__).resolve().parents[2]


def test_cli_dq_exit_codes(tmp_path):
    good = tmp_path / "good.csv"
    make_bars().to_csv(good, index=False)
    r = CliRunner().invoke(app, ["dq", str(good), "--config", str(ROOT / "config/default.yaml")])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout[r.stdout.index("{"):])["passed"] is True

    bad = tmp_path / "bad.csv"
    df = make_bars()
    df.loc[3, "high"] = df.loc[3, "low"] * 0.5
    df.to_csv(bad, index=False)
    out = tmp_path / "issues.csv"
    r = CliRunner().invoke(app, ["dq", str(bad), "--config", str(ROOT / "config/default.yaml"),
                                 "--issues-out", str(out)])
    assert r.exit_code == 2 and out.exists()


def test_paper_commands_are_registered() -> None:
    from typer.testing import CliRunner

    from astra.cli import app

    out = CliRunner().invoke(app, ["paper", "--help"])
    assert out.exit_code == 0 and "Hypothetical" in out.output
    for cmd in ("open", "order", "process", "status"):
        assert cmd in out.output


def test_snapshot_and_dashboard_commands_are_registered() -> None:
    from typer.testing import CliRunner

    from astra.cli import app

    out = CliRunner().invoke(app, ["snapshot", "--help"])
    assert out.exit_code == 0 and "create" in out.output and "list" in out.output
    assert CliRunner().invoke(app, ["dashboard", "--help"]).exit_code == 0
