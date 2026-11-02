from __future__ import annotations

import json
from datetime import datetime

import duckdb
import pytest
from conftest import fhvhv_rows, write_trips, yellow_rows
from typer.testing import CliRunner

from taxidemand import cli
from taxidemand.config import CleaningConfig, LakehouseConfig
from taxidemand.ingest.sources import trip_relpath
from taxidemand.lakehouse import build_bronze, build_gold, build_silver, write_catalog
from taxidemand.lakehouse.benchmark import duckdb_pickups, polars_pickups, run_benchmark
from taxidemand.lakehouse.gold import GRID_ZONES, hour_grid_sql, read_panel
from taxidemand.lakehouse.silver import silver_path

CFG = LakehouseConfig(threads=2, memory_limit="512MB")
JAN_HOURS = 31 * 24
N_YELLOW = 30


@pytest.fixture
def layers(lake):
    """Raw yellow (30 clean trips) and fhvhv (5 trips) for 2024-01; returns layer dirs."""
    raw, bronze = lake
    write_trips(raw / trip_relpath("yellow", "2024-01"), yellow_rows(N_YELLOW))
    write_trips(raw / trip_relpath("fhvhv", "2024-01"), fhvhv_rows(5))
    root = raw.parent
    return raw, bronze, root / "silver", root / "gold"


def run(layers, services=("yellow",), months=("2024-01",), cfg=CFG, **kw):
    raw, bronze, silver, gold = layers
    build_bronze(raw, bronze, services, months, cfg)
    build_silver(bronze, silver, services, months, cfg)
    return build_gold(silver, gold, services, months, cfg, **kw)


def panel(gold, month="2024-01"):
    rows = read_panel(gold, month).to_pylist()
    return {(r["hour"], r["zone_id"]): r for r in rows}


# --- grid ------------------------------------------------------------------------------


@pytest.mark.parametrize(("month", "hours"), [("2024-01", 744), ("2024-02", 696), ("2024-03", 744)])
def test_hour_grid_uses_the_naive_local_clock(month, hours):
    # March has a spring-forward hour and November a fall-back hour in New York, but TLC
    # timestamps are naive, so every month is a full calendar grid.
    with duckdb.connect() as con:
        n, zones = con.execute(
            f"SELECT count(DISTINCT hour), count(DISTINCT zone_id) FROM ({hour_grid_sql(month)})"
        ).fetchone()
    assert (n, zones) == (hours, GRID_ZONES)


# --- panel -----------------------------------------------------------------------------


def test_panel_is_zero_filled_and_reconciles(layers):
    report = run(layers)
    assert report.ok and report.built == ["2024-01"]
    (p,) = report.partitions
    assert (p.rows, p.hours, p.pickups, p.unzoned) == (JAN_HOURS * GRID_ZONES, JAN_HOURS, 30, 0)
    assert p.zero_rate == pytest.approx(1 - 30 / (JAN_HOURS * GRID_ZONES))

    cells = panel(layers[3])
    assert len(cells) == JAN_HOURS * GRID_ZONES
    first = cells[(datetime(2024, 1, 1, 0), 1)]
    assert (first["pickups"], first["pickups_yellow"], first["dropoffs"]) == (1, 1, 0)
    assert first["pickups_green"] is None and first["pickups_fhvhv"] is None
    assert first["mean_trip_distance"] == 1.0
    assert first["mean_duration_min"] == pytest.approx(12.0)
    assert first["mean_fare"] == 10.0
    # The trip dropped off in zone 2 during the same hour.
    assert cells[(datetime(2024, 1, 1, 0), 2)]["dropoffs"] == 1
    empty = cells[(datetime(2024, 1, 20, 5), 150)]
    assert (empty["pickups"], empty["dropoffs"], empty["pickups_yellow"]) == (0, 0, 0)
    assert empty["mean_trip_distance"] is None


def test_panel_combines_services(layers):
    report = run(layers, services=("yellow", "fhvhv"))
    assert report.partitions[0].services == ["yellow", "fhvhv"]
    assert report.partitions[0].pickups == N_YELLOW + 5
    cell = panel(layers[3])[(datetime(2024, 1, 1, 0), 100)]
    assert (cell["pickups"], cell["pickups_fhvhv"], cell["pickups_yellow"]) == (1, 1, 0)
    assert cell["pickups_green"] is None


def test_unzoned_pickups_are_counted_but_not_gridded(layers):
    raw = layers[0]
    rows = yellow_rows(N_YELLOW)
    rows[3]["PULocationID"] = 264  # "Unknown": valid in silver, outside the grid
    write_trips(raw / trip_relpath("yellow", "2024-01"), rows)
    (p,) = run(layers).partitions
    assert (p.pickups, p.unzoned) == (N_YELLOW - 1, 1)


# --- incremental -----------------------------------------------------------------------


def test_gold_is_incremental(layers):
    run(layers)
    _, _, silver, gold = layers
    assert build_gold(silver, gold, ["yellow"], ["2024-01"], CFG).skipped == ["2024-01"]
    assert build_gold(silver, gold, ["yellow"], ["2024-01"], CFG, force=True).built

    # A silver rebuild with different cleaning invalidates the month.
    stricter = CFG.model_copy(update={"cleaning": CleaningConfig(max_speed_mph=5)})
    assert run(layers, cfg=stricter).built == ["2024-01"]
    # Adding a service changes the inputs too.
    assert run(layers, services=("yellow", "fhvhv"), cfg=stricter).built == ["2024-01"]


def test_months_without_silver_are_reported(layers):
    report = run(layers, months=("2024-01", "2024-02"))
    assert report.built == ["2024-01"] and report.missing == ["2024-02"]


def test_catalog_exposes_demand_view(layers):
    run(layers)
    _, bronze, silver, gold = layers
    path = write_catalog(bronze, CFG, silver, gold)
    with duckdb.connect(str(path), read_only=True) as con:
        assert con.execute(
            "SELECT month, count(*), sum(pickups) FROM demand GROUP BY ALL"
        ).fetchall() == [("2024-01", JAN_HOURS * GRID_ZONES, N_YELLOW)]


# --- benchmark -------------------------------------------------------------------------


def test_engines_agree(layers):
    run(layers, services=("yellow", "fhvhv"))
    silver = layers[2]
    files = [silver_path(silver, s, "2024-01") for s in ("yellow", "fhvhv")]
    duck, polar = duckdb_pickups(files, "2024-01", CFG), polars_pickups(files, "2024-01")
    assert duck.equals(polar)
    assert duck.height == JAN_HOURS * GRID_ZONES and duck["pickups"].sum() == N_YELLOW + 5
    # And the comparison is sensitive: different inputs do not compare equal.
    assert not duck.equals(polars_pickups(files[:1], "2024-01"))


def test_run_benchmark_reports_both_engines(layers):
    run(layers)
    files = [silver_path(layers[2], "yellow", "2024-01")]
    result = run_benchmark(files, "2024-01", CFG, repeats=2)
    assert result.results_match
    assert (result.input_rows, result.panel_rows) == (N_YELLOW, JAN_HOURS * GRID_ZONES)
    assert {t.engine for t in result.timings} == {"duckdb", "polars"}
    assert all(t.runs == 2 and 0 < t.best_s <= t.median_s for t in result.timings)
    assert "results identical" in result.summary()
    with pytest.raises(ValueError, match="no silver files"):
        run_benchmark([], "2024-01", CFG)


# --- CLI -------------------------------------------------------------------------------


@pytest.fixture
def cli_cfg(layers, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"data: {{root: '{layers[0].parent}', services: [yellow, fhvhv], "
        f"start_month: '2024-01', end_month: '2024-01'}}\n"
    )
    return cfg


def test_cli_gold_build_and_benchmark(cli_cfg, layers):
    runner = CliRunner()
    for cmd in (["bronze", "build", "--no-quality"], ["silver", "build"]):
        assert runner.invoke(cli.app, ["-c", str(cli_cfg), *cmd]).exit_code == 0
    res = runner.invoke(cli.app, ["-c", str(cli_cfg), "gold", "build"])
    assert res.exit_code == 0, res.output
    assert "1 built" in res.output
    assert (
        f"2024-01: {JAN_HOURS * GRID_ZONES:,} zone-hours, 35 pickups (yellow, fhvhv)" in res.output
    )

    res = runner.invoke(
        cli.app, ["-c", str(cli_cfg), "gold", "benchmark", "--month", "2024-01", "--repeats", "1"]
    )
    assert res.exit_code == 0, res.output
    assert "results identical" in res.output
    saved = json.loads((layers[3] / "_benchmark" / "2024-01.json").read_text())
    assert saved["results_match"] is True and saved["files"] == 2


def test_cli_benchmark_without_silver(cli_cfg):
    res = CliRunner().invoke(
        cli.app, ["-c", str(cli_cfg), "gold", "benchmark", "--month", "2024-01"]
    )
    assert res.exit_code == 1
    assert "run `taxidemand silver build` first" in res.output
