from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta

import geopandas as gpd
import polars as pl
import pytest
from conftest import fhvhv_rows, write_trips, yellow_rows
from shapely.geometry import box
from typer.testing import CliRunner

from taxidemand import cli
from taxidemand.analysis import build_report, period_label, period_slug
from taxidemand.analysis import profiles as P
from taxidemand.analysis.figures import SERVICE_COLORS
from taxidemand.config import LakehouseConfig
from taxidemand.ingest.sources import trip_relpath
from taxidemand.lakehouse import build_bronze, build_gold, build_silver, connect, register_views
from taxidemand.lakehouse.contracts import CONTRACTS

CFG = LakehouseConfig(threads=2, memory_limit="512MB")
MONTHS = ["2024-01"]


# --- pure statistics -------------------------------------------------------------------


def weekly_series(weeks: int = 3, noise: float = 0.0) -> pl.DataFrame:
    start = datetime(2024, 1, 1)  # a Monday
    hours = [start + timedelta(hours=h) for h in range(weeks * 168)]
    pickups = [
        100 + 50 * math.sin(2 * math.pi * h.hour / 24) + 30 * (h.weekday() >= 5) + noise * (i % 5)
        for i, h in enumerate(hours)
    ]
    return pl.DataFrame({"hour": hours, "pickups": pickups})


def test_perfect_weekly_pattern_is_fully_explained():
    s = P.seasonality_strength(weekly_series())
    assert s["r2_hour_of_week"] == pytest.approx(1.0)
    assert s["acf_168h"] == pytest.approx(1.0)
    assert s["acf_24h"] < 1.0  # weekends break the daily cycle


def test_noise_lowers_explained_variance():
    s = P.seasonality_strength(weekly_series(noise=40))
    assert 0.0 < s["r2_hour_of_week"] < 1.0


def test_autocorrelation_edge_cases():
    assert P.autocorrelation([1.0, 2.0, 3.0], 5) is None
    assert P.autocorrelation([4.0] * 10, 1) is None  # constant series
    assert P.autocorrelation([1, 2, 1, 2, 1, 2, 1, 2], 2) == pytest.approx(1.0)


def test_hour_of_week_profile_shape():
    prof = P.hour_of_week_profile(weekly_series())
    assert prof.height == 168 and prof["n"].unique().to_list() == [3]
    assert prof.filter((pl.col("dow") == 1) & (pl.col("hod") == 0))["mean_pickups"].item() == 100


def test_holiday_effects_against_same_weekday_median():
    days = [date(2024, 1, d) for d in range(1, 32)]
    trips = [1000 if d.isoweekday() == 1 else 800 for d in days]
    trips[0] = 600  # Mon 1 Jan, New Year's Day
    trips[14] = 900  # Mon 15 Jan, MLK Day
    daily = pl.DataFrame({"day": days, "trips": trips})
    effects = P.holiday_effects(daily, P.holidays_in(days))
    assert effects["name"].to_list() == ["New Year's Day", "Martin Luther King Jr. Day"]
    assert effects["baseline"].to_list() == [1000.0, 1000.0]  # other Mondays only
    assert effects["change"].to_list() == pytest.approx([-0.4, -0.1])
    assert effects["weekday"].to_list() == ["Mon", "Mon"]


def test_holiday_baseline_needs_two_comparable_days():
    daily = pl.DataFrame({"day": [date(2024, 1, 1), date(2024, 1, 8)], "trips": [5, 10]})
    effects = P.holiday_effects(daily, {date(2024, 1, 1): "New Year's Day"})
    assert effects["baseline"].to_list() == [None] and effects["change"].to_list() == [None]
    assert P.holiday_effects(daily, {}).is_empty()


def test_concentration_and_lorenz():
    equal = pl.DataFrame({"pickups": [10] * 20})
    c = P.concentration(equal)
    assert c["gini"] == pytest.approx(0.0, abs=1e-12)
    assert c["zones_for_half"] == 10 and c["top10_share"] == pytest.approx(0.5)

    one = pl.DataFrame({"pickups": [0] * 9 + [100]})
    c = P.concentration(one)
    assert c["gini"] == pytest.approx(0.9)  # 1 - 1/n for a single non-zero zone
    assert c["zones_for_half"] == 1 and c["zones_without_pickups"] == 9

    curve = P.lorenz_curve(one)
    assert curve["pickup_share"].to_list()[-2:] == [0.0, 1.0]
    assert curve["zone_share"].to_list()[0] == 0.0
    assert P.concentration(pl.DataFrame({"pickups": []}, schema={"pickups": pl.Int64}))["gini"] == 0


def test_every_service_has_a_label_and_a_color():
    assert set(P.SERVICE_LABELS) == set(CONTRACTS) == set(SERVICE_COLORS)


def test_period_names():
    assert period_label(["2024-01"]) == "January 2024"
    assert period_label(["2023-12", "2024-02"]) == "December 2023 – February 2024"
    assert period_slug(["2024-01", "2024-03"]) == "2024-01_2024-03"


# --- on the lakehouse ------------------------------------------------------------------


@pytest.fixture
def lakehouse(lake):
    """Yellow (48 trips, two per hour on 1 Jan) and Uber/Lyft (5 trips) through gold."""
    raw, bronze = lake
    rows = yellow_rows(24) + yellow_rows(24)
    write_trips(raw / trip_relpath("yellow", "2024-01"), rows)
    write_trips(raw / trip_relpath("fhvhv", "2024-01"), fhvhv_rows(5))
    root = raw.parent
    silver, gold = root / "silver", root / "gold"
    services = ["yellow", "fhvhv"]
    build_bronze(raw, bronze, services, MONTHS, CFG)
    build_silver(bronze, silver, services, MONTHS, CFG)
    build_gold(silver, gold, services, MONTHS, CFG)
    con = connect(CFG)
    register_views(con, bronze, silver, gold)
    yield con, root
    con.close()


def test_profiles_on_the_panel(lakehouse):
    con, _ = lakehouse
    # yellow rows repeat, so silver deduplicates the second copy: 24 yellow + 5 fhvhv
    assert P.included_services(con, MONTHS) == ["yellow", "fhvhv"]
    totals = P.service_totals(con, MONTHS)
    assert totals["trips"].to_list() == [24, 5]
    assert totals["share"].sum() == pytest.approx(1.0)

    hourly = P.city_hourly(con, MONTHS)
    assert hourly.height == 744 and hourly["pickups"].sum() == 29

    daily = P.daily_by_service(con, MONTHS)
    assert daily.filter(pl.col("service") == "yellow")["trips"].to_list() == [24]

    zones = P.zone_totals(con, MONTHS)
    assert zones.height == 263 and zones["pickups"].sum() == 29
    assert zones["share"].sum() == pytest.approx(1.0)
    assert zones.row(0, named=True)["zone"] in {"Newark Airport", "Jamaica Bay", None}

    mix = P.service_mix_by_hour(con, MONTHS)
    by_hour = mix.group_by("hod").agg(pl.col("share").sum())
    assert by_hour.filter(pl.col("share").is_not_null())["share"].to_list() == pytest.approx(
        [1.0] * by_hour.filter(pl.col("share").is_not_null()).height
    )
    midnight = mix.filter(pl.col("hod") == 0)
    assert dict(zip(midnight["service"], midnight["trips"], strict=True)) == {
        "yellow": 1,
        "fhvhv": 1,
    }

    coverage = dict(P.service_coverage(con, MONTHS).iter_rows())
    assert coverage["yellow"] == pytest.approx(24 / (744 * 263))

    with pytest.raises(ValueError):
        P.city_hourly(con, [])


def test_build_report_writes_figures_tables_and_findings(lakehouse, tmp_path):
    con, _ = lakehouse
    shp = tmp_path / "shapes" / "zones.shp"
    shp.parent.mkdir()
    gpd.GeoDataFrame(
        {"LocationID": [1, 2, 3, 3]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(1, 1, 2, 2)],
        crs="EPSG:2263",
    ).to_file(shp)

    out = tmp_path / "eda"
    f = build_report(con, MONTHS, out, shp)
    assert set(f.figures) == {"weekly", "daily", "mix", "lorenz", "map"}
    for name in f.figures.values():
        assert (out / name).stat().st_size > 5_000
    assert f.pickups == 29 and f.hours == 744
    assert [h["name"] for h in f.holidays] == ["New Year's Day"]

    md = (out / "README.md").read_text()
    assert md.startswith("# Exploratory analysis — January 2024")
    assert "**29 pickups** (Yellow taxi, Uber / Lyft (HVFHV))" in md
    for section in ("## When", "## Day to day", "## Where", "## Who", "## What this means"):
        assert section in md
    assert "![Pickups by taxi zone](pickups-by-zone.png)" in md
    assert json.loads((out / "findings.json").read_text())["pickups"] == 29


def test_report_without_map_or_demand(lakehouse, tmp_path):
    con, _ = lakehouse
    f = build_report(con, MONTHS, tmp_path / "eda", shapefile=None)
    assert "map" not in f.figures
    with pytest.raises(ValueError, match="no demand data"):
        build_report(con, ["2024-02"], tmp_path / "none")


def test_cli_eda_report(lakehouse, tmp_path):
    _, root = lakehouse
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"data: {{root: '{root}', services: [yellow, fhvhv], "
        "start_month: '2024-01', end_month: '2024-01'}\n"
    )
    res = CliRunner().invoke(
        cli.app, ["-c", str(cfg), "eda", "report", "--out", str(tmp_path / "docs")]
    )
    assert res.exit_code == 0, res.output
    assert "January 2024: 29 pickups, 4 figures, 1 holidays" in res.output
    assert (tmp_path / "docs" / "2024-01" / "README.md").exists()


def test_cli_eda_report_without_data(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"data: {{root: '{tmp_path}', start_month: '2024-01', end_month: '2024-01'}}\n")
    res = CliRunner().invoke(cli.app, ["-c", str(cfg), "eda", "report", "--out", str(tmp_path)])
    assert res.exit_code == 1
    assert "run the bronze, silver and gold builds first" in res.output
