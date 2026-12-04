"""Feature store: exact values, point-in-time correctness (leakage) and incremental builds."""

from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from taxidemand import cli
from taxidemand.config import LakehouseConfig
from taxidemand.exogenous import write_calendar
from taxidemand.exogenous.weather import month_range
from taxidemand.features import (
    Feature,
    FeatureError,
    Registry,
    RegistryError,
    StorePaths,
    audit_point_in_time,
    build_features,
    build_frame,
    default_registry,
    feature_columns,
)
from taxidemand.features.registry import WEATHER_COLUMNS, min_periods, window
from taxidemand.features.store import STATE_NAME

TZ = "America/New_York"
CFG = LakehouseConfig(threads=2, memory_limit="1GB")
ZONES = (1, 2, 3)
MONTHS = ("2024-02", "2024-03")
GAP = datetime(2024, 3, 10, 2)  # spring forward: 02:00 does not exist
REG = default_registry()
STORED = [f.name for f in REG.stored]


def month_hours(month: str) -> list[datetime]:
    start, end = month_range(month)
    return [start + timedelta(hours=i) for i in range(int((end - start).total_seconds() // 3600))]


def panel_value(h: datetime, zone: int, seed: int = 0) -> tuple[int, int]:
    """Deterministic pickups/dropoffs with daily rhythm, zeros and some noise."""
    rng = random.Random(f"{seed}:{h.isoformat()}:{zone}")
    base = (4 + 3 * zone) * (1.5 if 8 <= h.hour <= 20 else 0.4)
    pickups = 0 if rng.random() < 0.15 else int(base + rng.randint(0, 6))
    return pickups, int(base / 2 + rng.randint(0, 3))


def write_panel(paths: StorePaths, month: str, value=panel_value) -> None:
    rows = {"hour": [], "zone_id": [], "pickups": [], "dropoffs": []}
    for h in month_hours(month):
        for z in ZONES:
            p, d = (0, 0) if h == GAP else value(h, z)  # gold has no trips in the gap hour
            rows["hour"].append(h)
            rows["zone_id"].append(z)
            rows["pickups"].append(p)
            rows["dropoffs"].append(d)
    dest = paths.demand(month)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hour": pa.array(rows["hour"], pa.timestamp("us")),
                "zone_id": pa.array(rows["zone_id"], pa.int16()),
                "pickups": pa.array(rows["pickups"], pa.int32()),
                "dropoffs": pa.array(rows["dropoffs"], pa.int32()),
            }
        ),
        dest,
    )


def weather_value(h: datetime, col: str, seed: int = 0) -> float:
    rng = random.Random(f"wx{seed}:{h.isoformat()}:{col}")
    if col == "weather_code":
        return rng.choice([0, 3, 61, 71])
    return round(rng.uniform(0, 5), 2)


def write_weather(paths: StorePaths, month: str, value=weather_value) -> None:
    hours = month_hours(month)
    cols = {"hour": pa.array(hours, pa.timestamp("us"))}
    for c in WEATHER_COLUMNS:
        typ = pa.int16() if c == "weather_code" else pa.float64()
        cols[c] = pa.array([value(h, c) for h in hours], typ)
    cols["clock"] = pa.array(["dst_gap" if h == GAP else "normal" for h in hours])
    dest = paths.weather(month)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), dest)


@pytest.fixture
def paths(tmp_path) -> StorePaths:
    p = StorePaths(
        gold=tmp_path / "gold",
        exogenous=tmp_path / "exogenous",
        features=tmp_path / "features",
        zones=tmp_path / "bronze" / "zones" / "taxi_zones.parquet",
    )
    for m in MONTHS:
        write_panel(p, m)
        write_weather(p, m)
    write_calendar(p.exogenous, date(2024, 1, 1), date(2024, 4, 30), "US", "NY", TZ)
    p.zones.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "location_id": pa.array([1, 2, 3], pa.int16()),
                "borough": ["EWR", "Queens", "Manhattan"],
                "zone": ["Newark Airport", "Jamaica Bay", "Alphabet City"],
                "service_zone": ["EWR", "Boro Zone", "Yellow Zone"],
            }
        ),
        p.zones,
    )
    return p


def build(paths: StorePaths, registry: Registry = REG, **kw):
    report = build_features(paths, list(MONTHS), CFG, TZ, registry, **kw)
    assert report.ok, report.failed
    return report


def load(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path).sort("hour", "zone_id")


def series(paths: StorePaths) -> dict[tuple[datetime, int], int | None]:
    """The demand series features see: every panel value, NULL in the spring-forward hour."""
    out = {}
    for m in MONTHS:
        for row in pl.read_parquet(paths.demand(m)).iter_rows(named=True):
            key = (row["hour"], row["zone_id"])
            out[key] = None if row["hour"] == GAP else row["pickups"]
    return out


# --- registry ----------------------------------------------------------------------------------


def test_default_registry_shape():
    assert REG.store_lookback() == 168
    assert REG.target_lookback() == 672
    assert REG.max_horizon() == 24
    REG.check_horizons([1, 3, 6, 12, 24])
    assert {f.availability for f in REG.stage("oracle")} == {"oracle"}
    md = REG.to_markdown()
    assert all(f"`{f.name}`" in md for f in REG)
    as_json = json.loads(json.dumps(REG.to_dict()))
    assert as_json["fingerprint"] == REG.fingerprint()
    assert "wx_temperature_2m_at_target" not in feature_columns(REG)
    assert "wx_temperature_2m_at_target" in feature_columns(REG, include_oracle=True)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([Feature("a", "zone", "x", "pickups"), Feature("a", "zone", "y", "pickups")], "duplicate"),
        ([Feature("Bad-name", "zone", "x", "pickups")], "invalid feature name"),
        ([Feature("y", "zone", "x", "pickups")], "invalid feature name"),
        ([Feature("t", "target", "x", lookback=10, offsets=(24,))], "largest offset"),
        ([Feature("t", "target", "x", lookback=0, offsets=(0,))], "positive offsets"),
        ([Feature("z", "zone", "x", "pickups", offsets=(1,))], "only target"),
        ([Feature("z", "zone", "x")], "missing expression"),
        ([Feature("d", "derived", "x", "a + 1", depends_on=("a",))], "not an earlier"),
        (
            [
                Feature("a", "zone", "x", "lag(pickups, 5)", lookback=5),
                Feature("d", "derived", "x", "a + 1", lookback=1, depends_on=("a",)),
            ],
            "shorter",
        ),
    ],
)
def test_registry_rejects_inconsistent_definitions(features, message):
    with pytest.raises(RegistryError, match=message):
        Registry(tuple(features))


def test_horizon_beyond_a_target_offset_is_refused():
    with pytest.raises(RegistryError, match="leakage"):
        REG.check_horizons([1, 25])
    reduced = REG.without("pickups_same_hour_1d", "pickups_same_hour_mean_7d")
    reduced.check_horizons([168])
    assert reduced.fingerprint() != REG.fingerprint()


# --- exact values ------------------------------------------------------------------------------


def test_features_match_the_panel(paths):
    build(paths)
    s = series(paths)
    f = load(paths.origin("2024-03"))
    assert f.height == len(month_hours("2024-03")) * len(ZONES)
    rows = {(r["hour"], r["zone_id"]): r for r in f.iter_rows(named=True)}
    rng = random.Random(7)
    for origin, zone in rng.sample(sorted(rows), 60):
        r = rows[(origin, zone)]
        for k in (0, 1, 2, 3, 23, 167):
            assert r[f"pickups_lag_{k}h"] == s[(origin - timedelta(hours=k), zone)]
        for n in (3, 24, 168):
            window_vals = [s[(origin - timedelta(hours=i), zone)] for i in range(n)]
            seen = [v for v in window_vals if v is not None]
            expected = sum(seen) / len(seen) if len(seen) >= min_periods(n) else None
            assert r[f"pickups_mean_{n}h"] == pytest.approx(expected)
        city = [s[(origin, z)] for z in ZONES]
        assert r["city_pickups_lag_0h"] == (None if None in city else sum(city))
        last = next(
            (i for i in range(169) if (s[(origin - timedelta(hours=i), zone)] or 0) > 0), None
        )
        assert r["hours_since_pickup"] == (169 if last is None else last)
        assert r["wx_temperature_2m"] == weather_value(origin, "temperature_2m")
        precip = sum(weather_value(origin - timedelta(hours=i), "precipitation") for i in range(3))
        assert r["wx_precipitation_3h"] == pytest.approx(precip)


def test_spring_forward_hour_is_missing_not_zero(paths):
    build(paths)
    f = load(paths.origin("2024-03"))
    at = f.filter(pl.col("hour") == GAP)
    assert at["pickups_lag_0h"].null_count() == len(ZONES)
    assert at["city_pickups_lag_0h"].null_count() == len(ZONES)
    after = f.filter(pl.col("hour") == GAP + timedelta(hours=1))
    assert after["pickups_lag_1h"].null_count() == len(ZONES)
    # a 24 h mean tolerates the one missing hour instead of averaging in a fake zero
    assert after["pickups_mean_24h"].null_count() == 0


def test_missing_history_is_null_not_shifted(paths):
    paths.demand("2024-02").unlink()
    paths.weather("2024-02").unlink()
    report = build_features(paths, list(MONTHS), CFG, TZ)
    assert report.missing == ["2024-02"] and report.built == ["2024-03"]
    f = load(paths.origin("2024-03"))
    first = f.filter(pl.col("hour") == datetime(2024, 3, 1))
    assert first["pickups_lag_1h"].null_count() == len(ZONES)
    assert first["wx_precipitation_3h"].null_count() == 1 * len(ZONES)
    full = f.filter(pl.col("hour") == datetime(2024, 3, 1) + timedelta(hours=min_periods(168) - 1))
    assert full["pickups_mean_168h"].null_count() == 0
    early = f.filter(pl.col("hour") < datetime(2024, 3, 1) + timedelta(hours=min_periods(168) - 1))
    assert early["pickups_mean_168h"].null_count() == early.height


# --- point in time -----------------------------------------------------------------------------


def perturb_after(paths: StorePaths, cutoff: datetime) -> None:
    """Rewrite every input after ``cutoff`` with different values (demand and weather)."""
    for m in MONTHS:
        write_panel(paths, m, lambda h, z: panel_value(h, z, 99 if h > cutoff else 0))
        write_weather(paths, m, lambda h, c: weather_value(h, c, 99 if h > cutoff else 0))


def test_changing_the_future_never_changes_past_features(paths, tmp_path):
    cutoff = datetime(2024, 3, 12, 9)
    build(paths)
    before = {m: load(paths.origin(m)) for m in MONTHS}
    perturb_after(paths, cutoff)
    report = build(paths)
    assert report.built == list(MONTHS[1:])  # February's inputs did not change

    after = load(paths.origin("2024-03"))
    past = pl.col("hour") <= cutoff
    assert after.filter(past).equals(before["2024-03"].filter(past))
    assert not after.filter(~past).equals(before["2024-03"].filter(~past))

    def frame(name: str, oracle: bool) -> pl.DataFrame:
        dest = tmp_path / f"{name}.parquet"
        build_frame(paths, ["2024-03"], [1, 6, 24], CFG, TZ, dest, include_oracle=oracle)
        return pl.read_parquet(dest).sort("origin", "horizon", "zone_id")

    perturbed = frame("perturbed", oracle=True)
    perturb_after(paths, datetime(2100, 1, 1))  # back to the original inputs
    build(paths)
    original = frame("original", oracle=True)
    past = pl.col("origin") <= cutoff
    observed = [c for c in feature_columns(REG) if c not in ("y",)]
    a, b = original.filter(past), perturbed.filter(past)
    assert a.select(observed).equals(b.select(observed))
    assert not a["y"].equals(b["y"])  # targets after the cutoff did change …
    oracle = [f.name for f in REG.stage("oracle")]
    assert not a.select(oracle).equals(b.select(oracle))  # … and so does oracle weather


@pytest.mark.parametrize("name", STORED)
def test_each_feature_reads_only_its_declared_lookback(paths, name):
    """Perturb one hour s; a feature may change only at origins in [s, s + lookback]."""
    s_hour = datetime(2024, 3, 5, 13)
    build(paths)
    before = load(paths.origin("2024-03"))

    def bump_panel(h, z):
        p, d = panel_value(h, z)
        return (p + 1000, d + 1000) if h == s_hour else (p, d)

    def bump_weather(h, c):
        v = weather_value(h, c)
        return v + (50 if c == "weather_code" else 10) if h == s_hour else v

    write_panel(paths, "2024-03", bump_panel)
    write_weather(paths, "2024-03", bump_weather)
    build(paths)
    after = load(paths.origin("2024-03"))
    changed = (
        before.select("hour", "zone_id", pl.col(name).alias("a"))
        .join(after.select("hour", "zone_id", pl.col(name).alias("b")), on=["hour", "zone_id"])
        .filter(~pl.col("a").eq_missing(pl.col("b")))
    )
    lookback = REG[name].lookback
    assert changed.filter(
        (pl.col("hour") < s_hour) | (pl.col("hour") > s_hour + timedelta(hours=lookback))
    ).is_empty(), f"{name} reads outside its declared {lookback} h lookback"
    if name.startswith(("pickups_lag_", "dropoffs_lag_")) or name == "wx_temperature_2m":
        k = int(name.split("_")[-1].removesuffix("h")) if "lag" in name else 0
        assert s_hour + timedelta(hours=k) in changed["hour"].to_list()


def test_audit_passes_and_catches_a_leaky_feature(paths):
    build(paths)
    cutoffs = [datetime(2024, 3, 3, 4), datetime(2024, 3, 20, 17)]
    results = audit_point_in_time(paths, "2024-03", cutoffs, CFG, TZ)
    assert all(r.ok for r in results)
    assert [r.rows for r in results] == [
        (2 * 24 + 5) * 3,
        (19 * 24 + 18) * 3,
    ]  # the gap hour is a row too

    leaky = Registry(
        (
            *REG.features,
            Feature("next_hour", "zone", "peeks ahead", f"lead(pickups, 1) {window(0)}"),
        )
    )
    build(paths, leaky, force=True)
    results = audit_point_in_time(paths, "2024-03", cutoffs, CFG, TZ, leaky)
    for r in results:
        assert r.mismatches["next_hour"] == len(ZONES)  # the cutoff hour sees the next one
        assert sum(r.mismatches.values()) == len(ZONES)


def test_audit_needs_a_built_month(paths):
    with pytest.raises(FeatureError, match="features build"):
        audit_point_in_time(paths, "2024-03", [datetime(2024, 3, 2)], CFG, TZ)


# --- training frame ----------------------------------------------------------------------------


def test_training_frame_targets_and_seasonal_lags(paths, tmp_path):
    build(paths)
    s = series(paths)
    dest = tmp_path / "frame.parquet"
    summary = build_frame(paths, ["2024-03"], [1, 3, 24], CFG, TZ, dest)
    f = pl.read_parquet(dest)
    assert summary.rows == f.height
    assert summary.features == feature_columns(REG)
    assert list(f.columns) == ["origin", "zone_id", "target_hour", "y", *summary.features]
    assert not any(c.endswith("_at_target") for c in f.columns)
    assert (f["target_hour"] - f["origin"]).dt.total_hours().to_list() == f["horizon"].to_list()
    assert GAP not in f["target_hour"].to_list()  # a target that never existed is dropped
    # targets run to the end of the built panel, not beyond
    assert f["target_hour"].max() == datetime(2024, 3, 31, 23)

    raw = {}
    for m in MONTHS:
        for r in pl.read_parquet(paths.demand(m)).iter_rows(named=True):
            raw[(r["hour"], r["zone_id"])] = r["pickups"]
    for r in f.sample(200, seed=1).iter_rows(named=True):
        t, z = r["target_hour"], r["zone_id"]
        assert r["y"] == raw[(t, z)]
        assert r["pickups_same_hour_1w"] == s[(t - timedelta(hours=168), z)]
        assert r["pickups_same_hour_1d"] == s[(t - timedelta(hours=24), z)]
        weeks = [s[(t - timedelta(hours=168 * w), z)] for w in range(1, 5)]
        seen = [v for v in weeks if v is not None]
        expected = sum(seen) / len(seen) if len(seen) >= 3 else None
        assert r["pickups_same_hour_mean_4w"] == pytest.approx(expected)
        assert r["hour_of_week"] == (t.isoweekday() - 1) * 24 + t.hour
        assert r["borough"] == {1: 3, 2: 5, 3: 4}[z]
        assert r["service_zone"] == {1: 3, 2: 2, 3: 4}[z]
    # every target-relative lag reads at or before the origin
    assert (f["horizon"] <= REG.max_horizon()).all()


def test_frame_drops_warmup_and_rejects_unsafe_horizons(paths, tmp_path):
    build(paths)
    dest = tmp_path / "frame.parquet"
    build_frame(paths, ["2024-02"], [1], CFG, TZ, dest)
    f = pl.read_parquet(dest)
    assert f["origin"].min() >= datetime(2024, 2, 1) + timedelta(hours=672 - 1)
    build_frame(paths, ["2024-02"], [1], CFG, TZ, dest, drop_warmup=False)
    assert pl.read_parquet(dest)["origin"].min() == datetime(2024, 2, 1)
    with pytest.raises(RegistryError, match="leakage"):
        build_frame(paths, ["2024-03"], [48], CFG, TZ, dest)


def test_frame_needs_calendar_coverage(paths, tmp_path):
    build(paths)
    write_calendar(paths.exogenous, date(2024, 3, 1), date(2024, 3, 15), "US", "NY", TZ)
    with pytest.raises(FeatureError, match="calendar covers"):
        build_frame(paths, ["2024-03"], [1], CFG, TZ, tmp_path / "f.parquet")


# --- incremental builds ------------------------------------------------------------------------


def test_builds_are_incremental(paths):
    first = build(paths)
    assert first.built == list(MONTHS)
    state = json.loads((paths.features / STATE_NAME).read_text())
    assert state["partitions"]["2024-03"]["rows"] == len(month_hours("2024-03")) * 3
    assert json.loads((paths.features / "registry.json").read_text())["fingerprint"] == (
        REG.fingerprint()
    )

    assert build(paths).skipped == list(MONTHS)
    # February is March's history: changing it rebuilds both
    write_panel(paths, "2024-02", lambda h, z: panel_value(h, z, 5))
    assert build(paths).built == list(MONTHS)
    # a registry change rebuilds everything
    assert build(paths, REG.without("pickups_max_24h")).built == list(MONTHS)
    assert "pickups_max_24h" not in load(paths.origin("2024-03")).columns
    assert build(paths, force=True).built == list(MONTHS)


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_features_end_to_end(paths, tmp_path):
    root = paths.gold.parent
    # the CLI derives layer paths from the data root
    assert paths == StorePaths(
        root / "gold",
        root / "exogenous",
        root / "features",
        root / "bronze/zones/taxi_zones.parquet",
    )
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"data: {{root: {root}, services: [yellow], "
        "start_month: '2024-02', end_month: '2024-03'}\n"
        "lakehouse: {threads: 2, memory_limit: 1GB}\n"
        "forecast: {horizons: [1, 24]}\n"
    )
    runner = CliRunner()

    def run(*args: str):
        res = runner.invoke(cli.app, ["-c", str(cfg), *args])
        assert res.exit_code == 0, res.output
        return res.output

    out = run("features", "build")
    assert "2 built" in out and "2024-03: 2,232 origins × 30 features" in out
    con = duckdb.connect(str(root / "bronze" / "lakehouse.duckdb"))
    assert con.sql("SELECT count(*) FROM features").fetchall()[0][0] == (696 + 744) * 3
    con.close()

    out = run("features", "audit", "--month", "2024-03", "--cutoffs", "2")
    assert "point-in-time correct at 2 cutoffs" in out

    doc = tmp_path / "features.md"
    out = run("features", "registry", "--out", str(doc))
    assert "longest safe horizon 24 h" in out
    assert "`pickups_same_hour_1w`" in doc.read_text()

    out = run("features", "frame", "--start", "2024-03", "--end", "2024-03")
    assert "horizons [1, 24], 50 features" in out
    assert (root / "features" / "frames" / "2024-03_2024-03.parquet").exists()

    res = runner.invoke(cli.app, ["-c", str(cfg), "features", "audit", "--month", "2024-01"])
    assert res.exit_code == 1 and "features build" in res.output
