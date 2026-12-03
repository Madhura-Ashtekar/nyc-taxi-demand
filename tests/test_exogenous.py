from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import duckdb
import httpx
import polars as pl
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import taxidemand.exogenous as exo
from taxidemand import cli
from taxidemand.config import WEATHER_VARIABLES, LakehouseConfig, WeatherConfig
from taxidemand.exogenous import (
    WeatherError,
    build_calendar,
    clock_anomalies,
    fetch_weather,
    to_local_hourly,
    write_calendar,
)
from taxidemand.exogenous.weather import SPEC, get_json, raw_path, request_params, weather_path
from taxidemand.lakehouse import connect, register_views

TZ = "America/New_York"
WCFG = WeatherConfig(base_url="https://meteo.test/v1/archive", backoff_s=0)
VARS = list(WEATHER_VARIABLES)
TODAY = date(2026, 12, 1)


# --- a fake Open-Meteo archive ---------------------------------------------------------


def payload(start: date, end: date, variables=VARS, **overrides) -> dict:
    """What the archive returns for ``timezone=GMT``: 24 UTC hours per day, inclusive."""
    hours = [
        datetime.combine(start, datetime.min.time()) + timedelta(hours=i)
        for i in range(((end - start).days + 1) * 24)
    ]
    series = {
        # temperature rises 0.1 °C per UTC hour (wrapping before it gets implausible), so
        "temperature_2m": [round((i % 400) * 0.1 - 5, 3) for i in range(len(hours))],
        "apparent_temperature": [-8.0] * len(hours),
        "relative_humidity_2m": [70.0] * len(hours),
        "precipitation": [1.0] * len(hours),
        "rain": [0.5] * len(hours),
        "snowfall": [0.0] * len(hours),
        "snow_depth": [0.0] * len(hours),
        "cloud_cover": [50.0] * len(hours),
        "wind_speed_10m": [12.0] * len(hours),
        "wind_gusts_10m": [20.0] * len(hours),
        "weather_code": [3] * len(hours),
    }
    body = {
        "utc_offset_seconds": 0,
        "timezone": "GMT",
        "hourly_units": {v: "°C" if "temp" in v else "x" for v in variables},
        "hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours]}
        | {v: series[v] for v in variables},
    }
    body.update(overrides)
    return body


def utc_index(month_start: date, utc: datetime) -> int:
    return int((utc - datetime.combine(month_start, datetime.min.time())).total_seconds() // 3600)


class Archive:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.fail: dict[str, httpx.Response] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.calls.append(params)
        month = params["start_date"][:7]
        if month in self.fail:
            return self.fail[month]
        start = date.fromisoformat(params["start_date"])
        end = date.fromisoformat(params["end_date"])
        return httpx.Response(200, json=payload(start, end, params["hourly"].split(",")))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


# --- calendar --------------------------------------------------------------------------


def test_calendar_2024_holidays_and_flags():
    cal = build_calendar(date(2024, 1, 1), date(2024, 12, 31))
    assert cal.height == 366
    days = {r["day"]: r for r in cal.iter_rows(named=True)}
    names = [r["holiday"] for r in cal.filter(pl.col("is_holiday")).iter_rows(named=True)]
    assert len(names) == 14
    assert {"Lincoln's Birthday", "Election Day", "Thanksgiving Day"} <= set(names)

    assert days[date(2024, 1, 1)]["is_business_day"] is False
    assert days[date(2024, 1, 2)]["is_business_day"] is True
    assert days[date(2024, 12, 24)]["is_holiday_eve"] is True
    assert days[date(2024, 12, 31)]["is_holiday_eve"] is True  # New Year's Day 2025 follows
    assert days[date(2024, 7, 5)]["is_bridge_day"] is True  # Fri between Thu 4 July and Sat
    assert days[date(2024, 7, 3)]["is_bridge_day"] is False
    assert (
        days[date(2024, 1, 10)]["days_since_holiday"],
        days[date(2024, 1, 10)]["days_to_holiday"],
    ) == (9, 5)
    assert days[date(2024, 1, 15)]["days_to_holiday"] == 0


def test_calendar_observed_days_and_subdivision():
    cal = build_calendar(date(2022, 12, 20), date(2022, 12, 31))
    row = cal.filter(pl.col("day") == date(2022, 12, 26)).row(0, named=True)
    assert row["is_holiday"] and row["is_observed"]  # Christmas fell on a Sunday

    us_only = build_calendar(date(2024, 2, 1), date(2024, 2, 29), subdiv=None)
    assert us_only.filter(pl.col("is_holiday"))["holiday"].to_list() == ["Washington's Birthday"]
    with pytest.raises(ValueError):
        build_calendar(date(2024, 2, 2), date(2024, 2, 1))


def test_clock_anomalies_2024():
    clock = clock_anomalies(date(2024, 1, 1), date(2024, 12, 31), TZ)
    assert clock.to_dicts() == [
        {"hour": datetime(2024, 3, 10, 2), "clock": "dst_gap", "utc_hours": 0},
        {"hour": datetime(2024, 11, 3, 1), "clock": "dst_overlap", "utc_hours": 2},
    ]
    assert clock_anomalies(date(2024, 1, 1), date(2024, 1, 31), TZ).is_empty()
    assert clock_anomalies(date(2024, 6, 1), date(2024, 6, 30), "UTC").is_empty()


# --- converting to the local clock -----------------------------------------------------


def test_january_maps_utc_onto_local_hours():
    df = to_local_hourly(payload(date(2024, 1, 1), date(2024, 2, 1)), "2024-01", VARS, TZ)
    assert df.height == 744 and set(df["clock"]) == {"normal"}
    first = df.row(0, named=True)
    assert first["hour"] == datetime(2024, 1, 1, 0)
    # local midnight EST is 05:00 UTC -> the sixth UTC hour of the response
    assert first["temperature_2m"] == pytest.approx(5 * 0.1 - 5)
    assert df["weather_code"].dtype == pl.Int16
    assert df.columns == ["hour", "clock", *VARS]


def test_spring_forward_gap_is_filled_and_flagged():
    df = to_local_hourly(payload(date(2024, 3, 1), date(2024, 4, 1)), "2024-03", VARS, TZ)
    assert df.height == 744
    rows = {r["hour"]: r for r in df.iter_rows(named=True)}
    before, gap, after = (rows[datetime(2024, 3, 10, h)] for h in (1, 2, 3))
    assert gap["clock"] == "dst_gap"
    assert gap["temperature_2m"] == pytest.approx(
        (before["temperature_2m"] + after["temperature_2m"]) / 2
    )
    assert gap["precipitation"] == 0.0 and before["precipitation"] == 1.0
    assert gap["weather_code"] == 3


def test_fall_back_overlap_sums_amounts_and_averages_states():
    df = to_local_hourly(payload(date(2024, 11, 1), date(2024, 12, 1)), "2024-11", VARS, TZ)
    assert df.height == 720
    overlap = df.filter(pl.col("hour") == datetime(2024, 11, 3, 1)).row(0, named=True)
    assert overlap["clock"] == "dst_overlap"
    assert overlap["precipitation"] == 2.0 and overlap["rain"] == 1.0
    # 01:00 EDT = 05:00 UTC and 01:00 EST = 06:00 UTC on 3 November
    i = utc_index(date(2024, 11, 1), datetime(2024, 11, 3, 5))
    assert overlap["temperature_2m"] == pytest.approx(((i * 0.1 - 5) + ((i + 1) * 0.1 - 5)) / 2)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.update(utc_offset_seconds=-18000), "UTC"),
        (lambda p: p["hourly"].pop("rain"), "lacks hourly series"),
        (lambda p: p["hourly"]["rain"].pop(), "different lengths"),
        (lambda p: p["hourly"]["temperature_2m"].__setitem__(10, 99.0), "implausible"),
        (lambda p: [p["hourly"][k].__delitem__(slice(-48, None)) for k in p["hourly"]], "cover"),
    ],
)
def test_bad_responses_are_rejected(mutate, message):
    p = payload(date(2024, 1, 1), date(2024, 2, 1))
    mutate(p)
    with pytest.raises(WeatherError, match=message):
        to_local_hourly(p, "2024-01", VARS, TZ)


def test_missing_measurements_stay_missing():
    p = payload(date(2024, 1, 1), date(2024, 2, 1))
    p["hourly"]["wind_gusts_10m"][100] = None
    df = to_local_hourly(p, "2024-01", VARS, TZ)
    assert df["wind_gusts_10m"].null_count() == 1  # not interpolated: only DST gaps are filled


# --- HTTP ------------------------------------------------------------------------------


def test_get_json_retries_then_reports_reason():
    responses = iter([httpx.Response(503), httpx.Response(200, json={"ok": 1})])
    client = httpx.Client(transport=httpx.MockTransport(lambda r: next(responses)))
    sleeps = []
    assert get_json(client, "https://x.test", {}, backoff_s=0.5, sleep=sleeps.append) == {"ok": 1}
    assert sleeps == [0.5]

    bad = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(400, json={"error": True, "reason": "Parameter 'x' is wrong"})
        )
    )
    with pytest.raises(WeatherError, match="Parameter 'x' is wrong"):
        get_json(bad, "https://x.test", {})

    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(WeatherError, match="after 3 attempts"):
        get_json(down, "https://x.test", {}, max_retries=2, sleep=lambda _: None)


def test_request_covers_the_local_month_in_utc():
    p = request_params(WCFG, "2024-12")
    assert (p["start_date"], p["end_date"], p["timezone"]) == ("2024-12-01", "2025-01-01", "GMT")
    assert p["hourly"].split(",") == VARS


# --- fetching --------------------------------------------------------------------------


def test_fetch_weather_stores_raw_and_local_hourly(tmp_path):
    archive = Archive()
    raw, out = tmp_path / "raw", tmp_path / "exo"
    report = fetch_weather(raw, out, ["2024-03"], WCFG, archive.client(), today=TODAY)
    assert report.ok and report.fetched == ["2024-03"]
    (m,) = report.months
    assert (m.rows, m.gap_hours, m.overlap_hours) == (744, 1, 0)
    assert m.missing == dict.fromkeys(VARS, 0)
    assert m.units["temperature_2m"] == "°C"
    assert pl.read_parquet(weather_path(out, "2024-03")).height == 744
    assert json.loads(raw_path(raw, "2024-03").read_text())["timezone"] == "GMT"


def test_fetch_weather_is_incremental(tmp_path):
    archive = Archive()
    raw, out = tmp_path / "raw", tmp_path / "exo"
    fetch_weather(raw, out, ["2024-01"], WCFG, archive.client(), today=TODAY)
    archive.calls.clear()
    assert fetch_weather(raw, out, ["2024-01"], WCFG, archive.client(), today=TODAY).skipped
    assert archive.calls == []
    assert fetch_weather(
        raw, out, ["2024-01"], WCFG, archive.client(), force=True, today=TODAY
    ).fetched
    moved = WCFG.model_copy(update={"latitude": 40.64})  # JFK instead of Central Park
    assert fetch_weather(raw, out, ["2024-01"], moved, archive.client(), today=TODAY).fetched


def test_recent_months_wait_and_failures_are_isolated(tmp_path):
    archive = Archive()
    archive.fail["2024-02"] = httpx.Response(400, json={"reason": "bad"})
    report = fetch_weather(
        tmp_path / "raw",
        tmp_path / "exo",
        ["2024-01", "2024-02", "2024-11"],
        WCFG,
        archive.client(),
        today=date(2024, 12, 3),  # November's archive is not final until 7 December
    )
    assert report.fetched == ["2024-01"]
    assert report.incomplete == ["2024-11"]
    assert list(report.failed) == ["2024-02"] and not report.ok


# --- catalog and CLI -------------------------------------------------------------------


def test_catalog_views_align_with_the_panel_clock(tmp_path):
    out = tmp_path / "exo"
    fetch_weather(tmp_path / "raw", out, ["2024-03"], WCFG, Archive().client(), today=TODAY)
    write_calendar(out, date(2024, 3, 1), date(2024, 3, 31))
    with connect(LakehouseConfig(threads=1, memory_limit="256MB")) as con:
        views = register_views(con, tmp_path / "bronze", exogenous_dir=out)
        assert views == ["weather", "calendar", "clock_anomalies"]
        assert con.execute(
            "SELECT count(*), count(DISTINCT hour), count(*) FILTER (WHERE clock = 'dst_gap') "
            "FROM weather"
        ).fetchall() == [(744, 744, 1)]
        assert con.execute(
            "SELECT c.clock FROM weather w JOIN clock_anomalies c USING (hour)"
        ).fetchall() == [("dst_gap",)]
        assert con.execute("SELECT count(*) FROM calendar WHERE is_weekend").fetchall() == [(10,)]


def test_spec_covers_every_configurable_variable():
    assert set(SPEC) == set(WEATHER_VARIABLES)
    with pytest.raises(ValidationError, match="unknown weather variables"):
        WeatherConfig(variables=["temperature_2m", "sunshine"])
    with pytest.raises(ValidationError, match="unknown time zone"):
        WeatherConfig(timezone="Mars/Olympus")


@pytest.fixture
def cli_cfg(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"data: {{root: '{tmp_path / 'data'}', start_month: '2024-03', end_month: '2024-03'}}\n"
        "exogenous: {weather: {base_url: 'https://meteo.test/v1/archive', backoff_s: 0}}\n"
    )
    return cfg


def test_cli_exogenous_calendar(cli_cfg):
    res = CliRunner().invoke(cli.app, ["-c", str(cli_cfg), "exogenous", "calendar"])
    assert res.exit_code == 0, res.output
    assert (
        "31 days 2024-03-01 → 2024-03-31: 0 holidays, 0 bridge days, 1 DST clock anomalies"
        in res.output
    )


def test_cli_exogenous_weather(cli_cfg, monkeypatch):
    archive = Archive()
    monkeypatch.setattr(exo, "make_client", lambda cfg: archive.client())
    res = CliRunner().invoke(cli.app, ["-c", str(cli_cfg), "exogenous", "weather"])
    assert res.exit_code == 0, res.output
    assert "1 fetched" in res.output
    assert "2024-03: 744 hours (1 DST gap hour filled)" in res.output
    assert archive.calls[0]["latitude"] == "40.7812"
    assert isinstance(duckdb.__version__, str)
