"""Hourly historical weather from the Open-Meteo archive, aligned to the demand panel's clock.

The archive is queried in UTC and every hour is converted to the naive New York clock that the
TLC data uses, producing exactly one row per local hour of the month — the same grid as the
demand panel:

* in the fall-back **overlap** two real hours land on one local hour: amounts (precipitation,
  rain, snowfall) are summed, states (temperature, humidity, wind, cloud, snow depth) averaged
  and the weather code takes the more severe value;
* the spring-forward **gap** hour has no real time behind it: states are interpolated from the
  neighbouring hours, amounts are zero and the code is carried forward.

Each row's ``clock`` says which of ``normal``, ``dst_gap`` or ``dst_overlap`` applies. Responses
are validated (shape, units, plausible ranges, complete coverage of the month), the raw JSON is
kept under ``raw/weather`` for audit, and months are fetched only once they are old enough to be
final in the archive.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import polars as pl

from taxidemand import __version__
from taxidemand.config import WeatherConfig
from taxidemand.exogenous.calendar import clock_anomalies
from taxidemand.ingest.download import RETRYABLE_STATUS

log = logging.getLogger(__name__)

Kind = Literal["state", "amount", "code"]

# How each variable is combined in the fall-back overlap and filled in the spring-forward gap,
# and the range outside which a value is treated as corrupt.
SPEC: dict[str, tuple[Kind, float, float]] = {
    "temperature_2m": ("state", -40, 50),
    "apparent_temperature": ("state", -55, 60),
    "relative_humidity_2m": ("state", 0, 100),
    "precipitation": ("amount", 0, 250),
    "rain": ("amount", 0, 250),
    "snowfall": ("amount", 0, 60),
    "snow_depth": ("state", 0, 10),
    "cloud_cover": ("state", 0, 100),
    "wind_speed_10m": ("state", 0, 250),
    "wind_gusts_10m": ("state", 0, 350),
    "weather_code": ("code", 0, 99),
}

STATE_NAME = "_state.json"
STATE_VERSION = 1
WEATHER_DIR = "weather"


class WeatherError(Exception):
    """The archive returned something unusable."""


def month_range(month: str) -> tuple[datetime, datetime]:
    """Naive local start (inclusive) and end (exclusive) of a ``YYYY-MM`` month."""
    y, m = map(int, month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return datetime(y, m, 1), datetime(ny, nm, 1)


def request_params(cfg: WeatherConfig, month: str) -> dict[str, str]:
    """Archive query covering the whole local month in UTC (first day to first of next)."""
    start, end = month_range(month)
    return {
        "latitude": f"{cfg.latitude:.4f}",
        "longitude": f"{cfg.longitude:.4f}",
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "hourly": ",".join(cfg.variables),
        "timezone": "GMT",
    }


def params_key(params: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


def make_client(cfg: WeatherConfig) -> httpx.Client:
    return httpx.Client(timeout=cfg.timeout_s, headers={"User-Agent": f"taxidemand/{__version__}"})


def get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, str],
    *,
    max_retries: int = 4,
    backoff_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """GET ``url`` as JSON, retrying transient failures with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in RETRYABLE_STATUS:
                raise httpx.TransportError(f"HTTP {resp.status_code}")
            if resp.status_code >= 400:
                try:
                    reason = resp.json().get("reason", resp.text)
                except ValueError:
                    reason = resp.text
                raise WeatherError(f"HTTP {resp.status_code}: {reason}")
            return resp.json()
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise WeatherError(f"{url}: {exc} (after {attempt + 1} attempts)") from exc
            sleep(backoff_s * 2**attempt)
    raise AssertionError("unreachable")


def _aggregate(name: str) -> pl.Expr:
    kind = SPEC[name][0]
    col = pl.col(name)
    if kind == "state":
        return col.mean()
    if kind == "amount":
        return pl.when(col.count() > 0).then(col.sum()).alias(name)
    return col.max()


def _fill_gap(name: str) -> pl.Expr:
    kind = SPEC[name][0]
    col, gap = pl.col(name), pl.col("clock") == "dst_gap"
    if kind == "state":
        filled = col.interpolate()
    elif kind == "amount":
        filled = pl.lit(0.0)
    else:
        filled = col.forward_fill()
    return pl.when(gap).then(filled).otherwise(col).alias(name)


def to_local_hourly(payload: dict, month: str, variables: Iterable[str], tz: str) -> pl.DataFrame:
    """Validate an archive response and put it on the month's naive local hourly grid."""
    variables = list(variables)
    if payload.get("utc_offset_seconds", 0) != 0:
        raise WeatherError("expected a UTC (GMT) response")
    hourly = payload.get("hourly") or {}
    missing = [k for k in ("time", *variables) if k not in hourly]
    if missing:
        raise WeatherError(f"response lacks hourly series {missing}")
    n = len(hourly["time"])
    if any(len(hourly[v]) != n for v in variables):
        raise WeatherError("hourly series have different lengths")

    raw = pl.DataFrame(
        {"time": hourly["time"]}
        | {v: pl.Series(v, hourly[v], dtype=pl.Float64, strict=False) for v in variables}
    )
    bad = {}
    for v in variables:
        _, lo, hi = SPEC[v]
        out_of_range = raw.filter((pl.col(v) < lo) | (pl.col(v) > hi)).height
        if out_of_range:
            bad[v] = out_of_range
    if bad:
        raise WeatherError(f"implausible values (count per variable): {bad}")

    local = raw.with_columns(
        pl.col("time")
        .str.to_datetime("%Y-%m-%dT%H:%M", time_zone="UTC", time_unit="us")
        .dt.convert_time_zone(tz)
        .dt.replace_time_zone(None)
        .alias("hour")
    )
    agg = local.group_by("hour").agg(*[_aggregate(v) for v in variables], pl.len().alias("_n"))

    start, end = month_range(month)
    grid = pl.DataFrame(
        {"hour": pl.datetime_range(start, end, "1h", closed="left", time_unit="us", eager=True)}
    )
    clock = clock_anomalies(start.date(), (end - timedelta(days=1)).date(), tz).select(
        "hour", "clock"
    )
    out = (
        grid.join(agg, on="hour", how="left")
        .join(clock, on="hour", how="left")
        .with_columns(pl.col("clock").fill_null("normal"))
        .sort("hour")
    )
    uncovered = out.filter(pl.col("_n").is_null() & (pl.col("clock") != "dst_gap")).height
    if uncovered:
        raise WeatherError(f"response does not cover {uncovered} hours of {month}")
    out = out.with_columns(*[_fill_gap(v) for v in variables]).drop("_n")
    if "weather_code" in variables:
        out = out.with_columns(pl.col("weather_code").cast(pl.Int16))
    return out.select("hour", "clock", *variables)


# --- build -----------------------------------------------------------------------------


def weather_path(out_dir: Path, month: str) -> Path:
    return out_dir / WEATHER_DIR / f"month={month}" / "part-0.parquet"


def raw_path(raw_dir: Path, month: str) -> Path:
    return raw_dir / WEATHER_DIR / f"month={month}" / "open-meteo.json"


@dataclass(frozen=True)
class WeatherMonth:
    month: str
    params: str
    fetched_at: str
    rows: int
    gap_hours: int
    overlap_hours: int
    missing: dict[str, int]
    units: dict[str, str]
    raw_sha256: str


@dataclass
class WeatherReport:
    fetched: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    months: list[WeatherMonth] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        return (
            f"{len(self.fetched)} fetched, {len(self.skipped)} up to date, "
            f"{len(self.incomplete)} not final yet, {len(self.failed)} failed"
        )


def _load_state(path: Path) -> dict[str, WeatherMonth]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    if raw.get("version") != STATE_VERSION:
        raise ValueError(f"unsupported weather state version in {path}")
    return {k: WeatherMonth(**v) for k, v in raw["months"].items()}


def _save_state(path: Path, months: dict[str, WeatherMonth]) -> None:
    payload = {
        "version": STATE_VERSION,
        "months": {k: asdict(v) for k, v in sorted(months.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _write_atomic(df: pl.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(dest)


def fetch_weather(
    raw_dir: Path,
    out_dir: Path,
    months: Iterable[str],
    cfg: WeatherConfig,
    client: httpx.Client,
    *,
    force: bool = False,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> WeatherReport:
    """Fetch, validate and store each month's local-hour weather; skip what is up to date."""
    today = today or datetime.now(UTC).date()
    state_path = out_dir / WEATHER_DIR / STATE_NAME
    state = _load_state(state_path)
    report = WeatherReport()
    try:
        for month in months:
            params = request_params(cfg, month)
            key = params_key(params)
            dest = weather_path(out_dir, month)
            prev = state.get(month)
            if not force and prev is not None and prev.params == key and dest.exists():
                report.skipped.append(month)
                report.months.append(prev)
                continue
            _, end = month_range(month)
            if end.date() + timedelta(days=cfg.archive_lag_days) > today:
                report.incomplete.append(month)
                continue
            try:
                payload = get_json(
                    client,
                    cfg.base_url,
                    params,
                    max_retries=cfg.max_retries,
                    backoff_s=cfg.backoff_s,
                    sleep=sleep,
                )
                df = to_local_hourly(payload, month, cfg.variables, cfg.timezone)
            except WeatherError as exc:
                log.warning("weather %s failed: %s", month, exc)
                report.failed[month] = str(exc)
                continue
            body = json.dumps(payload, sort_keys=True).encode()
            raw = raw_path(raw_dir, month)
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(body)
            _write_atomic(df, dest)
            normal = df.filter(pl.col("clock") != "dst_gap")
            entry = WeatherMonth(
                month=month,
                params=key,
                fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                rows=df.height,
                gap_hours=df.filter(pl.col("clock") == "dst_gap").height,
                overlap_hours=df.filter(pl.col("clock") == "dst_overlap").height,
                missing={v: int(normal[v].null_count()) for v in cfg.variables},
                units={v: payload.get("hourly_units", {}).get(v, "") for v in cfg.variables},
                raw_sha256=hashlib.sha256(body).hexdigest(),
            )
            state[month] = entry
            report.fetched.append(month)
            report.months.append(entry)
    finally:
        _save_state(state_path, state)
    report.months.sort(key=lambda m: m.month)
    return report
