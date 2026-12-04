"""The offline feature store: observed features per (origin hour, zone), point-in-time correct.

For each month, every (hour, zone) row of the demand panel becomes a forecast origin and gets the
registry's ``zone``, ``city``, ``weather`` and ``derived`` features, computed from data at or
before that hour only. The computation runs over a contiguous hour × zone grid that starts
``lookback`` hours before the month, so window functions never skip over missing data:

* hours of months that have not been built are NULL, never silently shifted;
* the spring-forward hour, which has no demand by construction, is NULL in the input series;
* rolling statistics need ``MIN_COVERAGE`` of their window, otherwise they are NULL.

``build_features`` is incremental: a month is rebuilt when the registry changes or any input file
it reads (its own and the previous month's panel and weather) changes. ``audit_point_in_time``
re-derives a month's features as they would have been computed at a cutoff hour — with every
input after the cutoff hidden — and checks that the stored features up to the cutoff are
identical. A feature that peeks at the future fails the audit.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb

from taxidemand.config import DataConfig, LakehouseConfig
from taxidemand.exogenous.calendar import clock_anomalies
from taxidemand.exogenous.weather import month_range
from taxidemand.features.registry import (
    STORED_STAGES,
    WEATHER_COLUMNS,
    Registry,
    default_registry,
)
from taxidemand.lakehouse.bronze import write_parquet
from taxidemand.lakehouse.catalog import ZONES_FILE, connect, literal
from taxidemand.lakehouse.gold import demand_path

log = logging.getLogger(__name__)

FEATURES_VERSION = 1
STATE_NAME = "_state.json"
STATE_VERSION = 1
REGISTRY_NAME = "registry.json"
ORIGIN_DIR = "origin"
TOLERANCE = 1e-9  # relative, for the audit's float comparisons


class FeatureError(Exception):
    """The feature store cannot be built or fails a point-in-time check."""


@dataclass(frozen=True)
class StorePaths:
    gold: Path
    exogenous: Path
    features: Path
    zones: Path

    @classmethod
    def from_data(cls, data: DataConfig) -> StorePaths:
        return cls(
            gold=data.layer("gold"),
            exogenous=data.layer("exogenous"),
            features=data.layer("features"),
            zones=data.layer("bronze") / ZONES_FILE,
        )

    def demand(self, month: str) -> Path:
        return demand_path(self.gold, month)

    def weather(self, month: str) -> Path:
        return self.exogenous / "weather" / f"month={month}" / "part-0.parquet"

    def origin(self, month: str) -> Path:
        return self.features / ORIGIN_DIR / f"month={month}" / "part-0.parquet"

    @property
    def calendar(self) -> Path:
        return self.exogenous / "calendar" / "calendar.parquet"


def ts(value: datetime) -> str:
    return f"TIMESTAMP '{value:%Y-%m-%d %H:%M:%S}'"


def months_covering(start: datetime, end: datetime) -> list[str]:
    """``YYYY-MM`` months overlapping the half-open interval ``[start, end)``."""
    out, y, m = [], start.year, start.month
    while datetime(y, m, 1) < end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def dst_gaps(start: datetime, end: datetime, tz: str) -> list[datetime]:
    """Spring-forward hours (no real time behind them) on the naive clock in ``[start, end)``."""
    clock = clock_anomalies(start.date(), (end - timedelta(hours=1)).date(), tz)
    return [
        h
        for h, c in zip(clock["hour"], clock["clock"], strict=True)
        if c == "dst_gap" and start <= h < end
    ]


def in_list(col: str, hours: Sequence[datetime]) -> str:
    return f"{col} IN ({', '.join(ts(h) for h in hours)})" if hours else "false"


def parquet_or_empty(files: Sequence[Path], columns: dict[str, str]) -> str:
    """A relation over ``files`` with ``columns``, or an empty one of that shape."""
    cols = ", ".join(columns)
    if files:
        paths = "[" + ", ".join(literal(f) for f in files) + "]"
        return f"SELECT {cols} FROM read_parquet({paths}, union_by_name = true)"
    typed = ", ".join(f"CAST(NULL AS {t}) AS {c}" for c, t in columns.items())
    return f"SELECT {typed} WHERE false"


def series_sql(
    paths: StorePaths, start: datetime, end: datetime, tz: str, cutoff: datetime | None = None
) -> tuple[str, str]:
    """CTE bodies for the zone demand series and the weather series on ``[start, end)``.

    Both are complete hour grids; anything not observed by ``cutoff`` (inclusive) is NULL, as is
    demand in the spring-forward hour.
    """
    months = months_covering(start, end)
    demand = [paths.demand(m) for m in months if paths.demand(m).exists()]
    weather = [paths.weather(m) for m in months if paths.weather(m).exists()]
    hidden = [in_list("g.hour", dst_gaps(start, end, tz))]
    if cutoff is not None:
        hidden.append(f"g.hour > {ts(cutoff)}")
    hide = " OR ".join(hidden)
    hours = (
        f"SELECT unnest(generate_series({ts(start)}, {ts(end - timedelta(hours=1))}, "
        "INTERVAL 1 HOUR)) AS hour"
    )
    panel = parquet_or_empty(
        demand,
        {"hour": "TIMESTAMP", "zone_id": "SMALLINT", "pickups": "INTEGER", "dropoffs": "INTEGER"},
    )
    zones = f"SELECT DISTINCT zone_id FROM ({panel})"
    zone_series = (
        f"SELECT g.hour, z.zone_id, "
        f"CASE WHEN {hide} THEN NULL ELSE p.pickups END AS pickups, "
        f"CASE WHEN {hide} THEN NULL ELSE p.dropoffs END AS dropoffs "
        f"FROM ({hours}) g CROSS JOIN ({zones}) z "
        f"LEFT JOIN ({panel}) p ON p.hour = g.hour AND p.zone_id = z.zone_id"
    )
    wx = parquet_or_empty(
        weather,
        {"hour": "TIMESTAMP"}
        | {c: ("SMALLINT" if c == "weather_code" else "DOUBLE") for c in WEATHER_COLUMNS},
    )
    wx_hide = f"g.hour > {ts(cutoff)}" if cutoff is not None else "false"
    weather_series = (
        "SELECT g.hour, "
        + ", ".join(f"CASE WHEN {wx_hide} THEN NULL ELSE w.{c} END AS {c}" for c in WEATHER_COLUMNS)
        + f" FROM ({hours}) g LEFT JOIN ({wx}) w ON w.hour = g.hour"
    )
    return zone_series, weather_series


def month_sql(
    paths: StorePaths, month: str, registry: Registry, tz: str, cutoff: datetime | None = None
) -> str:
    """The SELECT producing one month of origin features."""
    start, end = month_range(month)
    lookback = registry.store_lookback()
    zone_series, weather_series = series_sql(
        paths, start - timedelta(hours=lookback), end, tz, cutoff
    )

    def cols(stage: str) -> str:
        return "".join(f", {f.expr} AS {f.name}" for f in registry.stage(stage))

    derived = "".join(f", {f.expr} AS {f.name}" for f in registry.stage("derived"))
    return (
        f"WITH series AS ({zone_series}), "
        "city AS (SELECT hour, sum(pickups) AS pickups, sum(dropoffs) AS dropoffs "
        "FROM series GROUP BY hour), "
        f"wxs AS ({weather_series}), "
        f"zone_f AS (SELECT hour, zone_id{cols('zone')} FROM series), "
        f"city_f AS (SELECT hour{cols('city')} FROM city), "
        f"wx_f AS (SELECT hour{cols('weather')} FROM wxs), "
        "base AS (SELECT * FROM zone_f JOIN city_f USING (hour) JOIN wx_f USING (hour) "
        f"WHERE hour >= {ts(start)} AND hour < {ts(end)}) "
        f"SELECT *{derived} FROM base ORDER BY hour, zone_id"
    )


def file_digest(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def month_inputs(paths: StorePaths, month: str, registry: Registry, tz: str) -> str:
    """Fingerprint of everything a month's features are computed from."""
    start, end = month_range(month)
    months = months_covering(start - timedelta(hours=registry.store_lookback()), end)
    parts = [FEATURES_VERSION, registry.fingerprint(), tz]
    for m in months:
        parts.append(f"{m}:{file_digest(paths.demand(m))}:{file_digest(paths.weather(m))}")
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class FeaturePartition:
    month: str
    inputs: str
    registry: str
    rows: int
    features: int
    null_rates: dict[str, float]
    built_at: str


class FeatureState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.partitions: dict[str, FeaturePartition] = {}
        if path.exists():
            raw = json.loads(path.read_text())
            if raw.get("version") != STATE_VERSION:
                raise ValueError(f"unsupported feature state version in {path}")
            self.partitions = {k: FeaturePartition(**v) for k, v in raw["partitions"].items()}

    def save(self) -> None:
        payload = {
            "version": STATE_VERSION,
            "partitions": {k: asdict(v) for k, v in sorted(self.partitions.items())},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.path)


@dataclass
class FeatureReport:
    built: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    partitions: list[FeaturePartition] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        return (
            f"{len(self.built)} built, {len(self.skipped)} up to date, "
            f"{len(self.missing)} without a demand panel, {len(self.failed)} failed"
        )


def null_rates(con: duckdb.DuckDBPyConnection, path: Path, names: list[str]) -> dict[str, float]:
    exprs = ", ".join(f"avg(CAST({n} IS NULL AS INTEGER))" for n in names)
    row = con.sql(f"SELECT {exprs} FROM read_parquet({literal(path)})").fetchall()[0]
    return {n: round(float(r), 6) for n, r in zip(names, row, strict=True)}


def write_registry(features_dir: Path, registry: Registry) -> Path:
    path = features_dir / REGISTRY_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry.to_dict(), indent=2) + "\n")
    return path


def build_features(
    paths: StorePaths,
    months: Iterable[str],
    cfg: LakehouseConfig,
    tz: str,
    registry: Registry | None = None,
    *,
    force: bool = False,
) -> FeatureReport:
    """Materialise origin features for every month in scope that has a demand panel."""
    registry = registry or default_registry()
    report = FeatureReport()
    state = FeatureState(paths.features / STATE_NAME)
    names = [f.name for f in registry.stored]
    write_registry(paths.features, registry)
    with connect(cfg) as con:
        try:
            for month in months:
                if not paths.demand(month).exists():
                    report.missing.append(month)
                    continue
                inputs = month_inputs(paths, month, registry, tz)
                dest = paths.origin(month)
                prev = state.partitions.get(month)
                if not force and prev is not None and prev.inputs == inputs and dest.exists():
                    report.skipped.append(month)
                    report.partitions.append(prev)
                    continue
                try:
                    write_parquet(con, month_sql(paths, month, registry, tz), dest, cfg)
                    rows = con.sql(
                        f"SELECT count(*) FROM read_parquet({literal(dest)})"
                    ).fetchall()[0][0]
                    expected = con.sql(
                        f"SELECT count(*) FROM read_parquet({literal(paths.demand(month))})"
                    ).fetchall()[0][0]
                    if rows != expected:
                        dest.unlink(missing_ok=True)
                        raise FeatureError(f"{rows} feature rows for {expected} panel rows")
                    rates = null_rates(con, dest, names)
                except (FeatureError, duckdb.Error) as exc:
                    log.warning("failed %s: %s", month, exc)
                    report.failed[month] = str(exc)
                    continue
                part = FeaturePartition(
                    month=month,
                    inputs=inputs,
                    registry=registry.fingerprint(),
                    rows=rows,
                    features=len(names),
                    null_rates=rates,
                    built_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                state.partitions[month] = part
                report.built.append(month)
                report.partitions.append(part)
        finally:
            state.save()
    report.partitions.sort(key=lambda p: p.month)
    return report


@dataclass(frozen=True)
class AuditResult:
    month: str
    cutoff: datetime
    rows: int  # origin rows at or before the cutoff that were compared
    mismatches: dict[str, int]  # feature -> rows whose stored value differs

    @property
    def ok(self) -> bool:
        return not any(self.mismatches.values())


def differs(a: str, b: str) -> str:
    """SQL: the two values differ (NULL-aware, with a relative tolerance for floats)."""
    return (
        f"(({a} IS NULL) <> ({b} IS NULL) OR abs(CAST({a} AS DOUBLE) - CAST({b} AS DOUBLE)) > "
        f"{TOLERANCE} * greatest(1, abs(CAST({a} AS DOUBLE))))"
    )


def audit_point_in_time(
    paths: StorePaths,
    month: str,
    cutoffs: Iterable[datetime],
    cfg: LakehouseConfig,
    tz: str,
    registry: Registry | None = None,
    *,
    stored: Path | None = None,
) -> list[AuditResult]:
    """Recompute ``month`` with inputs after each cutoff hidden and compare with the store."""
    registry = registry or default_registry()
    stored = stored or paths.origin(month)
    if not stored.exists():
        raise FeatureError(f"no stored features for {month}; run `taxidemand features build`")
    names = [f.name for f in registry.stored]
    results = []
    with connect(cfg) as con:
        for cutoff in cutoffs:
            recomputed = month_sql(paths, month, registry, tz, cutoff)
            checks = ", ".join(
                f"count(*) FILTER (WHERE {differs('s.' + n, 'r.' + n)})" for n in names
            )
            row = con.sql(
                f"WITH r AS ({recomputed}) SELECT count(*), {checks} "
                f"FROM read_parquet({literal(stored)}) s JOIN r USING (hour, zone_id) "
                f"WHERE hour <= {ts(cutoff)}"
            ).fetchall()[0]
            results.append(
                AuditResult(
                    month=month,
                    cutoff=cutoff,
                    rows=int(row[0]),
                    mismatches={n: int(v) for n, v in zip(names, row[1:], strict=True)},
                )
            )
    return results


__all__ = [
    "STORED_STAGES",
    "AuditResult",
    "FeatureError",
    "FeaturePartition",
    "FeatureReport",
    "FeatureState",
    "StorePaths",
    "audit_point_in_time",
    "build_features",
    "month_sql",
    "series_sql",
]
