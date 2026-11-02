"""Gold layer: the zone × hour demand panel the forecasting models train on.

For every month the panel has exactly one row per (hour, taxi zone) — 263 real zones × every hour
of the month — with pickups and dropoffs counted from silver trips. Hours in which a zone saw no
trips are present with zero counts (zero-filling), so a model sees true zeros rather than gaps.

Columns:

* ``pickups``, ``dropoffs`` — all services in the build;
* ``pickups_<service>`` — per service; NULL (not zero) for services not in the build, so an
  absent dataset is never mistaken for zero demand;
* ``mean_trip_distance``, ``mean_duration_min``, ``mean_fare`` — over the zone-hour's pickups,
  NULL when there were none.

Notes on the time axis: TLC timestamps are naive local (New York) times, and the panel uses the
same naive clock. The spring-forward hour therefore has no trips by construction, and the
fall-back hour holds two real hours of trips. Dropoffs after the end of the month (trips spanning
midnight on the last day) fall outside the month's grid and are not counted.

Trips whose pickup zone is 264 ("Unknown") or 265 ("Outside of NYC") are not part of the grid;
they are counted per month as ``unzoned`` so the panel still reconciles with silver.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from taxidemand.config import LakehouseConfig
from taxidemand.lakehouse.bronze import month_bounds, partition_key, write_parquet
from taxidemand.lakehouse.catalog import DEMAND_DIR, connect, literal
from taxidemand.lakehouse.contracts import CONTRACTS, quote
from taxidemand.lakehouse.silver import STATE_NAME as SILVER_STATE
from taxidemand.lakehouse.silver import SilverState, silver_path

log = logging.getLogger(__name__)

GOLD_VERSION = 1
STATE_NAME = "_state.json"
STATE_VERSION = 1
GRID_ZONES = 263  # taxi zones 1..263; 264/265 are "Unknown" / "Outside of NYC"
SERVICES = tuple(CONTRACTS)


class GoldError(Exception):
    """The panel does not reconcile with its silver input."""


def demand_path(gold_dir: Path, month: str) -> Path:
    return gold_dir / DEMAND_DIR / f"month={month}" / "part-0.parquet"


def silver_scan(files: list[Path]) -> str:
    """``read_parquet`` over specific silver files, keeping ``service`` from the path."""
    paths = "[" + ", ".join(literal(f) for f in files) + "]"
    return (
        f"read_parquet({paths}, hive_partitioning = true, "
        "hive_types = {'service': VARCHAR, 'month': VARCHAR})"
    )


def hour_grid_sql(month: str) -> str:
    """Every (hour, zone) of ``month`` on the naive local clock."""
    start, end = month_bounds(month)
    return (
        "SELECT CAST(h.hour AS TIMESTAMP) AS hour, CAST(z.zone_id AS SMALLINT) AS zone_id FROM "
        f"(SELECT unnest(generate_series({start}, {end} - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) "
        "AS hour) h CROSS JOIN "
        f"(SELECT unnest(range(1, {GRID_ZONES + 1})) AS zone_id) z"
    )


def panel_sql(files: list[Path], month: str, services: Iterable[str]) -> str:
    included = set(services)
    trips = silver_scan(files)
    per_service = ", ".join(
        f"count(*) FILTER (WHERE service = '{s}') AS {quote('pickups_' + s)}" for s in SERVICES
    )
    service_cols = ", ".join(
        (
            f"CAST(coalesce(p.{quote('pickups_' + s)}, 0) AS INTEGER)"
            if s in included
            else "CAST(NULL AS INTEGER)"
        )
        + f" AS {quote('pickups_' + s)}"
        for s in SERVICES
    )
    return (
        f"WITH grid AS ({hour_grid_sql(month)}), "
        f"trips AS (SELECT * FROM {trips}), "
        "p AS (SELECT pickup_hour AS hour, pu_location_id AS zone_id, count(*) AS pickups, "
        f"{per_service}, avg(trip_distance) AS mean_trip_distance, "
        "avg(duration_s) / 60.0 AS mean_duration_min, avg(fare_amount) AS mean_fare "
        "FROM trips GROUP BY ALL), "
        "d AS (SELECT date_trunc('hour', dropoff_at) AS hour, do_location_id AS zone_id, "
        "count(*) AS dropoffs FROM trips GROUP BY ALL) "
        "SELECT g.hour, g.zone_id, "
        "CAST(coalesce(p.pickups, 0) AS INTEGER) AS pickups, "
        "CAST(coalesce(d.dropoffs, 0) AS INTEGER) AS dropoffs, "
        f"{service_cols}, p.mean_trip_distance, p.mean_duration_min, p.mean_fare "
        "FROM grid g LEFT JOIN p USING (hour, zone_id) LEFT JOIN d USING (hour, zone_id) "
        "ORDER BY g.hour, g.zone_id"
    )


@dataclass(frozen=True)
class GoldPartition:
    month: str
    services: list[str]
    inputs: str
    rows: int
    hours: int
    pickups: int
    unzoned: int
    zero_rate: float  # share of zone-hours with no pickups
    built_at: str


class GoldState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.partitions: dict[str, GoldPartition] = {}
        if path.exists():
            raw = json.loads(path.read_text())
            if raw.get("version") != STATE_VERSION:
                raise ValueError(f"unsupported gold state version in {path}")
            self.partitions = {k: GoldPartition(**v) for k, v in raw["partitions"].items()}

    def save(self) -> None:
        payload = {
            "version": STATE_VERSION,
            "partitions": {k: asdict(v) for k, v in sorted(self.partitions.items())},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.path)


def build_month(
    con: duckdb.DuckDBPyConnection,
    files: list[Path],
    month: str,
    services: list[str],
    dest: Path,
    cfg: LakehouseConfig,
) -> tuple[int, int, int, int, float]:
    """Write one month's panel; return (rows, hours, pickups, unzoned, zero_rate)."""
    write_parquet(con, panel_sql(files, month, services), dest, cfg)
    rows, hours, pickups, zeros = con.execute(
        "SELECT count(*), count(DISTINCT hour), sum(pickups), count(*) FILTER (WHERE pickups = 0) "
        f"FROM read_parquet({literal(dest)})"
    ).fetchone()
    total, unzoned = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE pu_location_id NOT BETWEEN 1 AND "
        f"{GRID_ZONES}) FROM {silver_scan(files)}"
    ).fetchone()
    if rows != hours * GRID_ZONES or pickups + unzoned != total:
        dest.unlink(missing_ok=True)
        raise GoldError(
            f"panel has {rows} rows for {hours} hours and {pickups:,} pickups + {unzoned:,} "
            f"unzoned for {total:,} silver trips"
        )
    return rows, hours, int(pickups), int(unzoned), zeros / rows


@dataclass
class GoldReport:
    built: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    partitions: list[GoldPartition] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        return (
            f"{len(self.built)} built, {len(self.skipped)} up to date, "
            f"{len(self.missing)} without silver data, {len(self.failed)} failed"
        )


def _inputs(state: SilverState, services: list[str], month: str) -> str:
    parts = [GOLD_VERSION, GRID_ZONES]
    for s in services:
        sp = state.partitions[partition_key(s, month)]
        parts.append(f"{s}:{sp.bronze_input}:{sp.cleaning}")
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def build_gold(
    silver_dir: Path,
    gold_dir: Path,
    services: Iterable[str],
    months: Iterable[str],
    cfg: LakehouseConfig,
    *,
    force: bool = False,
) -> GoldReport:
    """Build the demand panel for every month in scope that has silver data."""
    report = GoldReport()
    silver = SilverState(silver_dir / SILVER_STATE)
    state = GoldState(gold_dir / STATE_NAME)
    services = list(services)

    with connect(cfg) as con:
        try:
            for month in months:
                present = [
                    s
                    for s in services
                    if partition_key(s, month) in silver.partitions
                    and silver_path(silver_dir, s, month).exists()
                ]
                if not present:
                    report.missing.append(month)
                    continue
                inputs = _inputs(silver, present, month)
                dest = demand_path(gold_dir, month)
                prev = state.partitions.get(month)
                if not force and prev is not None and prev.inputs == inputs and dest.exists():
                    report.skipped.append(month)
                    report.partitions.append(prev)
                    continue
                files = [silver_path(silver_dir, s, month) for s in present]
                try:
                    rows, hours, pickups, unzoned, zero_rate = build_month(
                        con, files, month, present, dest, cfg
                    )
                except (GoldError, duckdb.Error) as exc:
                    log.warning("failed %s: %s", month, exc)
                    report.failed[month] = str(exc)
                    continue
                part = GoldPartition(
                    month=month,
                    services=present,
                    inputs=inputs,
                    rows=rows,
                    hours=hours,
                    pickups=pickups,
                    unzoned=unzoned,
                    zero_rate=zero_rate,
                    built_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                state.partitions[month] = part
                report.built.append(month)
                report.partitions.append(part)
        finally:
            state.save()
    report.partitions.sort(key=lambda p: p.month)
    return report


def read_panel(gold_dir: Path, month: str):
    """The month's panel as a pyarrow Table."""
    return pq.read_table(demand_path(gold_dir, month))
