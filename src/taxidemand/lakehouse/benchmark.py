"""DuckDB vs Polars on the gold layer's core workload.

Both engines compute the same zero-filled pickups panel — (hour, zone) → trip count over every
hour of a month and taxi zones 1..263 — straight from the silver Parquet files. Results are
compared row for row before any timing is reported, so a speed-up never hides a wrong answer.
Each engine gets one untimed warm-up run, DuckDB's connection is opened outside the timed region,
and the median and best of ``repeats`` timed runs are reported.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import duckdb

from taxidemand.config import LakehouseConfig
from taxidemand.lakehouse.bronze import month_bounds
from taxidemand.lakehouse.catalog import connect
from taxidemand.lakehouse.gold import GRID_ZONES, hour_grid_sql, silver_scan


def _month_range(month: str) -> tuple[datetime, datetime]:
    y, m = map(int, month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return datetime(y, m, 1), datetime(ny, nm, 1)


def duckdb_pickups(
    files: list[Path],
    month: str,
    cfg: LakehouseConfig,
    con: duckdb.DuckDBPyConnection | None = None,
):
    """The pickups panel computed by DuckDB, as a Polars DataFrame (hour, zone_id, pickups).

    Pass ``con`` to reuse a connection (the benchmark does, so it times the query, not setup).
    """
    sql = (
        f"WITH grid AS ({hour_grid_sql(month)}), "
        "p AS (SELECT pickup_hour AS hour, pu_location_id AS zone_id, count(*) AS pickups "
        f"FROM {silver_scan(files)} GROUP BY ALL) "
        "SELECT g.hour, CAST(g.zone_id AS INTEGER) AS zone_id, "
        "CAST(coalesce(p.pickups, 0) AS INTEGER) AS pickups "
        "FROM grid g LEFT JOIN p USING (hour, zone_id) ORDER BY g.hour, g.zone_id"
    )
    if con is not None:
        return con.sql(sql).pl()
    with connect(cfg) as own:
        return own.sql(sql).pl()


def polars_pickups(files: list[Path], month: str):
    """The same panel computed with Polars' lazy engine."""
    import polars as pl

    start, end = _month_range(month)
    hours = pl.datetime_range(start, end, "1h", closed="left", time_unit="us", eager=True)
    grid = pl.DataFrame({"hour": hours}).join(
        pl.DataFrame({"zone_id": pl.int_range(1, GRID_ZONES + 1, eager=True).cast(pl.Int32)}),
        how="cross",
    )
    counts = (
        pl.scan_parquet([str(f) for f in files])
        .select(
            pl.col("pickup_hour").alias("hour"),
            pl.col("pu_location_id").cast(pl.Int32).alias("zone_id"),
        )
        .group_by("hour", "zone_id")
        .agg(pl.len().cast(pl.Int32).alias("pickups"))
    )
    return (
        grid.lazy()
        .join(counts, on=["hour", "zone_id"], how="left")
        .with_columns(pl.col("pickups").fill_null(0))
        .sort("hour", "zone_id")
        .collect()
    )


@dataclass(frozen=True)
class EngineTiming:
    engine: str
    median_s: float
    best_s: float
    runs: int


@dataclass(frozen=True)
class BenchmarkResult:
    month: str
    files: int
    input_rows: int
    panel_rows: int
    results_match: bool
    timings: list[EngineTiming]

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"{self.month}: {self.input_rows:,} trips → {self.panel_rows:,} zone-hours "
            f"({'results identical' if self.results_match else 'RESULTS DIFFER'})"
        ]
        fastest = min(t.median_s for t in self.timings)
        for t in sorted(self.timings, key=lambda t: t.median_s):
            ratio = t.median_s / fastest if fastest else 1.0
            lines.append(
                f"  {t.engine:7} median {t.median_s * 1000:8.1f} ms  best {t.best_s * 1000:8.1f} ms"
                f"  ({ratio:.2f}x)"
            )
        return "\n".join(lines)


def _time(fn: Callable[[], object], repeats: int) -> tuple[object, list[float]]:
    result = fn()  # warm-up: file cache, lazy imports, thread pools
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return result, times


def run_benchmark(
    files: list[Path], month: str, cfg: LakehouseConfig, *, repeats: int = 5
) -> BenchmarkResult:
    try:
        import polars as pl  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError("the benchmark needs Polars: pip install 'taxidemand[bench]'") from exc
    if not files:
        raise ValueError(f"no silver files for {month}")
    month_bounds(month)  # validates the month string

    with connect(cfg) as con:
        duck, duck_times = _time(lambda: duckdb_pickups(files, month, cfg, con), repeats)
    polar, polar_times = _time(lambda: polars_pickups(files, month), repeats)
    match = duck.equals(polar)
    input_rows = int(duck["pickups"].sum())
    return BenchmarkResult(
        month=month,
        files=len(files),
        input_rows=input_rows,
        panel_rows=duck.height,
        results_match=match,
        timings=[
            EngineTiming("duckdb", statistics.median(duck_times), min(duck_times), repeats),
            EngineTiming("polars", statistics.median(polar_times), min(polar_times), repeats),
        ],
    )
