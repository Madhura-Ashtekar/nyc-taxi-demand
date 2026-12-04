"""Training frames: origin features expanded to (origin, horizon) rows with targets.

Each stored origin row is repeated once per forecast horizon ``h``; the target is the zone's
pickups at ``origin + h``. On top of the stored (observed) features each row gets:

* ``frame`` and ``static`` features — the horizon, the zone's borough and service zone;
* ``target`` features — seasonal lags at fixed offsets before the *target*; the registry refuses
  horizons longer than a feature's smallest offset, so these never read past the origin;
* ``calendar`` features of the target hour, which are known in advance;
* ``oracle`` features (realised weather at the target) only when explicitly requested.

Targets that fall on the spring-forward hour (an hour that did not exist) are dropped; the
fall-back hour is kept and flagged. With ``drop_warmup`` origins without the full history their
features need — the first ``lookback`` hours of the earliest panel month — are dropped too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from taxidemand.config import LakehouseConfig
from taxidemand.exogenous.calendar import clock_anomalies
from taxidemand.exogenous.weather import month_range
from taxidemand.features.registry import Feature, Registry, default_registry
from taxidemand.features.store import (
    FeatureError,
    StorePaths,
    in_list,
    months_covering,
    series_sql,
    ts,
)
from taxidemand.lakehouse.bronze import write_parquet
from taxidemand.lakehouse.catalog import DEMAND_DIR, connect, literal

KEYS = ("origin", "zone_id", "target_hour", "y")


def feature_columns(registry: Registry, include_oracle: bool = False) -> list[str]:
    """The model inputs a frame built with these options contains, in order."""
    return [f.name for f in registry if include_oracle or f.stage != "oracle"]


def earliest_panel_month(paths: StorePaths) -> str:
    months = sorted(
        p.parent.name.removeprefix("month=")
        for p in (paths.gold / DEMAND_DIR).glob("month=*/part-0.parquet")
    )
    if not months:
        raise FeatureError("no demand panel; run `taxidemand gold build` first")
    return months[0]


def _target_expr(f: Feature) -> str:
    cols = [f"s_{k}.pickups" for k in f.offsets]
    if len(cols) == 1:
        return cols[0]
    present = " + ".join(f"CAST({c} IS NOT NULL AS INTEGER)" for c in cols)
    total = " + ".join(f"coalesce({c}, 0)" for c in cols)
    # one missing week/day (a gap hour, a missing month) is tolerated
    return f"CASE WHEN {present} >= {len(cols) - 1} THEN ({total}) / ({present}) END"


def frame_sql(
    paths: StorePaths,
    months: Sequence[str],
    horizons: Sequence[int],
    tz: str,
    registry: Registry | None = None,
    *,
    include_oracle: bool = False,
    drop_warmup: bool = True,
) -> str:
    registry = registry or default_registry()
    horizons = sorted(set(horizons))
    registry.check_horizons(horizons)
    origins = [paths.origin(m) for m in months]
    absent = [m for m, p in zip(months, origins, strict=True) if not p.exists()]
    if absent:
        raise FeatureError(f"no stored features for {absent}; run `taxidemand features build`")

    start, end = month_range(months[0])[0], month_range(months[-1])[1]
    horizon_span = timedelta(hours=max(horizons))
    t_start, t_end = start + timedelta(hours=min(horizons)), end + horizon_span
    zone_series, weather_series = series_sql(
        paths, t_start - timedelta(hours=registry.target_lookback()), t_end, tz
    )
    targets = [paths.demand(m) for m in months_covering(t_start, t_end) if paths.demand(m).exists()]
    clock = clock_anomalies(t_start.date(), t_end.date(), tz)
    gaps = [h for h, c in zip(clock["hour"], clock["clock"], strict=True) if c == "dst_gap"]
    clock_rows = ", ".join(f"({ts(h)}, '{c}')" for h, c in clock.select("hour", "clock").rows())
    clock_cte = (
        f"SELECT * FROM (VALUES {clock_rows}) t(hour, clock)"
        if clock_rows
        else "SELECT CAST(NULL AS TIMESTAMP) AS hour, CAST(NULL AS VARCHAR) AS clock WHERE false"
    )

    selected = [f for f in registry if include_oracle or f.stage != "oracle"]
    exprs = []
    for f in selected:
        if f.stage in ("zone", "city", "weather", "derived"):
            exprs.append(f"fr.{f.name}")
        elif f.stage == "target":
            exprs.append(f"{_target_expr(f)} AS {f.name}")
        else:
            exprs.append(f"{f.expr} AS {f.name}")
    offsets = sorted({k for f in selected if f.stage == "target" for k in f.offsets})
    lag_joins = "".join(
        f" LEFT JOIN series s_{k} ON s_{k}.zone_id = fr.zone_id "
        f"AND s_{k}.hour = fr.target_hour - INTERVAL {k} HOUR"
        for k in offsets
    )
    oracle_join = (
        " LEFT JOIN wxs wt ON wt.hour = fr.target_hour"
        if any(f.stage == "oracle" for f in selected)
        else ""
    )
    where = [f"NOT ({in_list('fr.target_hour', gaps)})"]
    if drop_warmup:
        earliest = month_range(earliest_panel_month(paths))[0]
        where.append(f"fr.hour >= {ts(earliest + timedelta(hours=registry.store_lookback()))}")
        where.append(
            f"fr.target_hour >= {ts(earliest + timedelta(hours=registry.target_lookback()))}"
        )
    origin_files = "[" + ", ".join(literal(p) for p in origins) + "]"
    target_files = "[" + ", ".join(literal(p) for p in targets) + "]"
    hz = ", ".join(str(h) for h in horizons)
    return (
        f"WITH f AS (SELECT * FROM read_parquet({origin_files})), "
        f"fr AS (SELECT f.*, h.horizon, f.hour + h.horizon * INTERVAL 1 HOUR AS target_hour "
        f"FROM f CROSS JOIN (SELECT unnest([{hz}]) AS horizon) h), "
        f"series AS ({zone_series}), "
        f"wxs AS ({weather_series}), "
        f"tgt AS (SELECT hour, zone_id, pickups FROM read_parquet({target_files})), "
        f"cal AS (SELECT * FROM read_parquet({literal(paths.calendar)})), "
        f"clock AS ({clock_cte}), "
        f"zones AS (SELECT * FROM read_parquet({literal(paths.zones)})) "
        f"SELECT fr.hour AS origin, fr.zone_id, fr.target_hour, tgt.pickups AS y, "
        + ", ".join(exprs)
        + " FROM fr JOIN tgt ON tgt.hour = fr.target_hour AND tgt.zone_id = fr.zone_id"
        " LEFT JOIN cal ON cal.day = CAST(fr.target_hour AS DATE)"
        " LEFT JOIN zones z ON z.location_id = fr.zone_id"
        + lag_joins
        + oracle_join
        + " WHERE "
        + " AND ".join(where)
        + " ORDER BY origin, fr.horizon, fr.zone_id"
    )


@dataclass(frozen=True)
class FrameSummary:
    path: Path
    rows: int
    origins: int
    zones: int
    horizons: list[int]
    features: list[str]
    first_origin: datetime | None
    last_origin: datetime | None
    null_rates: dict[str, float]


def check_calendar(paths: StorePaths, cfg: LakehouseConfig, first: datetime, last: datetime):
    if not paths.calendar.exists():
        raise FeatureError("no holiday calendar; run `taxidemand exogenous calendar`")
    if not paths.zones.exists():
        raise FeatureError("no zone lookup; run `taxidemand bronze build`")
    with connect(cfg) as con:
        lo, hi = con.sql(
            f"SELECT min(day), max(day) FROM read_parquet({literal(paths.calendar)})"
        ).fetchall()[0]
    if lo is None or lo > first.date() or hi < last.date():
        raise FeatureError(
            f"the holiday calendar covers {lo} → {hi} but targets run {first:%Y-%m-%d} → "
            f"{last:%Y-%m-%d}; rebuild it with `taxidemand exogenous calendar`"
        )


def build_frame(
    paths: StorePaths,
    months: Sequence[str],
    horizons: Sequence[int],
    cfg: LakehouseConfig,
    tz: str,
    dest: Path,
    registry: Registry | None = None,
    *,
    include_oracle: bool = False,
    drop_warmup: bool = True,
) -> FrameSummary:
    """Write the training frame for origins in ``months`` to ``dest`` (Parquet)."""
    registry = registry or default_registry()
    start, end = month_range(months[0])[0], month_range(months[-1])[1]
    check_calendar(paths, cfg, start, end + timedelta(hours=max(horizons)))
    sql = frame_sql(
        paths,
        months,
        horizons,
        tz,
        registry,
        include_oracle=include_oracle,
        drop_warmup=drop_warmup,
    )
    names = feature_columns(registry, include_oracle)
    with connect(cfg) as con:
        write_parquet(con, sql, dest, cfg)
        src = f"read_parquet({literal(dest)})"
        rows, origins, zones, first, last = con.sql(
            f"SELECT count(*), count(DISTINCT origin), count(DISTINCT zone_id), min(origin), "
            f"max(origin) FROM {src}"
        ).fetchall()[0]
        rates = con.sql(
            "SELECT "
            + ", ".join(f"avg(CAST({n} IS NULL AS INTEGER))" for n in names)
            + f" FROM {src}"
        ).fetchall()[0]
    return FrameSummary(
        path=dest,
        rows=int(rows),
        origins=int(origins),
        zones=int(zones),
        horizons=sorted(set(horizons)),
        features=names,
        first_origin=first,
        last_origin=last,
        null_rates={n: round(float(r or 0.0), 6) for n, r in zip(names, rates, strict=True)},
    )
