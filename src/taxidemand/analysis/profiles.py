"""Exploratory statistics over the lakehouse: temporal, holiday, spatial and service-mix profiles.

Query functions take a DuckDB connection with the catalog views registered
(:func:`taxidemand.lakehouse.register_views`) and a list of ``YYYY-MM`` months, and return Polars
DataFrames. The pure functions below them (seasonality, holiday effects, concentration) take
those frames, so they can be tested on hand-built data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import date

import duckdb
import polars as pl

from taxidemand.lakehouse.gold import SERVICES

DOW = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _in(months: Sequence[str]) -> str:
    if not months:
        raise ValueError("at least one month is required")
    return "month IN (" + ", ".join(f"'{m}'" for m in months) + ")"


def included_services(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> list[str]:
    """Services with data in the demand panel for ``months`` (per-service columns not NULL)."""
    cols = ", ".join(f"count(pickups_{s})" for s in SERVICES)
    counts = con.execute(f"SELECT {cols} FROM demand WHERE {_in(months)}").fetchall()[0]
    return [s for s, n in zip(SERVICES, counts, strict=True) if n]


# --- temporal ----------------------------------------------------------------------------


def city_hourly(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """City-wide pickups per hour (total and per service)."""
    per_service = ", ".join(f"CAST(sum(pickups_{s}) AS BIGINT) AS {s}" for s in SERVICES)
    return con.sql(
        f"SELECT hour, CAST(sum(pickups) AS BIGINT) AS pickups, {per_service} FROM demand "
        f"WHERE {_in(months)} GROUP BY hour ORDER BY hour"
    ).pl()


def hour_of_week_profile(hourly: pl.DataFrame) -> pl.DataFrame:
    """Mean city pickups for each (weekday, hour); weekday 1 = Monday."""
    return (
        hourly.with_columns(
            pl.col("hour").dt.weekday().alias("dow"), pl.col("hour").dt.hour().alias("hod")
        )
        .group_by("dow", "hod")
        .agg(pl.col("pickups").mean().alias("mean_pickups"), pl.len().alias("n"))
        .sort("dow", "hod")
    )


def autocorrelation(values: Sequence[float], lag: int) -> float | None:
    """Pearson correlation of a series with itself ``lag`` steps earlier."""
    if lag <= 0 or lag >= len(values) - 1:
        return None
    s = pl.Series(values, dtype=pl.Float64)
    a, b = s[lag:], s[:-lag]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(pl.DataFrame({"a": a, "b": b}).select(pl.corr("a", "b")).item())


def seasonality_strength(hourly: pl.DataFrame) -> dict[str, float | None]:
    """How much of the hourly variation a fixed weekly pattern explains.

    ``r2_hour_of_week`` is 1 - SSE/SST when every hour is predicted by the mean of its
    (weekday, hour) slot; ``acf_*`` are autocorrelations at 1 hour, 1 day and 1 week.
    """
    fitted = hourly.with_columns(
        pl.col("hour").dt.weekday().alias("dow"), pl.col("hour").dt.hour().alias("hod")
    ).with_columns(pl.col("pickups").mean().over("dow", "hod").alias("fit"))
    y = fitted["pickups"].cast(pl.Float64)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float(((y - fitted["fit"]) ** 2).sum())
    values = y.to_list()
    return {
        "r2_hour_of_week": (1 - sse / sst) if sst else None,
        "acf_1h": autocorrelation(values, 1),
        "acf_24h": autocorrelation(values, 24),
        "acf_168h": autocorrelation(values, 168),
    }


def zone_seasonality(
    con: duckdb.DuckDBPyConnection, months: Sequence[str], min_pickups: int = 1000
) -> pl.DataFrame:
    """Per-zone R² of the hour-of-week fit, for zones with at least ``min_pickups``."""
    return con.sql(
        "WITH d AS (SELECT zone_id, pickups, "
        "avg(pickups) OVER (PARTITION BY zone_id, isodow(hour), hour(hour)) AS fit, "
        "avg(pickups) OVER (PARTITION BY zone_id) AS zmean "
        f"FROM demand WHERE {_in(months)}) "
        "SELECT zone_id, CAST(sum(pickups) AS BIGINT) AS pickups, "
        "1 - sum((pickups - fit) ^ 2) / nullif(sum((pickups - zmean) ^ 2), 0) AS r2 "
        f"FROM d GROUP BY zone_id HAVING sum(pickups) >= {int(min_pickups)} ORDER BY zone_id"
    ).pl()


def daily_by_service(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Trips per calendar day and service (from silver, so days are pickup dates)."""
    return con.sql(
        "SELECT CAST(pickup_at AS DATE) AS day, service, count(*) AS trips "
        f"FROM silver_trips WHERE {_in(months)} GROUP BY ALL ORDER BY day, service"
    ).pl()


# --- holidays ----------------------------------------------------------------------------


def holidays_in(days: Iterable[date], country: str = "US", subdiv: str | None = "NY") -> dict:
    """Public holidays falling on any of ``days`` as ``{date: name}``."""
    import holidays as hol

    days = sorted(set(days))
    if not days:
        return {}
    cal = hol.country_holidays(country, subdiv=subdiv, years=range(days[0].year, days[-1].year + 1))
    return {d: cal[d] for d in days if d in cal}


def holiday_effects(daily: pl.DataFrame, calendar: dict[date, str]) -> pl.DataFrame:
    """Demand on each holiday against the median of the same weekday on non-holidays.

    ``daily`` has columns ``day`` and ``trips`` (one row per day). The baseline needs at least
    two comparable days; otherwise it and the change are NULL.
    """
    base = daily.filter(~pl.col("day").is_in(list(calendar))).with_columns(
        pl.col("day").dt.weekday().alias("dow")
    )
    rows = []
    for day, name in sorted(calendar.items()):
        match = daily.filter(pl.col("day") == day)
        if match.is_empty():
            continue
        trips = int(match["trips"][0])
        same = base.filter(pl.col("dow") == day.isoweekday())["trips"]
        baseline = float(same.median()) if same.len() >= 2 else None
        change = (trips / baseline - 1) if baseline else None
        rows.append(
            {
                "day": day,
                "name": name,
                "weekday": DOW[day.weekday()],
                "trips": trips,
                "baseline": baseline,
                "change": change,
            }
        )
    schema = {
        "day": pl.Date,
        "name": pl.String,
        "weekday": pl.String,
        "trips": pl.Int64,
        "baseline": pl.Float64,
        "change": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


# --- spatial -----------------------------------------------------------------------------


def zone_totals(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Pickups per taxi zone with borough and name, busiest first."""
    return con.sql(
        "SELECT d.zone_id, z.borough, z.zone, CAST(sum(d.pickups) AS BIGINT) AS pickups, "
        "sum(d.pickups) / sum(sum(d.pickups)) OVER () AS share "
        "FROM demand d LEFT JOIN zones z ON z.location_id = d.zone_id "
        f"WHERE {_in(months)} GROUP BY ALL ORDER BY pickups DESC, d.zone_id"
    ).pl()


def concentration(totals: pl.DataFrame) -> dict[str, float | int]:
    """Gini coefficient, top-10 share and how many zones hold half of all pickups."""
    x = totals["pickups"].cast(pl.Float64).sort().to_list()
    n, total = len(x), sum(x)
    if n == 0 or total == 0:
        return {"gini": 0.0, "top10_share": 0.0, "zones_for_half": 0, "zones_without_pickups": n}
    # Gini from the sorted values: G = (2 Σ i·x_i) / (n Σ x) - (n + 1) / n
    weighted = sum((i + 1) * v for i, v in enumerate(x))
    gini = 2 * weighted / (n * total) - (n + 1) / n
    desc = x[::-1]
    cum, zones_for_half = 0.0, 0
    for v in desc:
        cum += v
        zones_for_half += 1
        if cum >= total / 2:
            break
    return {
        "gini": gini,
        "top10_share": sum(desc[:10]) / total,
        "zones_for_half": zones_for_half,
        "zones_without_pickups": sum(1 for v in x if v == 0),
    }


def lorenz_curve(totals: pl.DataFrame) -> pl.DataFrame:
    """Cumulative share of pickups against cumulative share of zones (least busy first)."""
    x = totals["pickups"].cast(pl.Float64).sort()
    n, total = x.len(), x.sum()
    return pl.DataFrame(
        {
            "zone_share": [0.0] + [(i + 1) / n for i in range(n)],
            "pickup_share": [0.0] + (x.cum_sum() / total if total else x * 0).to_list(),
        }
    )


# --- service mix -------------------------------------------------------------------------


def service_mix_by_hour(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Each service's share of pickups by hour of day (services with data only)."""
    services = included_services(con, months)
    sums = ", ".join(f"CAST(sum(pickups_{s}) AS BIGINT) AS {s}" for s in services)
    wide = con.sql(
        f"SELECT hour(hour) AS hod, {sums} FROM demand WHERE {_in(months)} GROUP BY hod "
        "ORDER BY hod"
    ).pl()
    return _shares(wide, "hod", services)


def service_mix_by_borough(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Each service's share of pickups per borough (EWR folded into 'EWR')."""
    services = included_services(con, months)
    sums = ", ".join(f"CAST(sum(d.pickups_{s}) AS BIGINT) AS {s}" for s in services)
    wide = con.sql(
        f"SELECT z.borough, {sums} FROM demand d JOIN zones z ON z.location_id = d.zone_id "
        f"WHERE {_in(months)} GROUP BY z.borough ORDER BY z.borough"
    ).pl()
    return _shares(wide, "borough", services)


def _shares(wide: pl.DataFrame, key: str, services: list[str]) -> pl.DataFrame:
    long = wide.unpivot(index=key, on=services, variable_name="service", value_name="trips")
    return long.with_columns(
        (pl.col("trips") / pl.col("trips").sum().over(key)).fill_nan(None).alias("share")
    ).sort(key, pl.col("service").replace_strict(services, list(range(len(services)))))


def service_coverage(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Share of zone-hours in which each service had at least one pickup."""
    services = included_services(con, months)
    cols = ", ".join(f"avg(CAST(pickups_{s} > 0 AS DOUBLE)) AS {s}" for s in services)
    row = con.execute(f"SELECT {cols} FROM demand WHERE {_in(months)}").fetchall()[0]
    return pl.DataFrame({"service": services, "active_share": list(row)})


def service_totals(con: duckdb.DuckDBPyConnection, months: Sequence[str]) -> pl.DataFrame:
    """Trips per service across ``months`` with their share, in contract order."""
    services = included_services(con, months)
    sums = ", ".join(f"CAST(sum(pickups_{s}) AS BIGINT)" for s in services)
    row = con.execute(f"SELECT {sums} FROM demand WHERE {_in(months)}").fetchall()[0]
    total = sum(row)
    return pl.DataFrame(
        {
            "service": services,
            "trips": [int(v) for v in row],
            "share": [v / total if total else math.nan for v in row],
        }
    )


SERVICE_LABELS = {
    "yellow": "Yellow taxi",
    "green": "Green taxi",
    "fhvhv": "Uber / Lyft (HVFHV)",
    "fhv": "Other for-hire",
}
