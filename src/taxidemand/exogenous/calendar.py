"""Holiday calendar and the naive local clock's daylight-saving anomalies.

Two tables, both keyed on the naive local (New York) clock that the TLC data and the demand
panel use:

* a **daily calendar** — weekday, weekend, public holiday (US federal + New York State, with
  observed days marked), holiday eves, bridge days and the distance in days to the previous and
  next holiday;
* the **clock anomalies** — the spring-forward hour that does not exist on the local clock
  (``dst_gap``) and the fall-back hour that happens twice (``dst_overlap``). The panel keeps both
  hours, so features and models need to know which hours are unusual by construction.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

OBSERVED_SUFFIX = "(observed)"
# How far around the requested period holidays are looked up, so the distance to the nearest
# holiday is right at the edges. Distances beyond this are capped at it.
PAD_DAYS = 60

CALENDAR_SCHEMA = {
    "day": pl.Date,
    "weekday": pl.Int8,  # 1 = Monday … 7 = Sunday
    "is_weekend": pl.Boolean,
    "holiday": pl.String,
    "is_holiday": pl.Boolean,
    "is_observed": pl.Boolean,
    "is_holiday_eve": pl.Boolean,
    "is_bridge_day": pl.Boolean,
    "is_business_day": pl.Boolean,
    "days_since_holiday": pl.Int16,
    "days_to_holiday": pl.Int16,
}


def holiday_map(start: date, end: date, country: str = "US", subdiv: str | None = "NY") -> dict:
    """Public holidays between ``start`` and ``end`` inclusive as ``{date: name}``."""
    import holidays

    cal = holidays.country_holidays(country, subdiv=subdiv, years=range(start.year, end.year + 1))
    return {d: name for d, name in sorted(cal.items()) if start <= d <= end}


def build_calendar(
    start: date, end: date, country: str = "US", subdiv: str | None = "NY"
) -> pl.DataFrame:
    """One row per day from ``start`` to ``end`` inclusive (see module docstring)."""
    if end < start:
        raise ValueError("end must not be before start")
    pad = timedelta(days=PAD_DAYS)
    hols = holiday_map(start - pad, end + pad, country, subdiv)
    hol_days = sorted(hols)

    rows = []
    d = start
    while d <= end:
        prev_d, next_d = d - timedelta(days=1), d + timedelta(days=1)
        weekend = d.isoweekday() >= 6
        holiday = d in hols
        # A working day squeezed between a holiday and a weekend (e.g. the Friday after a
        # Thursday 4 July) — demand on these behaves more like a day off than a weekday.
        bridge = (not weekend and not holiday) and (
            (prev_d in hols and next_d.isoweekday() >= 6)
            or (prev_d.isoweekday() >= 6 and next_d in hols)
        )
        since = [(d - h).days for h in hol_days if h <= d]
        until = [(h - d).days for h in hol_days if h >= d]
        rows.append(
            {
                "day": d,
                "weekday": d.isoweekday(),
                "is_weekend": weekend,
                "holiday": hols.get(d),
                "is_holiday": holiday,
                "is_observed": holiday and hols[d].endswith(OBSERVED_SUFFIX),
                "is_holiday_eve": not holiday and next_d in hols,
                "is_bridge_day": bridge,
                "is_business_day": not weekend and not holiday,
                "days_since_holiday": min(since[-1], PAD_DAYS) if since else PAD_DAYS,
                "days_to_holiday": min(until[0], PAD_DAYS) if until else PAD_DAYS,
            }
        )
        d = next_d
    return pl.DataFrame(rows, schema=CALENDAR_SCHEMA)


CLOCK_SCHEMA = {"hour": pl.Datetime("us"), "clock": pl.String, "utc_hours": pl.Int8}


def clock_anomalies(start: date, end: date, tz: str = "America/New_York") -> pl.DataFrame:
    """Naive local hours in ``[start, end]`` that are skipped or repeated by daylight saving.

    ``utc_hours`` is how many real (UTC) hours map onto the naive local hour: 0 for the
    spring-forward gap, 2 for the fall-back overlap.
    """
    zone = ZoneInfo(tz)
    first = datetime.combine(start, datetime.min.time())
    last = datetime.combine(end + timedelta(days=1), datetime.min.time())
    counts: dict[datetime, int] = {}
    # Walk real time in UTC a day beyond either end and count where each hour lands locally.
    t = (first - timedelta(days=1)).replace(tzinfo=zone).astimezone(UTC)
    stop = (last + timedelta(days=1)).replace(tzinfo=zone).astimezone(UTC)
    while t < stop:
        local = t.astimezone(zone).replace(tzinfo=None)
        counts[local] = counts.get(local, 0) + 1
        t += timedelta(hours=1)
    rows = []
    h = first
    while h < last:
        n = counts.get(h, 0)
        if n != 1:
            rows.append(
                {"hour": h, "clock": "dst_gap" if n == 0 else "dst_overlap", "utc_hours": n}
            )
        h += timedelta(hours=1)
    return pl.DataFrame(rows, schema=CLOCK_SCHEMA)


CALENDAR_DIR = "calendar"


def write_calendar(
    out_dir: Path,
    start: date,
    end: date,
    country: str = "US",
    subdiv: str | None = "NY",
    tz: str = "America/New_York",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Write ``calendar.parquet`` (daily) and ``clock.parquet`` under ``out_dir/calendar``."""
    cal = build_calendar(start, end, country, subdiv)
    clock = clock_anomalies(start, end, tz)
    target = out_dir / CALENDAR_DIR
    target.mkdir(parents=True, exist_ok=True)
    for df, name in ((cal, "calendar.parquet"), (clock, "clock.parquet")):
        tmp = target / (name + ".tmp")
        df.write_parquet(tmp)
        tmp.replace(target / name)
    return cal, clock
