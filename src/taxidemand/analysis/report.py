"""Assemble the exploratory-analysis report: figures, tables and data-derived findings.

Every number in the generated Markdown is computed from the lakehouse at build time, so the
report can be regenerated for any period without editing prose.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from taxidemand.analysis import figures, profiles
from taxidemand.analysis.profiles import DOW, SERVICE_LABELS
from taxidemand.lakehouse.gold import GRID_ZONES

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def period_label(months: list[str]) -> str:
    def one(m: str) -> str:
        y, mo = m.split("-")
        return f"{MONTH_NAMES[int(mo) - 1]} {y}"

    return one(months[0]) if len(months) == 1 else f"{one(months[0])} – {one(months[-1])}"


def period_slug(months: list[str]) -> str:
    return months[0] if len(months) == 1 else f"{months[0]}_{months[-1]}"


@dataclass
class Findings:
    period: str
    months: list[str]
    services: list[str]
    hours: int
    pickups: int
    zero_share: float
    service_totals: list[dict[str, Any]]
    seasonality: dict[str, float | None]
    peak: dict[str, Any]
    trough: dict[str, Any]
    zone_r2_median: float | None
    zones_r2_counted: int
    holidays: list[dict[str, Any]]
    concentration: dict[str, float | int]
    top_zones: list[dict[str, Any]]
    mix_by_borough: list[dict[str, Any]]
    coverage: list[dict[str, Any]]
    figures: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        def default(o: object) -> str:
            if isinstance(o, date | datetime):
                return o.isoformat()
            raise TypeError(type(o))

        return json.dumps(asdict(self), indent=2, default=default) + "\n"


def _pct(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else f"{x:.{digits}%}"


def _signed_pct(x: float | None) -> str:
    return "–" if x is None else f"{x:+.0%}"


def _num(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _slot(row: dict[str, Any]) -> str:
    return f"{DOW[row['dow'] - 1]} {row['hod']:02d}:00"


def compute(con: duckdb.DuckDBPyConnection, months: list[str]) -> tuple[Findings, dict]:
    """All statistics for the report, plus the frames the figures are drawn from."""
    services = profiles.included_services(con, months)
    if not services:
        raise ValueError(f"no demand data for {months}; run `taxidemand gold build` first")
    hourly = profiles.city_hourly(con, months)
    week = profiles.hour_of_week_profile(hourly)
    ranked = week.sort("mean_pickups", descending=True)
    zone_r2 = profiles.zone_seasonality(con, months)
    daily = profiles.daily_by_service(con, months)
    daily_total = daily.group_by("day").agg(pl.col("trips").sum()).sort("day")
    calendar = profiles.holidays_in(daily_total["day"].to_list())
    effects = profiles.holiday_effects(daily_total, calendar)
    totals = profiles.zone_totals(con, months)
    zero_share, pickups = con.execute(
        "SELECT avg(CAST(pickups = 0 AS DOUBLE)), sum(pickups) FROM demand "
        f"WHERE month IN ({', '.join(repr(m) for m in months)})"
    ).fetchall()[0]
    mix_hour = profiles.service_mix_by_hour(con, months)
    mix_borough = profiles.service_mix_by_borough(con, months)

    findings = Findings(
        period=period_label(months),
        months=months,
        services=services,
        hours=hourly.height,
        pickups=int(pickups),
        zero_share=float(zero_share),
        service_totals=profiles.service_totals(con, months).to_dicts(),
        seasonality=profiles.seasonality_strength(hourly),
        peak=ranked.row(0, named=True),
        trough=ranked.row(-1, named=True),
        zone_r2_median=zone_r2["r2"].median() if zone_r2.height else None,
        zones_r2_counted=zone_r2.height,
        holidays=effects.to_dicts(),
        concentration=profiles.concentration(totals),
        top_zones=totals.head(10).to_dicts(),
        mix_by_borough=mix_borough.to_dicts(),
        coverage=profiles.service_coverage(con, months).to_dicts(),
    )
    frames = {
        "week": week,
        "daily": daily,
        "calendar": calendar,
        "totals": totals,
        "mix_hour": mix_hour,
    }
    return findings, frames


def draw(findings: Findings, frames: dict, out_dir: Path, shapefile: Path | None) -> dict[str, str]:
    period = findings.period
    made = {
        "weekly": figures.hour_of_week_heatmap(
            frames["week"], out_dir / "weekly-rhythm.png", f"Average pickups per hour — {period}"
        ),
        "daily": figures.daily_trips(
            frames["daily"],
            findings.services,
            frames["calendar"],
            out_dir / "daily-trips.png",
            f"Trips per day by service — {period}",
        ),
        "mix": figures.service_mix_by_hour(
            frames["mix_hour"],
            out_dir / "service-mix-by-hour.png",
            "Share of pickups by hour of day",
        ),
        "lorenz": figures.lorenz(
            profiles.lorenz_curve(frames["totals"]),
            findings.concentration["gini"],
            findings.concentration["zones_for_half"],
            out_dir / "zone-concentration.png",
            "Demand concentration across zones",
        ),
    }
    if shapefile is not None and shapefile.exists():
        made["map"] = figures.zone_choropleth(
            frames["totals"],
            shapefile,
            out_dir / "pickups-by-zone.png",
            f"Pickups by taxi zone — {period}",
        )
    return {k: v.name for k, v in made.items()}


def to_markdown(f: Findings) -> str:
    s = f.seasonality
    c = f.concentration
    labels = ", ".join(SERVICE_LABELS[x] for x in f.services)
    lines = [
        f"# Exploratory analysis — {f.period}",
        "",
        f"Generated by `taxidemand eda report` from the gold demand panel and silver trips: "
        f"**{f.pickups:,} pickups** ({labels}) across {GRID_ZONES} taxi zones × {f.hours:,} hours.",
        "",
        "| service | trips | share |",
        "|---|---:|---:|",
    ]
    for row in f.service_totals:
        lines.append(
            f"| {SERVICE_LABELS[row['service']]} | {row['trips']:,} | {_pct(row['share'])} |"
        )

    lines += [
        "",
        "## When: "
        + ("a strong weekly rhythm" if (s["r2_hour_of_week"] or 0) >= 0.6 else "the weekly rhythm"),
        "",
        "![Average pickups per hour of week](weekly-rhythm.png)",
        "",
        f"- The busiest hour of the week is **{_slot(f.peak)}** with "
        f"{f.peak['mean_pickups']:,.0f} pickups per hour on average; the quietest is "
        f"**{_slot(f.trough)}** with {f.trough['mean_pickups']:,.0f} "
        f"({f.peak['mean_pickups'] / max(f.trough['mean_pickups'], 1):.1f}× apart).",
        f"- A fixed hour-of-week profile alone explains **{_pct(s['r2_hour_of_week'])}** of the "
        "variation in city-wide hourly pickups.",
        f"- Autocorrelation: {_num(s['acf_1h'])} at 1 hour, {_num(s['acf_24h'])} at 1 day, "
        f"{_num(s['acf_168h'])} at 1 week.",
    ]
    if f.zone_r2_median is not None:
        gap = (s["r2_hour_of_week"] or 0) - f.zone_r2_median
        verdict = (
            "individual zones are much noisier than the city total."
            if gap > 0.1
            else "most zones follow the city's weekly shape closely, differing mainly in scale."
        )
        lines.append(
            f"- Per zone the same profile explains a median **{_pct(f.zone_r2_median)}** "
            f"(over the {f.zones_r2_counted} zones with at least 1,000 pickups): {verdict}"
        )

    lines += [
        "",
        "## Day to day: holidays",
        "",
        "![Trips per day by service](daily-trips.png)",
        "",
    ]
    if f.holidays:
        lines += [
            "Each holiday is compared with the median of the same weekday on non-holidays "
            "in the period.",
            "",
            "| date | holiday | trips | same-weekday median | change |",
            "|---|---|---:|---:|---:|",
        ]
        for h in f.holidays:
            base = "–" if h["baseline"] is None else f"{h['baseline']:,.0f}"
            lines.append(
                f"| {h['weekday']} {h['day']} | {h['name']} | {h['trips']:,} | {base} "
                f"| {_signed_pct(h['change'])} |"
            )
    else:
        lines.append("No public holidays fall in this period.")

    lines += [
        "",
        "## Where: "
        + ("demand is highly concentrated" if c["gini"] >= 0.5 else "demand across zones"),
        "",
    ]
    if "map" in f.figures:
        lines += ["![Pickups by taxi zone](pickups-by-zone.png)", ""]
    lines += [
        "![Demand concentration across zones](zone-concentration.png)",
        "",
        f"- Gini coefficient across zones: **{c['gini']:.2f}**. The busiest 10 zones take "
        f"{_pct(c['top10_share'])} of pickups and half of all pickups happen in just "
        f"**{c['zones_for_half']} of {GRID_ZONES}** zones.",
        f"- {_pct(f.zero_share)} of zone-hours have no pickups at all"
        + (
            f"; {c['zones_without_pickups']} zones had none in the whole period."
            if c["zones_without_pickups"]
            else "."
        ),
        "",
        "| # | zone | borough | pickups | share |",
        "|---:|---|---|---:|---:|",
    ]
    for i, z in enumerate(f.top_zones, start=1):
        lines.append(
            f"| {i} | {z['zone']} | {z['borough']} | {z['pickups']:,} | {_pct(z['share'])} |"
        )

    if len(f.services) > 1:
        lines += [
            "",
            "## Who: the service mix",
            "",
            "![Share of pickups by hour of day](service-mix-by-hour.png)",
            "",
            "| borough | " + " | ".join(SERVICE_LABELS[x] for x in f.services) + " |",
            "|---|" + "---:|" * len(f.services),
        ]
        boroughs = sorted({r["borough"] for r in f.mix_by_borough})
        for b in boroughs:
            shares = {r["service"]: r["share"] for r in f.mix_by_borough if r["borough"] == b}
            lines.append(f"| {b} | " + " | ".join(_pct(shares.get(x)) for x in f.services) + " |")
        lines += [
            "",
            "Share of zone-hours with at least one pickup: "
            + ", ".join(
                f"{SERVICE_LABELS[r['service']]} {_pct(r['active_share'])}" for r in f.coverage
            )
            + ".",
        ]

    lines += ["", "## What this means for modelling", ""]
    if (s["r2_hour_of_week"] or 0) >= 0.5:
        lines.append(
            f"- Weekly seasonality dominates (R² {_num(s['r2_hour_of_week'])}), so seasonal-naive "
            "forecasts (same hour last week) are the baseline to beat, and hour-of-week plus "
            "24 h / 168 h lags are the first features."
        )
    if any(h["change"] is not None and abs(h["change"]) >= 0.1 for h in f.holidays):
        lines.append(
            "- Holidays can move daily demand by more than 10%, so the feature layer needs a "
            "holiday calendar rather than relying on weekday alone."
        )
    lines.append(
        f"- Zone volumes are very uneven (Gini {c['gini']:.2f}) and "
        f"{_pct(f.zero_share)} of zone-hours are zero: errors should be scale-free (WAPE, MASE) "
        "and models should handle counts and zeros rather than assume Gaussian noise."
    )
    if f.zone_r2_median is not None:
        lines.append(
            "- Zones share the weekly shape but differ in volume by orders of magnitude, which "
            "favours one global model trained across all zones (with zone-level features and "
            "scaling) over 263 separate models."
        )
    return "\n".join(lines) + "\n"


def build_report(
    con: duckdb.DuckDBPyConnection,
    months: list[str],
    out_dir: Path,
    shapefile: Path | None = None,
) -> Findings:
    """Compute findings, draw figures and write ``README.md`` + ``findings.json`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    findings, frames = compute(con, months)
    findings.figures = draw(findings, frames, out_dir, shapefile)
    (out_dir / "README.md").write_text(to_markdown(findings))
    (out_dir / "findings.json").write_text(findings.to_json())
    return findings
