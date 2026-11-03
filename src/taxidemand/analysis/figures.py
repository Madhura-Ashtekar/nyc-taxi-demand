"""Static figures for the EDA report (PNG via matplotlib's Agg backend).

Colors follow one validated palette: services keep a fixed color wherever they appear (yellow
taxi = yellow, green taxi = green, Uber/Lyft = blue — checked for color-vision deficiency as a
set), magnitudes use a single-hue blue ramp, and identity is never carried by color alone
(direct labels or a legend, plus the tables in the report). Series with very different scales
get their own panels rather than a second y-axis.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from taxidemand.analysis.profiles import DOW, SERVICE_LABELS  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NO_DATA = "#f0efec"

SERVICE_COLORS = {
    "yellow": "#eda100",
    "green": "#008300",
    "fhvhv": "#2a78d6",
    "fhv": "#6250d6",
}
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)

DPI = 150


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _thousands(x: float, _pos: int) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        k = x / 1e3
        return f"{k:.0f}k" if k == int(k) else f"{k:.1f}k"
    return f"{x:.0f}"


def hour_of_week_heatmap(profile: pl.DataFrame, path: Path, title: str) -> Path:
    """Mean city pickups by weekday × hour of day."""
    _style()
    grid = [[None] * 24 for _ in range(7)]
    for row in profile.iter_rows(named=True):
        grid[row["dow"] - 1][row["hod"]] = row["mean_pickups"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(
        [[float("nan") if v is None else v for v in r] for r in grid],
        cmap=BLUES,
        aspect="auto",
        interpolation="nearest",
    )
    ax.grid(False)
    ax.set_yticks(range(7), DOW)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03, format=FuncFormatter(_thousands))
    bar.outline.set_visible(False)
    bar.set_label("mean pickups per hour, all zones", color=INK_2)
    ax.set_title(title)
    return _save(fig, path)


def daily_trips(
    daily: pl.DataFrame, services: Sequence[str], holidays: dict[date, str], path: Path, title: str
) -> Path:
    """Trips per day, one panel per service (own y-scale), holidays marked."""
    _style()
    fig, axes = plt.subplots(
        len(services), 1, figsize=(9, 1.9 * len(services) + 0.4), sharex=True, squeeze=False
    )
    for ax, service in zip(axes[:, 0], services, strict=True):
        d = daily.filter(pl.col("service") == service).sort("day")
        ax.plot(d["day"], d["trips"], color=SERVICE_COLORS[service], linewidth=1.5)
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_ylim(bottom=0)
        ax.text(
            0.0,
            1.02,
            SERVICE_LABELS[service],
            transform=ax.transAxes,
            color=INK,
            fontsize=9,
            fontweight="bold",
            va="bottom",
        )
        for day in holidays:
            ax.axvline(day, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    # Holiday names sit at the foot of the first panel, below the data (y starts at zero).
    top = axes[0, 0]
    for day, name in holidays.items():
        top.annotate(
            name,
            (day, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            color=INK_2,
            va="bottom",
        )
    bottom = axes[-1, 0]
    bottom.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %-d"))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def zone_choropleth(totals: pl.DataFrame, shapefile: Path, path: Path, title: str) -> Path:
    """Pickups per taxi zone on the zone map (log color scale)."""
    import geopandas as gpd

    _style()
    zones = gpd.read_file(shapefile)
    id_col = next(c for c in zones.columns if c.lower() == "locationid")
    zones = zones.dissolve(by=id_col, as_index=False)  # a few zones span several polygons
    counts = dict(zip(totals["zone_id"].to_list(), totals["pickups"].to_list(), strict=True))
    zones["pickups"] = [counts.get(int(z), 0) for z in zones[id_col]]
    positive = zones[zones["pickups"] > 0]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    empty = zones[zones["pickups"] <= 0]
    if not empty.empty:
        empty.plot(ax=ax, color=NO_DATA, edgecolor=SURFACE, linewidth=0.3)
    if not positive.empty:
        positive.plot(
            ax=ax,
            column="pickups",
            cmap=BLUES,
            norm=LogNorm(vmin=max(positive["pickups"].min(), 1), vmax=positive["pickups"].max()),
            edgecolor=SURFACE,
            linewidth=0.3,
            legend=True,
            legend_kwds={"shrink": 0.5, "label": "pickups (log scale)", "pad": 0.01},
        )
    ax.set_axis_off()
    ax.set_title(title)
    return _save(fig, path)


def service_mix_by_hour(mix: pl.DataFrame, path: Path, title: str) -> Path:
    """Stacked share of pickups by service for each hour of day."""
    _style()
    services = list(dict.fromkeys(mix["service"].to_list()))
    hours = sorted(set(mix["hod"].to_list()))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bottom = [0.0] * len(hours)
    for service in services:
        shares = (
            mix.filter(pl.col("service") == service).sort("hod")["share"].fill_null(0).to_list()
        )
        ax.bar(
            hours,
            shares,
            bottom=bottom,
            width=0.82,
            color=SERVICE_COLORS[service],
            edgecolor=SURFACE,
            linewidth=1.0,
            label=SERVICE_LABELS[service],
        )
        bottom = [b + s for b, s in zip(bottom, shares, strict=True)]
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(services), fontsize=8.5)
    ax.set_title(title, pad=22)
    return _save(fig, path)


def lorenz(curve: pl.DataFrame, gini: float, zones_for_half: int, path: Path, title: str) -> Path:
    """Lorenz curve of pickups across zones, with the equality line for reference."""
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(0.62, 0.68, "equal demand", color=MUTED, fontsize=8, rotation=38)
    ax.plot(curve["zone_share"], curve["pickup_share"], color=SERVICE_COLORS["fhvhv"], linewidth=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("zones, least busy first")
    ax.set_ylabel("share of pickups")
    ax.text(
        0.04,
        0.9,
        f"Gini {gini:.2f}\nhalf of pickups in\nthe busiest {zones_for_half} zones",
        transform=ax.transAxes,
        color=INK,
        fontsize=8.5,
        va="top",
    )
    ax.set_title(title)
    return _save(fig, path)
