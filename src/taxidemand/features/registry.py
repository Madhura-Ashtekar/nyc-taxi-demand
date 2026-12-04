"""The feature registry: every model input, where it comes from and what it may look at.

A forecast is issued at an **origin** — the last hour whose demand has been observed — for a
**target** hour ``origin + horizon``. Each feature declares a *stage*, which fixes both how it is
computed and what information it is allowed to use:

========== ============ =============================================================
stage      availability reads
========== ============ =============================================================
zone       observed     the zone's own demand series, up to and including the origin
city       observed     city-wide demand, up to and including the origin
weather    observed     weather observed up to and including the origin
derived    observed     other observed features of the same origin row
target     observed     the zone's demand at ``target - offset`` with ``offset >= horizon``,
                        so always at or before the origin (seasonal lags)
calendar   known        the target hour's calendar, known arbitrarily far ahead
static     known        zone attributes that do not change
frame      known        the forecast horizon itself
oracle     oracle       weather *at the target hour* — not known at the origin; excluded
                        unless explicitly allowed (used to bound the value of a forecast)
========== ============ =============================================================

``lookback`` is how many hours before the origin an observed feature reads (0 = the origin
hour only); for ``target`` features it is the largest offset before the target. The leakage
tests check these declarations empirically.

The ``zone``, ``city``, ``weather`` and ``derived`` stages are materialised per origin hour in
the feature store; the others are added when the training frame expands origins into
(origin, horizon) rows.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Literal

Stage = Literal[
    "zone", "city", "weather", "derived", "target", "calendar", "static", "frame", "oracle"
]
Availability = Literal["observed", "known", "oracle"]

AVAILABILITY: dict[str, Availability] = {
    "zone": "observed",
    "city": "observed",
    "weather": "observed",
    "derived": "observed",
    "target": "observed",
    "calendar": "known",
    "static": "known",
    "frame": "known",
    "oracle": "oracle",
}
STORED_STAGES = ("zone", "city", "weather", "derived")
FRAME_STAGES = ("frame", "static", "target", "calendar", "oracle")

# A rolling statistic is only reported when this share of its window was observed; the rest of
# the time it is NULL rather than an average over a few hours (start of history, missing months,
# the spring-forward hour, which has no demand by construction).
MIN_COVERAGE = 0.9

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED = frozenset({"hour", "zone_id", "origin", "target_hour", "y"})


class RegistryError(ValueError):
    """A feature definition is inconsistent."""


@dataclass(frozen=True)
class Feature:
    name: str
    stage: Stage
    description: str
    expr: str = ""  # SQL over the stage's source (empty for ``target`` features)
    lookback: int = 0  # hours before the origin (target: before the target) that are read
    offsets: tuple[int, ...] = ()  # target features: hours before the target, averaged
    depends_on: tuple[str, ...] = ()  # derived features: the features they combine

    @property
    def availability(self) -> Availability:
        return AVAILABILITY[self.stage]

    @property
    def min_offset(self) -> int:
        return min(self.offsets)


@dataclass(frozen=True)
class Registry:
    features: tuple[Feature, ...]
    version: int = 1
    _by_name: dict[str, Feature] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_name: dict[str, Feature] = {}
        for f in self.features:
            if not _NAME.match(f.name) or f.name in RESERVED:
                raise RegistryError(f"invalid feature name {f.name!r}")
            if f.name in by_name:
                raise RegistryError(f"duplicate feature {f.name!r}")
            if f.stage not in AVAILABILITY:
                raise RegistryError(f"{f.name}: unknown stage {f.stage!r}")
            if f.lookback < 0:
                raise RegistryError(f"{f.name}: lookback must be >= 0")
            if f.stage == "target":
                if not f.offsets or min(f.offsets) <= 0:
                    raise RegistryError(f"{f.name}: target features need positive offsets")
                if f.lookback != max(f.offsets):
                    raise RegistryError(f"{f.name}: lookback must equal the largest offset")
            elif f.offsets:
                raise RegistryError(f"{f.name}: only target features have offsets")
            elif not f.expr:
                raise RegistryError(f"{f.name}: missing expression")
            if f.stage == "derived":
                for dep in f.depends_on:
                    d = by_name.get(dep)
                    if d is None or d.stage not in STORED_STAGES:
                        raise RegistryError(
                            f"{f.name}: depends on {dep!r}, which is not an earlier stored feature"
                        )
                    if d.lookback > f.lookback:
                        raise RegistryError(
                            f"{f.name}: lookback {f.lookback} is shorter than {dep}'s {d.lookback}"
                        )
            elif f.depends_on:
                raise RegistryError(f"{f.name}: only derived features have dependencies")
            by_name[f.name] = f
        object.__setattr__(self, "_by_name", by_name)

    def __iter__(self) -> Iterator[Feature]:
        return iter(self.features)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, name: str) -> Feature:
        return self._by_name[name]

    def stage(self, *stages: str) -> list[Feature]:
        return [f for f in self.features if f.stage in stages]

    @property
    def stored(self) -> list[Feature]:
        return self.stage(*STORED_STAGES)

    def store_lookback(self) -> int:
        return max((f.lookback for f in self.stored), default=0)

    def target_lookback(self) -> int:
        return max((f.lookback for f in self.stage("target")), default=0)

    def max_horizon(self) -> int | None:
        """The longest horizon every target feature can serve without reading past the origin."""
        targets = self.stage("target")
        return min(f.min_offset for f in targets) if targets else None

    def check_horizons(self, horizons: Iterable[int]) -> None:
        for h in horizons:
            if h <= 0:
                raise RegistryError(f"horizon must be positive, got {h}")
            for f in self.stage("target"):
                if f.min_offset < h:
                    raise RegistryError(
                        f"{f.name} reads {f.min_offset} h before the target, which is after the "
                        f"origin at horizon {h} h (leakage); drop the feature or the horizon"
                    )

    def without(self, *names: str) -> Registry:
        return Registry(tuple(f for f in self.features if f.name not in names), self.version)

    def fingerprint(self) -> str:
        payload = json.dumps([self.version, [asdict(f) for f in self.features]], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "fingerprint": self.fingerprint(),
            "features": [
                {**asdict(f), "offsets": list(f.offsets), "availability": f.availability}
                for f in self.features
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            "| feature | stage | availability | lookback (h) | description |",
            "|---|---|---|---:|---|",
        ]
        for f in self.features:
            lines.append(
                f"| `{f.name}` | {f.stage} | {f.availability} | {f.lookback} | {f.description} |"
            )
        return "\n".join(lines)


# --- SQL helpers -------------------------------------------------------------------------------


def window(rows: int, partition: str | None = "zone_id") -> str:
    """``OVER`` clause for the ``rows + 1`` hours ending at (and including) the current one."""
    part = f"PARTITION BY {partition} " if partition else ""
    frame = f" ROWS BETWEEN {rows} PRECEDING AND CURRENT ROW" if rows else ""
    return f"OVER ({part}ORDER BY hour{frame})"


def min_periods(hours: int) -> int:
    return math.ceil(MIN_COVERAGE * hours)


def rolling(
    agg: str, col: str, hours: int, partition: str | None = "zone_id", *, full: bool = False
) -> str:
    """``agg(col)`` over the trailing ``hours``, NULL when too little of the window was seen.

    Means and spreads tolerate a few missing hours; sums (``full``) need every hour, since a
    partial sum is biased low.
    """
    w = window(hours - 1, partition)
    need = hours if full else min_periods(hours)
    return f"CASE WHEN count({col}) {w} >= {need} THEN {agg}({col}) {w} END"


def lag(col: str, hours: int, partition: str | None = "zone_id") -> str:
    return col if hours == 0 else f"lag({col}, {hours}) {window(0, partition)}"


# --- the default registry ----------------------------------------------------------------------

BOROUGHS = ("Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island")
SERVICE_ZONES = ("Airports", "Boro Zone", "EWR", "Yellow Zone")
WEATHER_COLUMNS = (
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "snowfall",
    "snow_depth",
    "wind_speed_10m",
    "weather_code",
)
SINCE_CAP = 168


def _codes(col: str, values: tuple[str, ...]) -> str:
    items = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
    return f"CAST(nullif(list_position([{items}], {col}), 0) AS TINYINT)"


def default_registry() -> Registry:
    f: list[Feature] = []
    add = f.append

    # zone: the zone's own recent demand
    for k in (0, 1, 2, 3, 23, 167):
        add(
            Feature(
                f"pickups_lag_{k}h",
                "zone",
                f"pickups {k} h before the origin" if k else "pickups in the origin hour",
                lag("pickups", k),
                k,
            )
        )
    for n in (3, 6, 24, 168):
        add(Feature(f"pickups_mean_{n}h", "zone", f"mean pickups over the last {n} h",
                    rolling("avg", "pickups", n), n - 1))  # fmt: skip
    for n in (24, 168):
        add(Feature(f"pickups_std_{n}h", "zone", f"standard deviation of pickups over {n} h",
                    rolling("stddev_samp", "pickups", n), n - 1))  # fmt: skip
    add(Feature("pickups_max_24h", "zone", "largest hourly pickups in the last 24 h",
                rolling("max", "pickups", 24), 23))  # fmt: skip
    w = window(SINCE_CAP)
    add(
        Feature(
            "hours_since_pickup",
            "zone",
            f"hours since the zone last had a pickup (capped at {SINCE_CAP + 1})",
            f"CASE WHEN count(pickups) {w} >= {min_periods(SINCE_CAP + 1)} THEN "
            f"coalesce(datediff('hour', max(CASE WHEN pickups > 0 THEN hour END) {w}, hour), "
            f"{SINCE_CAP + 1}) END",
            SINCE_CAP,
        )
    )
    add(Feature("dropoffs_lag_0h", "zone", "dropoffs (arrivals) in the origin hour", "dropoffs"))
    add(Feature("dropoffs_mean_3h", "zone", "mean dropoffs over the last 3 h",
                rolling("avg", "dropoffs", 3), 2))  # fmt: skip

    # city: the whole system's recent demand
    add(Feature("city_pickups_lag_0h", "city", "city-wide pickups in the origin hour", "pickups"))
    for n in (24, 168):
        add(Feature(f"city_pickups_mean_{n}h", "city", f"city-wide mean pickups over {n} h",
                    rolling("avg", "pickups", n, None), n - 1))  # fmt: skip

    # weather observed at the origin (Central Park)
    for col in WEATHER_COLUMNS:
        add(Feature(f"wx_{col}", "weather", f"{col} in the origin hour", col))
    add(Feature("wx_precipitation_3h", "weather", "precipitation over the last 3 h (mm)",
                rolling("sum", "precipitation", 3, None, full=True), 2))  # fmt: skip
    add(Feature("wx_snowfall_24h", "weather", "snowfall over the last 24 h (cm)",
                rolling("sum", "snowfall", 24, None, full=True), 23))  # fmt: skip

    # derived: ratios of the above
    add(
        Feature(
            "pickups_trend_24h_168h",
            "derived",
            "last day's mean pickups relative to the last week's",
            "pickups_mean_24h / nullif(pickups_mean_168h, 0)",
            167,
            depends_on=("pickups_mean_24h", "pickups_mean_168h"),
        )
    )
    add(
        Feature(
            "zone_share_168h",
            "derived",
            "the zone's share of city-wide pickups over the last week",
            "pickups_mean_168h / nullif(city_pickups_mean_168h, 0)",
            167,
            depends_on=("pickups_mean_168h", "city_pickups_mean_168h"),
        )
    )

    # frame and static
    add(Feature("horizon", "frame", "hours from the origin to the target", "horizon"))
    add(Feature("borough", "static", "borough code: " + ", ".join(
        f"{i} {b}" for i, b in enumerate(BOROUGHS, 1)), _codes("z.borough", BOROUGHS)))  # fmt: skip
    add(Feature("service_zone", "static", "TLC service zone code: " + ", ".join(
        f"{i} {b}" for i, b in enumerate(SERVICE_ZONES, 1)),
        _codes("z.service_zone", SERVICE_ZONES)))  # fmt: skip

    # target: seasonal lags relative to the target hour
    add(Feature("pickups_same_hour_1d", "target", "pickups 24 h before the target",
                lookback=24, offsets=(24,)))  # fmt: skip
    add(Feature("pickups_same_hour_1w", "target", "pickups 168 h before the target",
                lookback=168, offsets=(168,)))  # fmt: skip
    add(Feature("pickups_same_hour_mean_7d", "target",
                "mean pickups at the target's hour of day over the previous 7 days",
                lookback=168, offsets=tuple(24 * d for d in range(1, 8))))  # fmt: skip
    add(Feature("pickups_same_hour_mean_4w", "target",
                "mean pickups at the target's hour of week over the previous 4 weeks",
                lookback=672, offsets=tuple(168 * w for w in range(1, 5))))  # fmt: skip

    # calendar of the target hour
    t = "fr.target_hour"
    for name, desc, expr in (
        ("hour_of_day", "target hour of day, 0-23", f"hour({t})"),
        ("day_of_week", "target ISO weekday, 1 = Monday", f"isodow({t})"),
        ("hour_of_week", "target hour of week, 0 = Monday 00:00",
         f"(isodow({t}) - 1) * 24 + hour({t})"),
        ("month_of_year", "target month, 1-12", f"month({t})"),
        ("is_weekend", "target day is Saturday or Sunday", "cal.is_weekend"),
        ("is_holiday", "target day is a US federal or NY State holiday", "cal.is_holiday"),
        ("is_observed_holiday", "the holiday is observed on a weekday", "cal.is_observed"),
        ("is_holiday_eve", "the day before a holiday", "cal.is_holiday_eve"),
        ("is_bridge_day", "working day between a holiday and a weekend", "cal.is_bridge_day"),
        ("is_business_day", "weekday that is not a holiday", "cal.is_business_day"),
        ("days_to_holiday", "days to the next holiday (capped)", "cal.days_to_holiday"),
        ("days_since_holiday", "days since the last holiday (capped)", "cal.days_since_holiday"),
        ("is_dst_overlap", "the fall-back hour, which holds two real hours",
         f"{t} IN (SELECT hour FROM clock WHERE clock = 'dst_overlap')"),
    ):  # fmt: skip
        add(Feature(name, "calendar", desc, expr))

    # oracle: realised weather at the target (unknown at the origin)
    for col in ("temperature_2m", "precipitation", "snowfall"):
        add(Feature(f"wx_{col}_at_target", "oracle", f"realised {col} in the target hour",
                    f"wt.{col}"))  # fmt: skip

    return Registry(tuple(f))
