# NYC Taxi Demand at Scale

Forecasting hourly ride demand for every one of NYC's 263 taxi zones, from years of public
[TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) — hundreds of
millions of yellow, green and high-volume for-hire (Uber/Lyft) trips.

The goal is a complete, production-shaped forecasting system rather than a notebook:

```mermaid
flowchart LR
    A[TLC Parquet<br/>yellow · green · FHVHV] --> B[Bronze<br/>DuckDB, schema contracts]
    B --> C[Silver<br/>cleaned trips]
    C --> D[Gold<br/>zone × hour panel]
    W[Weather · holidays] --> F
    D --> F[Feature store<br/>point-in-time correct]
    G[Zone graph<br/>adjacency + OD flows] --> M
    F --> M[Models<br/>LightGBM · TCN · ST-GNN]
    M --> P[Probabilistic &amp; hierarchical<br/>forecasts]
    P --> S[FastAPI service] --> UI[Dashboard]
    P --> Mon[Drift monitoring]
```

**Highlights (in progress — see [ROADMAP.md](ROADMAP.md)):**
- Medallion lakehouse on DuckDB/Polars with data-quality contracts
- Leakage-safe feature store and rolling-origin backtesting
- Global gradient-boosted, temporal-convolutional and spatio-temporal graph neural network models
- Calibrated prediction intervals (conformal) and coherent zone → borough → city forecasts
- Served model with drift monitoring, containerised and tested in CI

## Quickstart

```bash
make setup          # creates .venv (Python 3.12), installs the package + dev tools
make check          # lint + tests
.venv/bin/taxidemand config show
```

## Getting the data

Raw files come straight from the TLC's official distribution and land under `data/raw/` with
Hive-style partitions, ready for the lakehouse layers:

```bash
.venv/bin/taxidemand ingest zones                                   # zone lookup + shapefile
.venv/bin/taxidemand ingest trips -s yellow -s green --start 2024-01 --end 2024-02
.venv/bin/taxidemand ingest verify                                  # re-hash against the manifest
```

```
data/raw/
├── manifest.json                       # url, sha256, bytes, row count per file
├── trips/service=yellow/month=2024-01/yellow_tripdata_2024-01.parquet
└── zones/{taxi_zone_lookup.csv, taxi_zones.zip, shapes/}
```

Downloads are parallel, streamed to a temporary file and moved into place atomically, retried
with exponential backoff on transient errors, and validated (Parquet footer and row count, CSV
columns, shapefile archive) before they are recorded. Re-running is idempotent; months the TLC has
not published yet are reported, not treated as failures.

## Bronze layer

Raw files are conformed to versioned **schema contracts** (one per service) and written as
partitioned Parquet with DuckDB. Contracts absorb the TLC's schema drift — column names that change
case across years, integers stored as doubles, columns added later — so every month unions cleanly.
Bronze never drops rows: each keeps a `source_row` lineage column and the row count is checked
against the raw file. Builds are incremental, keyed on the source checksum and contract fingerprint.

```bash
.venv/bin/taxidemand bronze build -s yellow -s green --start 2024-01 --end 2024-01
.venv/bin/taxidemand bronze quality --strict          # non-zero exit on warnings too
duckdb data/bronze/lakehouse.duckdb                   # views: yellow, green, fhvhv, trips, zones
```

Each build writes a data-quality report (`data/bronze/_quality/report.{md,json}`) covering row-count
reconciliation, schema drift, null checks, per-service rules (timestamps inside the month, dropoff
after pickup, valid zone codes, plausible distances and fares) and duplicate detection. A check
passes, warns within its threshold, or fails. On January 2024 (3,021,175 yellow + green trips) the
build takes under a second and the report is all warnings, no failures, with zero duplicates and
exact row-count matches; the largest finding is that 1.26% of yellow fares are negative (refunds
and disputes), which the silver layer will handle.

## Silver layer

Silver projects every service onto **one trip schema** (yellow, green and Uber/Lyft trips share the
same columns, plus derived `duration_s` and `pickup_hour`) and cleans it with two kinds of rule:

- **drop** — records that cannot be a real trip in the partition: pickup outside the month,
  dropoff not after pickup, trips under a minute or over six hours, unknown zones, negative fares
  (reversal records for refunds, disputes and voids) and exact duplicates;
- **nullify** — the trip still happened and still counts as demand, but an implausible attribute
  (distance over 100 miles, average speed over 80 mph, fare over $1,000) is set to NULL and the
  rule is recorded in the row's `quality_flags`.

Rejected rows are kept in `silver/_rejects/` with every reason that applied, and each partition is
reconciled (`bronze rows = kept + rejected`). Bounds live in `lakehouse.cleaning` in the config;
changing them rebuilds only the affected partitions.

```bash
.venv/bin/taxidemand silver build -s yellow -s green --start 2024-01 --end 2024-01
```

| January 2024 | bronze rows | kept | kept % | largest reject reasons |
|---|---:|---:|---:|---|
| yellow | 2,964,624 | 2,895,404 | 97.67% | fare reversal 37,448 · under a minute 35,121 · over 6 h 1,772 |
| green | 56,551 | 54,657 | 96.65% | under a minute 1,620 · over 6 h 198 · fare reversal 182 |

Both months clean in about a second; the full breakdown is written to
`data/silver/_cleaning/report.md`, and the catalog gains `silver_trips` and `silver_rejects` views.

## Gold layer: the demand panel

Gold aggregates silver into the table the models train on: **one row per taxi zone per hour**,
263 zones × every hour of the month, with pickups and dropoffs (total and per service) and the
mean distance, duration and fare of each zone-hour's trips. Zone-hours without trips are present
as zeros, so models see true zero demand rather than gaps; per-service columns are NULL for
services that were not built, so a missing dataset is never mistaken for zero demand. Each month
reconciles exactly with silver (`pickups in grid + pickups in unknown zones = silver trips`).

```bash
.venv/bin/taxidemand gold build -s yellow -s green --start 2024-01 --end 2024-01
.venv/bin/taxidemand gold benchmark --month 2024-01        # DuckDB vs Polars
```

January 2024 (yellow + green): 195,672 zone-hours holding 2,939,776 pickups (10,285 more had
unknown zones), built in under half a second. 59% of zone-hours are zero — demand is sparse and
concentrated: the busiest zone-hour is Midtown Center at 6 pm on 24 January with 722 pickups,
average demand bottoms out around 4 am and peaks in the late afternoon.

TLC timestamps are naive local times and the panel keeps that clock, so the spring-forward hour
is empty by construction and the fall-back hour holds two real hours; the feature layer will
account for both.

**DuckDB vs Polars.** `gold benchmark` computes the same zero-filled pickups panel in both
engines straight from the silver Parquet, checks the two results are identical row for row, then
times each (one warm-up, median of N runs, DuckDB's connection opened outside the timed region):

| January 2024, 2.94M trips → 195,672 zone-hours | median | best |
|---|---:|---:|
| Polars (lazy) | 9.7 ms | 9.5 ms |
| DuckDB | 17.4 ms | 17.0 ms |

At a single month Polars is about 1.8× faster on this aggregation. The pipeline stays on DuckDB
because the layers are defined in SQL against schema contracts, it streams larger-than-memory
scans with a memory cap, and the catalog it writes is queryable directly; the benchmark is there
to re-check that trade-off as the data grows.

## Exploratory analysis

`taxidemand eda report` turns the lakehouse into a written analysis — figures, tables and
findings whose every number is computed at build time, so it regenerates for any period. The
January 2024 report covers 22.6M pickups across yellow taxis, green taxis and Uber/Lyft:
**[docs/eda/2024-01](docs/eda/2024-01/README.md)**.

![Average pickups per hour of week, January 2024](docs/eda/2024-01/weekly-rhythm.png)

- **Weekly rhythm:** a fixed hour-of-week profile explains 87% of city-wide hourly variation;
  demand peaks on Saturday at 7 pm and is 12.5× lower at 3 am on a Tuesday.
- **Holidays:** New Year's Day ran 13% above a normal Monday (the after-midnight rush); MLK Day
  was indistinguishable from one.
- **Where:** half of all pickups happen in 49 of 263 zones; JFK and LaGuardia are the two
  busiest zones of all.
- **Who:** Uber and Lyft carry 87% of trips — nearly all of them outside Manhattan — while
  yellow cabs keep a quarter of Manhattan's pickups.

```bash
pip install -e ".[analysis]"
.venv/bin/taxidemand eda report -s yellow -s green -s fhvhv --start 2024-01 --end 2024-01
```

## Weather and the holiday calendar

Two exogenous sources join the panel on its own clock:

- **Hourly weather** for Central Park from the [Open-Meteo](https://open-meteo.com/) historical
  archive (temperature, feels-like, humidity, precipitation, rain, snowfall, snow depth, cloud,
  wind, gusts, weather code; no API key). Hours are fetched in UTC and converted to the naive
  New York clock the TLC data uses, so every month has exactly one row per panel hour. Daylight
  saving is handled explicitly: in the fall-back hour two real hours are merged (amounts summed,
  states averaged), the spring-forward hour is filled (states interpolated, amounts zero), and
  each row's `clock` says which applies. Responses are validated (shape, plausible ranges, full
  coverage) and kept raw for audit; months are fetched only once final in the archive.
- **A daily calendar** of US federal and New York State holidays (observed days marked), holiday
  eves, bridge days (the Friday after a Thursday holiday) and days to/since the nearest holiday,
  plus the two DST clock anomalies per year.

```bash
.venv/bin/taxidemand exogenous weather --start 2024-01 --end 2024-12
.venv/bin/taxidemand exogenous calendar --start 2024-01 --end 2024-12
```

2024 fetches in under four seconds: 8,784 hours with no missing values, from −14.4 °C to
35.5 °C, and 14 New York holidays with 4 bridge days. The weather is the archive's modelled
(reanalysis) value for the Central Park grid cell rather than a station reading; the 16 January
snow — the city's first measurable snow in about two years — shows as 3.8 cm against 1.4 in
(3.6 cm) recorded at the park.

A first look at the effect, with the catalog's `weather` and `demand` views: in January 2024 the
38 hours with at least 1 mm of precipitation saw **5.2% more pickups** than usual for their hour
of the week (dry hours: −0.7%). It is one month and few wet hours, so the models in Phase 3 will
measure this properly.

```sql
WITH city AS (SELECT hour, sum(pickups) AS p FROM demand GROUP BY hour)
SELECT precipitation >= 1 AS wet, count(*) AS hours,
       avg(p / avg(p) OVER (PARTITION BY isodow(hour), hour(hour))) - 1 AS vs_typical
FROM city JOIN weather USING (hour) GROUP BY wet;
```

## Feature store

Every model input is declared once in a **feature registry** with what it is allowed to see. A
forecast is made at an *origin* — the last hour whose demand is known — for the *target* hour
`origin + horizon`, and each feature belongs to a stage that fixes its information set:

| stage | features | may read |
|---|---|---|
| zone, city, weather | lags, rolling means/spreads/maxima, hours since the last pickup, rain and snow totals | data at or before the origin (`lookback` hours back) |
| derived | short-vs-long trend, the zone's share of city demand | other features of the same origin |
| target | same hour yesterday, last week, mean of the last 7 days and 4 weeks | the zone at `target − offset`, with `offset ≥ horizon` |
| calendar, static | hour of week, holidays, eves, bridge days, DST flags, borough | facts known in advance |
| oracle | realised weather at the target | nothing at the origin — excluded unless asked for |

53 features in all, catalogued in **[docs/features.md](docs/features.md)** (generated from the
registry). The store materialises the observed stages per (origin hour, zone) for each month,
over a contiguous grid that starts a week before the month, so window functions never skip a
gap: months that were not built are NULL rather than silently shifted, the spring-forward hour
is missing rather than zero, rolling means need 90% of their window and rolling sums all of it.
Training frames expand origins into one row per horizon and add the target, seasonal lags and
the target hour's calendar; horizons longer than a seasonal lag's offset are refused.

```bash
.venv/bin/taxidemand features build --start 2024-01 --end 2024-02
.venv/bin/taxidemand features audit --month 2024-02      # point-in-time recomputation check
.venv/bin/taxidemand features frame --start 2024-02 --end 2024-02
```

**Leakage is tested, not assumed.** The tests change every input after a cutoff and check that
no feature at or before the cutoff moves (only targets and oracle weather do); perturb a single
hour and check that each feature changes only within its declared lookback; and recompute values
by hand from the panel. `features audit` runs the same check on real data: it recomputes a month
with everything after random cutoff hours hidden and requires the stored features to match —
and a deliberately leaky feature (`lead(pickups, 1)`) fails it.

January–February 2024: 378,720 origin rows × 30 stored features in 0.7 s; the audit matches at
every cutoff; the February frame has 903,142 rows (695 origins × 263 zones × 5 horizons) with 50
features. As a first reading of the seasonal-lag features on their own, as forecasts, over that
frame (WAPE, lower is better):

| forecast | 1 h | 6 h | 24 h |
|---|---:|---:|---:|
| same hour, mean of the last 4 weeks | 12.7% | 12.6% | 12.8% |
| same hour last week | 15.6% | 15.6% | 15.8% |
| same hour yesterday | 25.1% | 25.1% | 25.6% |
| last observed hour | 20.3% | 64.5% | 25.6% |

The weekly profile is the bar to beat; Phase 3 measures it properly with rolling-origin
backtests per zone and horizon.

## Layout

```
configs/                pipeline configuration (validated with pydantic)
src/taxidemand/
├── config.py           typed settings
├── cli.py              `taxidemand` command
├── ingest/             sources, streaming downloader, manifest, pipeline
├── lakehouse/          contracts, bronze, silver, gold panel, catalog, benchmark
├── exogenous/          Open-Meteo weather on the local clock, holiday calendar, DST anomalies
├── features/           feature registry, point-in-time store and audit, training frames
└── analysis/           EDA statistics, figures and the generated report
docs/eda/               generated analysis reports
docs/features.md        generated feature catalogue
tests/                  unit tests (offline; HTTP is mocked, data is synthetic)
```

## License

MIT
