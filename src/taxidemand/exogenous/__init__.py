"""Exogenous drivers of demand: hourly weather and the holiday calendar."""

from taxidemand.exogenous.calendar import build_calendar, clock_anomalies, write_calendar
from taxidemand.exogenous.weather import (
    WeatherError,
    WeatherReport,
    fetch_weather,
    make_client,
    to_local_hourly,
)

__all__ = [
    "WeatherError",
    "WeatherReport",
    "build_calendar",
    "clock_anomalies",
    "fetch_weather",
    "make_client",
    "to_local_hourly",
    "write_calendar",
]
