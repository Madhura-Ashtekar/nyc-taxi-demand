"""Exploratory analysis of the demand panel: profiles, figures and a generated report.

Needs the optional ``analysis`` extra (Polars, matplotlib, geopandas, holidays).
"""

from taxidemand.analysis.report import Findings, build_report, period_label, period_slug

__all__ = ["Findings", "build_report", "period_label", "period_slug"]
