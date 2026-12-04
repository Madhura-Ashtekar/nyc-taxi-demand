"""Point-in-time-correct feature store: a registry of model inputs, origin features per
(hour, zone) materialised from the gold panel and weather, and training frames per horizon."""

from taxidemand.features.frame import FrameSummary, build_frame, feature_columns, frame_sql
from taxidemand.features.registry import Feature, Registry, RegistryError, default_registry
from taxidemand.features.store import (
    AuditResult,
    FeatureError,
    FeatureReport,
    StorePaths,
    audit_point_in_time,
    build_features,
    month_sql,
    write_registry,
)

__all__ = [
    "AuditResult",
    "Feature",
    "FeatureError",
    "FeatureReport",
    "FrameSummary",
    "Registry",
    "RegistryError",
    "StorePaths",
    "audit_point_in_time",
    "build_features",
    "build_frame",
    "default_registry",
    "feature_columns",
    "frame_sql",
    "month_sql",
    "write_registry",
]
