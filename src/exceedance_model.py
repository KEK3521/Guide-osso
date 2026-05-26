from __future__ import annotations

import pandas as pd

from src.config import EXCEEDANCE_REFERENCE_PERCENTILE


def _resolve_percentile(percentile: float | None) -> float:
    """Use the configured default percentile when no explicit value is provided."""
    return float(EXCEEDANCE_REFERENCE_PERCENTILE if percentile is None else percentile)


def calculate_reference_limits(
    net_load_df: pd.DataFrame,
    percentile: float | None = None,
) -> tuple[float, float]:
    """Calculate import and export reference limits from percentile values."""
    if "import_MW" not in net_load_df.columns or "export_MW" not in net_load_df.columns:
        raise ValueError("net_load_df must contain import_MW and export_MW.")

    percentile = _resolve_percentile(percentile)
    import_limit_MW = float(net_load_df["import_MW"].quantile(percentile / 100.0))
    export_limit_MW = float(net_load_df["export_MW"].quantile(percentile / 100.0))
    return import_limit_MW, export_limit_MW


def add_exceedance_columns(
    net_load_df: pd.DataFrame,
    import_limit_MW: float | None = None,
    export_limit_MW: float | None = None,
    percentile: float | None = None,
) -> pd.DataFrame:
    """Add import/export limit and exceedance columns to a net-load profile."""
    out = net_load_df.copy()
    percentile = _resolve_percentile(percentile)

    if import_limit_MW is None or export_limit_MW is None:
        import_limit_MW, export_limit_MW = calculate_reference_limits(out, percentile=percentile)

    out["import_limit_MW"] = float(import_limit_MW)
    out["export_limit_MW"] = float(export_limit_MW)
    out["import_exceedance_MW"] = (out["import_MW"] - out["import_limit_MW"]).clip(lower=0.0)
    out["export_exceedance_MW"] = (out["export_MW"] - out["export_limit_MW"]).clip(lower=0.0)
    out["total_exceedance_MW"] = out["import_exceedance_MW"] + out["export_exceedance_MW"]
    return out


def summarize_exceedance(
    exceedance_df: pd.DataFrame,
    percentile: float | None = None,
) -> pd.DataFrame:
    """Create a compact baseline exceedance summary table."""
    percentile = _resolve_percentile(percentile)
    interval_hours = _infer_interval_hours(exceedance_df["timestamp"])

    records = [
        {"metric": "reference_percentile", "value": percentile, "unit": "percent"},
        {"metric": "import_limit", "value": exceedance_df["import_limit_MW"].iloc[0], "unit": "MW"},
        {"metric": "export_limit", "value": exceedance_df["export_limit_MW"].iloc[0], "unit": "MW"},
        {"metric": "max_import", "value": exceedance_df["import_MW"].max(), "unit": "MW"},
        {"metric": "max_export", "value": exceedance_df["export_MW"].max(), "unit": "MW"},
        {
            "metric": "import_exceedance_hours",
            "value": float((exceedance_df["import_exceedance_MW"] > 0).sum() * interval_hours),
            "unit": "hours",
        },
        {
            "metric": "export_exceedance_hours",
            "value": float((exceedance_df["export_exceedance_MW"] > 0).sum() * interval_hours),
            "unit": "hours",
        },
        {
            "metric": "annual_import_exceedance",
            "value": float(exceedance_df["import_exceedance_MW"].sum() * interval_hours),
            "unit": "MWh",
        },
        {
            "metric": "annual_export_exceedance",
            "value": float(exceedance_df["export_exceedance_MW"].sum() * interval_hours),
            "unit": "MWh",
        },
        {
            "metric": "annual_total_exceedance",
            "value": float(exceedance_df["total_exceedance_MW"].sum() * interval_hours),
            "unit": "MWh",
        },
    ]
    return pd.DataFrame.from_records(records)


def _infer_interval_hours(timestamps: pd.Series) -> float:
    """Infer profile time step in hours; default to 1 hour if unclear."""
    ts = pd.to_datetime(timestamps, errors="coerce").dropna().sort_values()
    deltas = ts.diff().dropna().dt.total_seconds() / 3600.0
    if deltas.empty:
        return 1.0
    return float(deltas.median())
