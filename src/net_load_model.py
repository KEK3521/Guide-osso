from __future__ import annotations

import pandas as pd


def combine_demand_and_pv(
    demand_df: pd.DataFrame,
    pv_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine hourly demand and PV generation into net load, import, and export.

    ``net_load_MW = demand_MW - pv_generation_MW``.
    Positive net load is import from the grid. Negative net load is export to
    the grid, reported as a positive ``export_MW`` value.
    """
    required_demand = {"timestamp", "demand_MW"}
    required_pv = {"timestamp", "pv_generation_MW"}
    missing_demand = required_demand - set(demand_df.columns)
    missing_pv = required_pv - set(pv_df.columns)
    if missing_demand:
        raise ValueError(f"demand_df is missing columns: {sorted(missing_demand)}")
    if missing_pv:
        raise ValueError(f"pv_df is missing columns: {sorted(missing_pv)}")

    demand = demand_df.copy()
    pv = pv_df.copy()
    demand["timestamp"] = pd.to_datetime(demand["timestamp"], errors="coerce")
    pv["timestamp"] = pd.to_datetime(pv["timestamp"], errors="coerce")

    merged = demand.merge(pv, on="timestamp", how="left", suffixes=("", "_pv"))
    merged["pv_generation_MW"] = merged["pv_generation_MW"].fillna(0.0)

    for col in ["district_code", "district_name"]:
        pv_col = f"{col}_pv"
        if col not in merged.columns and pv_col in merged.columns:
            merged[col] = merged[pv_col]
        elif pv_col in merged.columns:
            merged[col] = merged[col].combine_first(merged[pv_col])
        if pv_col in merged.columns:
            merged = merged.drop(columns=[pv_col])

    return calculate_import_export(merged)


def calculate_import_export(df: pd.DataFrame) -> pd.DataFrame:
    """Add standardized net-load, import, and export columns."""
    out = df.copy()
    out["demand_MW"] = pd.to_numeric(out["demand_MW"], errors="coerce")
    out["pv_generation_MW"] = pd.to_numeric(out["pv_generation_MW"], errors="coerce").fillna(0.0)
    out["net_load_MW"] = out["demand_MW"] - out["pv_generation_MW"]
    out["import_MW"] = out["net_load_MW"].clip(lower=0.0)
    out["export_MW"] = (-out["net_load_MW"]).clip(lower=0.0)

    ordered = [
        "timestamp",
        "district_code",
        "district_name",
        "demand_MW",
        "pv_generation_MW",
        "net_load_MW",
        "import_MW",
        "export_MW",
    ]
    other_cols = [col for col in out.columns if col not in ordered]
    return out[[col for col in ordered if col in out.columns] + other_cols]
