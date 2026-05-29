from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.profile_data_source import read_csv_from_source


DWELLING_TYPE_MAP = {
    "p_1gezw_tw": "ZW25805",   # Terraced house
    "p_1gezw_hw": "ZW25806",   # Corner house
    "p_1gezw_2w": "ZW10300",   # Semi-detached house
    "p_1gezw_hvw": "ZW10320",  # Detached house
    "p_mgezw": "ZW25810",      # Apartment / multi-family dwelling
}


def _strip_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from object/string columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
    return out


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert Dutch decimal-comma text and regular numeric text to numbers."""
    return pd.to_numeric(
        series.astype("string").str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )


def load_group_kwb_table(
    data_source: str | Path,
    relative_path: str = "datasets/KWB_cleaned_2024.csv",
) -> pd.DataFrame:
    """Load the group member's cleaned KWB table."""
    df = read_csv_from_source(data_source, relative_path, sep=";", encoding="latin-1", low_memory=False)
    df = _strip_text_columns(df)

    numeric_columns = [
        "a_woning",
        "g_ele",
        "p_1gezw_tw",
        "p_1gezw_hw",
        "p_1gezw_2w",
        "p_1gezw_hvw",
        "p_mgezw",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    return df


def load_kwb_model_inputs(path: str | Path) -> pd.DataFrame:
    """
    Load the project's processed CBS KWB model-input table.

    This is the preferred KWB source for model notebooks because it is created
    by notebook 02 and uses the same cleaned 2024 CBS buurt data as the rest of
    the project pipeline.
    """
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"KWB model-input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    df = _strip_text_columns(df)

    numeric_columns = [
        "a_woning",
        "g_ele",
        "p_1gezw",
        "p_1gezw_tw",
        "p_1gezw_hw",
        "p_1gezw_2w",
        "p_1gezw_hvw",
        "p_mgezw",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    return df


def load_dwelling_energy_table(
    data_source: str | Path,
    relative_path: str = "datasets/ENERGY_dwelling_type_2024.csv",
) -> pd.DataFrame:
    """Load average annual electricity demand by dwelling type."""
    df = read_csv_from_source(data_source, relative_path, sep=";", encoding="utf-8-sig")
    df = _strip_text_columns(df)

    if "GemiddeldeElektriciteitslevering_5" in df.columns:
        df["GemiddeldeElektriciteitslevering_5"] = _to_numeric(
            df["GemiddeldeElektriciteitslevering_5"]
        )

    return df


def load_nedu_profiles(
    data_source: str | Path,
    relative_path: str = "datasets/LOADPROFILES_2024.csv",
) -> pd.DataFrame:
    """Load NEDU normalized electricity demand profiles."""
    df = read_csv_from_source(data_source, relative_path, sep=";")

    for col in ["timestamp_utc_plus1", "cet_start", "cet_end"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    profile_cols = [col for col in df.columns if col.startswith("1.10_")]
    for col in profile_cols:
        df[col] = _to_numeric(df[col])

    return df


def select_region_from_kwb(
    kwb_df: pd.DataFrame,
    district_code: str | None = None,
    district_name: str | None = None,
    municipality_name: str | None = None,
    region_level: str = "Buurt",
) -> pd.Series:
    """Select one district row from a KWB table by code or name."""
    if district_code is None and district_name is None:
        raise ValueError("Provide district_code or district_name.")

    mask = pd.Series(True, index=kwb_df.index)

    if district_code is not None:
        mask &= kwb_df["gwb_code"].astype("string").str.strip().eq(str(district_code).strip())

    if district_name is not None:
        mask &= (
            kwb_df["regio"].astype("string").str.strip().str.casefold()
            == str(district_name).strip().casefold()
        )

    if municipality_name is not None and "gm_naam" in kwb_df.columns:
        mask &= (
            kwb_df["gm_naam"].astype("string").str.strip().str.casefold()
            == str(municipality_name).strip().casefold()
        )

    if region_level is not None and "recs" in kwb_df.columns:
        mask &= (
            kwb_df["recs"].astype("string").str.strip().str.casefold()
            == str(region_level).strip().casefold()
        )

    matches = kwb_df.loc[mask].copy()

    if matches.empty:
        raise ValueError(
            "No KWB district matched the selection. "
            f"district_code={district_code!r}, district_name={district_name!r}, "
            f"municipality_name={municipality_name!r}, region_level={region_level!r}"
        )

    if len(matches) > 1:
        preview_cols = [col for col in ["gwb_code", "regio", "gm_naam", "recs"] if col in matches]
        preview = matches[preview_cols].head(20).to_string(index=False)
        raise ValueError(f"Selection returned multiple districts:\n{preview}")

    return matches.iloc[0]


def estimate_annual_demand_kwh(
    kwb_row: pd.Series,
    energy_df: pd.DataFrame | None = None,
    dwelling_type_map: dict[str, str] | None = None,
) -> tuple[float, float, pd.DataFrame]:
    """
    Estimate annual residential electricity demand for one district.

    If the dwelling-type energy table is available, demand is calculated as:
    dwelling count by type times annual kWh per dwelling type. If not, the
    fallback is ``a_woning * g_ele`` from KWB.
    """
    dwelling_type_map = dwelling_type_map or DWELLING_TYPE_MAP
    n_dwellings = float(kwb_row.get("a_woning", 0) or 0)
    district_code = str(kwb_row.get("gwb_code", "")).strip()

    if n_dwellings <= 0:
        raise ValueError("Cannot estimate demand because a_woning is missing or zero.")

    if energy_df is None:
        avg_kwh = float(kwb_row.get("g_ele", np.nan))
        if pd.isna(avg_kwh):
            raise ValueError("No energy_df provided and KWB column g_ele is missing.")
        total_kwh = n_dwellings * avg_kwh
        breakdown = pd.DataFrame(
            [{
                "source": "kwb_g_ele",
                "n_dwellings": n_dwellings,
                "kwh_per_dwelling": avg_kwh,
                "total_kwh": total_kwh,
            }]
        )
        return float(total_kwh), float(avg_kwh), breakdown

    energy_for_region = energy_df[energy_df["Codering_3"].astype("string").str.strip() == district_code]
    if energy_for_region.empty:
        energy_for_region = energy_df[energy_df["Codering_3"].astype("string").str.strip() == "NL00"]

    fallback_rows = energy_for_region[
        energy_for_region["Woningkenmerken"].astype("string").str.strip() == "T001100"
    ]
    if fallback_rows.empty:
        raise ValueError("Could not find total-dwellings fallback row T001100 in energy table.")
    fallback_kwh = pd.to_numeric(
        pd.Series([fallback_rows["GemiddeldeElektriciteitslevering_5"].iloc[0]]),
        errors="coerce",
    ).iloc[0]
    if pd.isna(fallback_kwh):
        raise ValueError("The total-dwellings fallback row T001100 has missing electricity demand.")

    records: list[dict[str, float | str]] = []
    total_kwh = 0.0

    for kwb_col, cbs_code in dwelling_type_map.items():
        share_percent = float(kwb_row.get(kwb_col, 0) or 0)
        n_type = n_dwellings * share_percent / 100.0
        rows = energy_for_region[
            energy_for_region["Woningkenmerken"].astype("string").str.strip() == cbs_code
        ]
        raw_kwh = rows["GemiddeldeElektriciteitslevering_5"].iloc[0] if not rows.empty else np.nan
        kwh_per_dwelling = pd.to_numeric(pd.Series([raw_kwh]), errors="coerce").iloc[0]
        if pd.isna(kwh_per_dwelling):
            kwh_per_dwelling = fallback_kwh

        type_total = n_type * kwh_per_dwelling
        records.append(
            {
                "kwb_column": kwb_col,
                "cbs_dwelling_type": cbs_code,
                "n_dwellings": n_type,
                "kwh_per_dwelling": kwh_per_dwelling,
                "total_kwh": type_total,
            }
        )
        total_kwh += type_total

    avg_kwh_per_dwelling = total_kwh / n_dwellings
    return float(total_kwh), float(avg_kwh_per_dwelling), pd.DataFrame(records)


def build_hourly_demand_profile_from_nedu(
    nedu_df: pd.DataFrame,
    annual_demand_kWh: float,
    district_code: str | None = None,
    district_name: str | None = None,
    timestamp_col: str = "cet_start",
    profile_col: str = "1.10_E1A_AZI_A",
) -> pd.DataFrame:
    """
    Convert a normalized NEDU profile and annual kWh demand to hourly MW demand.

    NEDU profile values are fractions of annual energy per 15-minute slot. For
    each slot, ``kW = annual_kWh * fraction / slot_hours``. Hourly kWh is the
    sum of the four 15-minute kWh values. Because one hourly MWh/h equals
    average MW, ``demand_MW = hourly_kWh / 1000``.
    """
    required = {timestamp_col, profile_col}
    missing = required - set(nedu_df.columns)
    if missing:
        raise ValueError(f"NEDU profile is missing columns: {sorted(missing)}")

    df = nedu_df[[timestamp_col, profile_col]].copy()
    df = df.rename(columns={timestamp_col: "timestamp", profile_col: "profile_fraction"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["profile_fraction"] = _to_numeric(df["profile_fraction"]).fillna(0.0)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    deltas = df["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
    slot_hours = float(deltas.median()) if not deltas.empty else 0.25
    if slot_hours <= 0:
        raise ValueError("Could not infer a positive time step from the NEDU profile.")

    # kWh over the slot equals average kW times slot duration.
    df["demand_kWh"] = annual_demand_kWh * df["profile_fraction"]
    df["demand_kW"] = df["demand_kWh"] / slot_hours

    hourly = (
        df.set_index("timestamp")
        .resample("h")
        .agg(demand_kWh=("demand_kWh", "sum"))
        .reset_index()
    )
    hourly["demand_MW"] = hourly["demand_kWh"] / 1000.0

    if district_code is not None:
        hourly["district_code"] = district_code
    if district_name is not None:
        hourly["district_name"] = district_name

    ordered = ["timestamp", "district_code", "district_name", "demand_MW", "demand_kWh"]
    return hourly[[col for col in ordered if col in hourly.columns]]


def load_hourly_demand_profile(
    path: str | Path,
    timestamp_col: str = "timestamp",
    demand_col: str = "demand_MW",
    unit: str = "MW",
) -> pd.DataFrame:
    """Load an existing hourly demand profile and standardize demand units."""
    df = pd.read_csv(path)
    if timestamp_col not in df.columns or demand_col not in df.columns:
        raise ValueError(f"Expected columns '{timestamp_col}' and '{demand_col}' in {path}.")

    out = pd.DataFrame({"timestamp": pd.to_datetime(df[timestamp_col], errors="coerce")})
    values = _to_numeric(df[demand_col])
    unit_normalized = unit.strip().lower()

    if unit_normalized == "mw":
        out["demand_MW"] = values
    elif unit_normalized == "kw":
        out["demand_MW"] = values / 1000.0
    elif unit_normalized == "kwh":
        # Hourly kWh over one hour equals average kW; divide by 1000 for MW.
        out["demand_kWh"] = values
        out["demand_MW"] = values / 1000.0
    elif unit_normalized == "mwh":
        # Hourly MWh over one hour equals average MW.
        out["demand_MW"] = values
    else:
        raise ValueError("unit must be one of: MW, kW, kWh, MWh")

    for col in ["district_code", "district_name"]:
        if col in df.columns:
            out[col] = df[col]

    return out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
