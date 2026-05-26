from __future__ import annotations

from pathlib import Path
from typing import Iterable
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd


TEXT_COLUMNS = {
    "gwb_code_10",
    "gwb_code_8",
    "gwb_code",
    "regio",
    "gm_naam",
    "recs",
    "ind_wbi",
    "pst_mvp",
    "pst_dekp",
}

BASE_MODEL_COLUMNS = [
    "gwb_code_10",
    "gwb_code_8",
    "gwb_code",
    "regio",
    "gm_naam",
    "recs",
    "ind_wbi",
    "a_inw",
    "a_hh",
    "a_1p_hh",
    "a_hh_z_k",
    "a_hh_m_k",
    "g_hhgro",
    "bev_dich",
    "a_woning",
    "p_1gezw",
    "p_1gezw_tw",
    "p_1gezw_hw",
    "p_1gezw_2w",
    "p_1gezw_hvw",
    "p_1gezw_vw",
    "p_mgezw",
    "p_leegsw",
    "p_koopw",
    "p_huurw",
    "p_wcorpw",
    "p_ov_hw",
    "p_bj_me10",
    "p_bj_mi10",
    "g_ele",
    "g_ele_tr",
    "g_gas",
    "p_stadsv",
    "p_won_z",
    "p_won_m",
    "p_won_zs",
    "p_won_ev",
    "a_lp_pub",
    "a_opp_ha",
    "a_lan_ha",
    "a_wat_ha",
    "pst_mvp",
    "ste_mvs",
    "ste_oad",
]

PERCENTAGE_COLUMNS = [
    "p_1gezw",
    "p_1gezw_tw",
    "p_1gezw_hw",
    "p_1gezw_2w",
    "p_1gezw_hvw",
    "p_1gezw_vw",
    "p_detached",
    "p_mgezw",
    "p_leegsw",
    "p_koopw",
    "p_huurw",
    "p_wcorpw",
    "p_ov_hw",
    "p_bj_me10",
    "p_bj_mi10",
    "p_stadsv",
    "p_won_z",
    "p_won_m",
    "p_won_zs",
    "p_won_ev",
]


def _as_path(path: str | Path) -> Path:
    """Return a validated Path object."""
    return Path(path).expanduser().resolve()


def _warn(message: str) -> None:
    """Print and emit a warning so notebooks show the issue clearly."""
    print(f"Warning: {message}")
    warnings.warn(message, stacklevel=2)


def list_excel_sheets(excel_path: str | Path) -> list[str]:
    """
    List sheet names in the CBS KWB Excel workbook.

    Parameters
    ----------
    excel_path : str | Path
        Path to the Excel workbook.
    """
    path = _as_path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")

    sheets = pd.ExcelFile(path).sheet_names

    print(f"Excel file: {path}")
    print("Available sheets:")
    for idx, sheet in enumerate(sheets, start=1):
        print(f"  {idx}. {sheet}")

    return sheets


def load_cbs_kwb_excel(excel_path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    """
    Load the CBS Kerncijfers Wijken en Buurten Excel file.

    The workbook is loaded as strings first. This preserves CBS codes with
    leading zeros. Numeric conversion is handled later in a controlled step.
    """
    path = _as_path(excel_path)
    sheets = list_excel_sheets(path)

    selected_sheet = sheet_name if sheet_name is not None else sheets[0]
    print(f"Loading sheet: {selected_sheet}")

    df = pd.read_excel(path, sheet_name=selected_sheet, dtype="string", engine="openpyxl")

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns):,}")
    return df


def load_cbs_kwb_csv(csv_path: str | Path, sep: str = ";", encoding: str = "latin-1") -> pd.DataFrame:
    """
    Load a local CBS KWB CSV file as strings.

    This is useful when the project already has a cleaned year-specific KWB
    export, such as ``KWB_cleaned_2024.csv``.
    """
    path = _as_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, sep=sep, encoding=encoding, dtype="string", low_memory=False)

    print(f"CSV file: {path}")
    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns):,}")
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean column names while keeping CBS variable names recognizable.

    Examples:
    - ' G Ele ' becomes 'g_ele'
    - 'p_won_ev ' becomes 'p_won_ev'
    """
    out = df.copy()
    cleaned_columns: list[str] = []

    for col in out.columns:
        text = str(col).strip().lower()
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        text = re.sub(r"[^a-z0-9_]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        cleaned_columns.append(text)

    out.columns = cleaned_columns

    print("Cleaned column names.")
    print(f"First columns: {list(out.columns[:10])}")
    return out


def standardize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace common CBS missing-value markers with NaN.

    CBS tables often use '.', blanks, or sentinel values for unavailable data.
    """
    out = df.copy()

    missing_markers = {
        "",
        " ",
        ".",
        "..",
        "-",
        "nan",
        "NaN",
        "None",
        "none",
        "-99997",
        "-99998",
        "-99999",
    }

    out = out.replace(list(missing_markers), np.nan)

    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].replace(list(missing_markers), pd.NA)

    print("Standardized missing values.")
    return out


def select_relevant_kwb_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the CBS KWB columns needed for the district energy model.

    The function prefers buurt-level records when the `recs` column is present.
    It keeps a small set of extra variables for later PV and heat-demand steps:
    ownership, building age, gas-free/district heating/electric heating, public
    chargers, area, postcode, urbanity, and address density.
    """
    out = df.copy()

    if "recs" in out.columns:
        available_levels = sorted(out["recs"].dropna().astype(str).unique().tolist())
        print(f"Available region levels in 'recs': {available_levels}")

        buurt_mask = out["recs"].astype("string").str.casefold().eq("buurt")
        if buurt_mask.any():
            before = len(out)
            out = out.loc[buurt_mask].copy()
            print(f"Filtered to recs == 'Buurt': {before:,} -> {len(out):,} rows")
        else:
            _warn("No rows with recs == 'Buurt' found. Keeping all region levels.")
    else:
        _warn("Column 'recs' is missing. Cannot detect whether rows are buurten, wijken, or gemeenten.")

    kept_columns = [col for col in BASE_MODEL_COLUMNS if col in out.columns]
    missing_columns = [col for col in BASE_MODEL_COLUMNS if col not in out.columns]

    if missing_columns:
        _warn(f"Missing expected KWB columns: {missing_columns}")

    out = out.loc[:, kept_columns].copy()
    print(f"Kept {len(kept_columns)} useful model columns.")
    return out


def convert_kwb_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert selected KWB columns to numeric values safely.

    Text identifiers remain text. Percentage columns remain in percentage form,
    and decimal versions are added with the suffix `_dec`.
    """
    out = df.copy()

    for col in out.columns:
        if col in TEXT_COLUMNS:
            out[col] = out[col].astype("string").str.strip()
            continue

        if pd.api.types.is_numeric_dtype(out[col]):
            continue

        series = out[col].astype("string").str.strip()
        series = series.str.replace(",", ".", regex=False)
        out[col] = pd.to_numeric(series, errors="coerce")

    for col in [col for col in PERCENTAGE_COLUMNS if col in out.columns]:
        out[f"{col}_dec"] = out[col] / 100.0

    print("Converted numeric model columns.")
    return out


def create_archetype_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert dwelling archetype percentages into dwelling counts.

    Counts are calculated from total housing stock (`a_woning`) multiplied by
    each archetype percentage. Percentages stay available for diagnostics.
    """
    out = df.copy()

    if "a_woning" not in out.columns:
        _warn("Column 'a_woning' is missing. Archetype counts will be NaN.")
        out["a_woning"] = np.nan

    detached_source = None
    for candidate in ["p_1gezw_hvw", "p_1gezw_vw"]:
        if candidate in out.columns:
            detached_source = candidate
            break

    if detached_source:
        out["p_detached"] = out[detached_source]
        out["p_detached_dec"] = out["p_detached"] / 100.0
        print(f"Detached dwellings percentage source: {detached_source} -> p_detached")
    else:
        _warn("No detached dwelling percentage found. Expected 'p_1gezw_hvw' or 'p_1gezw_vw'.")
        out["p_detached"] = np.nan
        out["p_detached_dec"] = np.nan

    archetype_percent_columns = {
        "n_apartment": "p_mgezw",
        "n_terraced": "p_1gezw_tw",
        "n_corner": "p_1gezw_hw",
        "n_semi_detached": "p_1gezw_2w",
        "n_detached": "p_detached",
    }

    for count_col, percentage_col in archetype_percent_columns.items():
        if percentage_col not in out.columns:
            _warn(f"Missing archetype percentage column '{percentage_col}'. Creating '{count_col}' as NaN.")
            out[count_col] = np.nan
            continue
        out[count_col] = out["a_woning"] * out[percentage_col] / 100.0

    count_columns = list(archetype_percent_columns.keys())
    percent_columns = list(archetype_percent_columns.values())

    out["n_known_archetype_dwellings"] = out[count_columns].sum(axis=1, min_count=1)
    out["archetype_share_sum"] = out[percent_columns].sum(axis=1, min_count=1)

    if {"p_1gezw", "p_mgezw"}.issubset(out.columns):
        out["main_dwelling_share_sum"] = out["p_1gezw"] + out["p_mgezw"]

    print("Created dwelling archetype count columns.")
    return out


def _diagnostic_base(row: pd.Series) -> dict[str, object]:
    """Return common row identifiers for diagnostics."""
    return {
        "gwb_code": row.get("gwb_code", pd.NA),
        "regio": row.get("regio", pd.NA),
        "gm_naam": row.get("gm_naam", pd.NA),
        "recs": row.get("recs", pd.NA),
    }


def validate_archetype_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run validation checks for the CBS inputs used by the first demand model.

    Returns
    -------
    pandas.DataFrame
        Row-level diagnostics. An empty DataFrame means no warnings were found.
    """
    records: list[dict[str, object]] = []

    archetype_percentage_columns = [
        col for col in ["p_mgezw", "p_1gezw_tw", "p_1gezw_hw", "p_1gezw_2w", "p_detached"]
        if col in df.columns
    ]

    for _, row in df.iterrows():
        base = _diagnostic_base(row)

        a_woning = row.get("a_woning", np.nan)
        a_hh = row.get("a_hh", np.nan)

        if pd.isna(a_woning):
            records.append({**base, "severity": "warning", "check": "missing_housing_stock", "message": "a_woning is missing."})
        elif a_woning < 20:
            records.append({**base, "severity": "warning", "check": "small_housing_stock", "message": f"a_woning is below 20 ({a_woning})."})

        missing_archetype_count = int(row[archetype_percentage_columns].isna().sum()) if archetype_percentage_columns else 5
        if missing_archetype_count >= 3:
            records.append({
                **base,
                "severity": "warning",
                "check": "missing_archetype_percentages",
                "message": f"{missing_archetype_count} archetype percentage columns are missing.",
            })

        share_sum = row.get("archetype_share_sum", np.nan)
        if pd.notna(share_sum):
            if "main_dwelling_share_sum" in df.columns and pd.notna(row.get("main_dwelling_share_sum", np.nan)):
                expected = row["main_dwelling_share_sum"]
                if abs(share_sum - expected) > 5:
                    records.append({
                        **base,
                        "severity": "warning",
                        "check": "archetype_sum_vs_main_sum",
                        "message": f"Archetype sum is {share_sum:.1f}%, but p_1gezw + p_mgezw is {expected:.1f}%.",
                    })
            elif abs(share_sum - 100) > 10:
                records.append({
                    **base,
                    "severity": "warning",
                    "check": "archetype_sum_vs_100",
                    "message": f"Archetype sum is {share_sum:.1f}%, not close to 100%.",
                })

        if pd.notna(a_woning) and pd.notna(a_hh) and a_woning > 0:
            ratio = a_hh / a_woning
            if ratio < 0.5 or ratio > 1.5:
                records.append({
                    **base,
                    "severity": "warning",
                    "check": "households_vs_dwellings",
                    "message": f"a_hh / a_woning is {ratio:.2f}. Check if this district has unusual occupancy or missing data.",
                })

    diagnostics = pd.DataFrame.from_records(records)

    print("Validation summary:")
    print(f"  Rows checked: {len(df):,}")
    print(f"  Diagnostics found: {len(diagnostics):,}")

    if not diagnostics.empty:
        print(diagnostics["check"].value_counts().to_string())

    return diagnostics


def save_clean_kwb_inputs(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    Save cleaned non-spatial KWB model inputs.

    CSV is the default project output. Parquet is also supported if requested by
    the output file extension.
    """
    path = _as_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {suffix}. Use .csv or .parquet.")

    print(f"Saved clean KWB model inputs to: {path}")
