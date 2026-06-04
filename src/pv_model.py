from __future__ import annotations

from pathlib import Path
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from src.profile_data_source import read_csv_from_source


PV_CAPACITY_COL = "OpgesteldVermogenVanZonnepanelen_6"
PV_INSTALLATION_COUNT_COL = "AantalInstallatiesBijWoningen_5"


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


def load_pv_installed_table(
    data_source: str | Path,
    relative_path: str = "datasets/PVinstalled_2022.csv",
) -> pd.DataFrame:
    """Load CBS district/wijk/municipality residential PV capacity data."""
    df = read_csv_from_source(data_source, relative_path, sep=";", encoding="utf-8-sig")
    df = _strip_text_columns(df)
    for col in [PV_INSTALLATION_COUNT_COL, PV_CAPACITY_COL]:
        if col in df.columns:
            df[col] = _to_numeric(df[col])
    return df


def load_pv_municipal_2024_table(
    data_source: str | Path,
    relative_path: str = "datasets/PVmunicipal_2024.csv",
) -> pd.DataFrame:
    """Load CBS 2024 municipal residential PV capacity data."""
    df = read_csv_from_source(
        data_source,
        relative_path,
        sep=";",
        encoding="utf-8-sig",
        skiprows=5,
    )
    df = _strip_text_columns(df)
    df.columns = ["gm_naam", PV_INSTALLATION_COUNT_COL, PV_CAPACITY_COL]
    df[PV_INSTALLATION_COUNT_COL] = _to_numeric(df[PV_INSTALLATION_COUNT_COL])
    df[PV_CAPACITY_COL] = _to_numeric(df[PV_CAPACITY_COL])
    return df.dropna(subset=[PV_CAPACITY_COL]).copy()


def add_municipality_codes_to_pv_2024(
    pv_municipal_2024: pd.DataFrame,
    pv_installed_2022: pd.DataFrame,
) -> pd.DataFrame:
    """Add GM municipality codes to the 2024 municipal PV table by name matching."""
    out = pv_municipal_2024.copy()
    gm_rows = pv_installed_2022[
        pv_installed_2022["Codering_3"].astype("string").str.startswith("GM", na=False)
    ][["Codering_3", "Gemeentenaam_1"]].copy()
    gm_rows["Gemeentenaam_1"] = gm_rows["Gemeentenaam_1"].astype("string").str.strip()
    name_to_code = gm_rows.set_index("Gemeentenaam_1")["Codering_3"].to_dict()

    out["Codering_3"] = out["gm_naam"].map(name_to_code)
    missing = out["Codering_3"].isna()
    if missing.any():
        stripped_names = out.loc[missing, "gm_naam"].str.replace(
            r"\s*\(.*?\)\s*$",
            "",
            regex=True,
        ).str.strip()
        out.loc[missing, "Codering_3"] = stripped_names.map(name_to_code)

    return out


def _municipality_code_from_gwb(gwb_code: str) -> str:
    """Convert BU/WK/GM code to a GM municipality code."""
    code = str(gwb_code).strip()
    if code.startswith("GM"):
        return code
    if code.startswith("WK"):
        return "GM" + code[2:6]
    if code.startswith("BU"):
        return "GM" + code[2:6]
    raise ValueError(f"Unsupported CBS code format: {gwb_code!r}")


def estimate_pv_capacity_for_district(
    kwb_row: pd.Series,
    pv_installed_2022: pd.DataFrame,
    pv_municipal_2024: pd.DataFrame | None = None,
    kwb_df: pd.DataFrame | None = None,
    fallback_kwp_per_installation: float = 3.4,
) -> dict[str, float | int | str]:
    """
    Estimate installed residential PV capacity for one district.

    The method preserves the group member's useful assumption: use 2022
    district-level PV capacity as the spatial baseline, then scale it to 2024
    with the municipality-level 2024/2022 capacity ratio where available.
    """
    code = str(kwb_row.get("gwb_code", "")).strip()
    district_rows = pv_installed_2022[pv_installed_2022["Codering_3"].astype("string").str.strip() == code]

    if district_rows.empty:
        return _estimate_pv_from_municipal_fallback(
            kwb_row,
            pv_municipal_2024,
            kwb_df,
            fallback_kwp_per_installation=fallback_kwp_per_installation,
        )

    kwp_2022 = float(district_rows[PV_CAPACITY_COL].iloc[0])
    n_raw = district_rows[PV_INSTALLATION_COUNT_COL].iloc[0]
    scale = 1.0
    method = "district_2022"

    if pv_municipal_2024 is not None:
        gm_code = _municipality_code_from_gwb(code)
        gm_2022 = pv_installed_2022[pv_installed_2022["Codering_3"].astype("string").str.strip() == gm_code]
        gm_2024 = pv_municipal_2024[pv_municipal_2024["Codering_3"].astype("string").str.strip() == gm_code]

        if not gm_2022.empty and not gm_2024.empty:
            c_2022 = float(gm_2022[PV_CAPACITY_COL].iloc[0])
            c_2024 = float(gm_2024[PV_CAPACITY_COL].iloc[0])
            if c_2022 > 0 and not pd.isna(c_2024):
                scale = c_2024 / c_2022
                method = "district_2022_scaled_to_municipal_2024"

    installed_kwp = kwp_2022 * scale
    if pd.isna(n_raw) or float(n_raw) <= 0:
        n_installations = int(round(installed_kwp / fallback_kwp_per_installation))
    else:
        n_installations = int(round(float(n_raw) * scale))

    return {
        "district_code": code,
        "pv_capacity_MWp": installed_kwp / 1000.0,
        "pv_capacity_kWp": installed_kwp,
        "pv_installations": n_installations,
        "pv_capacity_method": method,
        "pv_capacity_scale_factor": scale,
    }


def _estimate_pv_from_municipal_fallback(
    kwb_row: pd.Series,
    pv_municipal_2024: pd.DataFrame | None,
    kwb_df: pd.DataFrame | None,
    fallback_kwp_per_installation: float,
) -> dict[str, float | int | str]:
    """Fallback for districts absent from the 2022 PV file."""
    code = str(kwb_row.get("gwb_code", "")).strip()
    if pv_municipal_2024 is None or kwb_df is None:
        return {
            "district_code": code,
            "pv_capacity_MWp": 0.0,
            "pv_capacity_kWp": 0.0,
            "pv_installations": 0,
            "pv_capacity_method": "missing_pv_data",
            "pv_capacity_scale_factor": 0.0,
        }

    municipality_name = str(kwb_row.get("gm_naam", "")).strip()
    municipality_rows = pv_municipal_2024[
        pv_municipal_2024["gm_naam"].astype("string").str.strip() == municipality_name
    ]
    if municipality_rows.empty:
        return {
            "district_code": code,
            "pv_capacity_MWp": 0.0,
            "pv_capacity_kWp": 0.0,
            "pv_installations": 0,
            "pv_capacity_method": "missing_municipal_pv_data",
            "pv_capacity_scale_factor": 0.0,
        }

    n_district = float(kwb_row.get("a_woning", 0) or 0)
    municipal_buurten = kwb_df[
        (kwb_df["gm_naam"].astype("string").str.strip() == municipality_name)
        & (kwb_df["recs"].astype("string").str.strip().str.casefold() == "buurt")
    ]
    n_municipal = float(municipal_buurten["a_woning"].sum())
    if n_municipal <= 0:
        return {
            "district_code": code,
            "pv_capacity_MWp": 0.0,
            "pv_capacity_kWp": 0.0,
            "pv_installations": 0,
            "pv_capacity_method": "missing_municipal_dwelling_count",
            "pv_capacity_scale_factor": 0.0,
        }

    share = n_district / n_municipal
    installed_kwp = float(municipality_rows[PV_CAPACITY_COL].iloc[0]) * share
    n_installations_raw = municipality_rows[PV_INSTALLATION_COUNT_COL].iloc[0]
    if pd.isna(n_installations_raw):
        n_installations = int(round(installed_kwp / fallback_kwp_per_installation))
    else:
        n_installations = int(round(float(n_installations_raw) * share))

    return {
        "district_code": code,
        "pv_capacity_MWp": installed_kwp / 1000.0,
        "pv_capacity_kWp": installed_kwp,
        "pv_installations": n_installations,
        "pv_capacity_method": "municipal_2024_dwelling_share_fallback",
        "pv_capacity_scale_factor": share,
    }


def load_pvgis_cache(
    data_source: str | Path,
    cache_name: str,
    relative_dir: str = "01_results/pv_cache",
) -> pd.DataFrame:
    """Load a cached PVGIS hourly profile with kW output per installed kWp."""
    file_name = cache_name if cache_name.endswith(".csv") else f"pvgis_cache_{cache_name}.csv"
    df = read_csv_from_source(data_source, f"{relative_dir}/{file_name}", sep=";")
    df = df.rename(columns={"time": "timestamp", "P": "pv_per_kwp_kW"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["pv_per_kwp_kW"] = _to_numeric(df["pv_per_kwp_kW"]).fillna(0.0)
    return df[["timestamp", "pv_per_kwp_kW"]].dropna(subset=["timestamp"])


def load_pvgis_cache_file(path: str | Path) -> pd.DataFrame:
    """Load a project-local cached PVGIS profile file."""
    cache_path = Path(path).expanduser().resolve()
    if not cache_path.exists():
        raise FileNotFoundError(f"PVGIS cache file not found: {cache_path}")

    df = pd.read_csv(cache_path, sep=";")
    df = df.rename(columns={"time": "timestamp", "P": "pv_per_kwp_kW"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["pv_per_kwp_kW"] = _to_numeric(df["pv_per_kwp_kW"]).fillna(0.0)
    return df[["timestamp", "pv_per_kwp_kW"]].dropna(subset=["timestamp"])


def save_pvgis_cache_file(profile_df: pd.DataFrame, path: str | Path) -> None:
    """Save a PVGIS profile in the same compact format as the group member cache."""
    cache_path = Path(path).expanduser().resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    out = profile_df.rename(columns={"timestamp": "time", "pv_per_kwp_kW": "P"})
    out[["time", "P"]].to_csv(cache_path, sep=";", index=False)


def load_buurt_coordinates(
    data_source: str | Path,
    relative_path: str = "datasets/buurt_coordinates.csv",
) -> pd.DataFrame:
    """Load buurt centroid coordinates used for PVGIS API calls."""
    try:
        df = read_csv_from_source(data_source, relative_path, sep=";")
    except FileNotFoundError:
        df = read_csv_from_source(data_source, "buurt_coordinates.csv", sep=";")

    required = {"gwb_code", "lat", "lon"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Coordinate table is missing columns: {sorted(missing)}")

    df["gwb_code"] = df["gwb_code"].astype("string").str.strip()
    df["lat"] = _to_numeric(df["lat"])
    df["lon"] = _to_numeric(df["lon"])
    return df.dropna(subset=["gwb_code", "lat", "lon"]).copy()


def resolve_area_coordinates(gwb_code: str, coordinates_df: pd.DataFrame) -> tuple[float, float]:
    """
    Resolve latitude/longitude for BU, WK, or GM CBS codes.

    BU codes are looked up directly. WK and GM coordinates are approximated by
    averaging the centroids of their underlying buurten, matching the group
    member's approach.
    """
    code = str(gwb_code).strip()
    coords = coordinates_df.copy()
    coords["gwb_code"] = coords["gwb_code"].astype("string").str.strip()

    if code.startswith("BU"):
        rows = coords[coords["gwb_code"] == code]
    elif code.startswith("WK"):
        rows = coords[coords["gwb_code"].str.startswith("BU" + code[2:], na=False)]
    elif code.startswith("GM"):
        rows = coords[coords["gwb_code"].str.startswith("BU" + code[2:], na=False)]
    else:
        raise ValueError(f"Unsupported CBS code format for coordinates: {gwb_code!r}")

    if rows.empty:
        raise ValueError(f"No coordinates found for {gwb_code!r}.")

    return float(rows["lat"].mean()), float(rows["lon"].mean())


def fetch_pvgis_hourly_profile(
    lat: float,
    lon: float,
    startyear: int = 2005,
    endyear: int = 2020,
    target_year: int = 2024,
    profile_year: int | None = None,
    loss_percent: float = 14,
    timeout_seconds: int = 30,
) -> pd.DataFrame:
    """
    Fetch a PVGIS hourly production profile for 1 kWp.

    Two modes, controlled by ``profile_year``:
      * ``None`` (default): fetch ``startyear``-``endyear`` (2005-2020) and
        AVERAGE them per (month, day, hour) into one representative "typical
        year" capacity-factor profile.
      * an ``int`` (e.g. 2018): fetch ONLY that single historical year, so the
        profile reflects that year's actual weather (a sunny or dull year).

    Either way the result is re-stamped onto ``target_year`` so it lines up with
    the demand profile. PVGIS returns power in W for a 1 kWp system; the output
    is kW per kWp, which multiplied by installed MWp gives MW.
    """
    # Single-year mode: ask PVGIS for just that one year (no cross-year average).
    if profile_year is not None:
        startyear = endyear = int(profile_year)

    query = urllib.parse.urlencode(
        {
            "lat": lat,
            "lon": lon,
            "peakpower": 1,
            "loss": loss_percent,
            "pvcalculation": 1,
            "outputformat": "json",
            "startyear": startyear,
            "endyear": endyear,
        }
    )
    url = f"https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?{query}"

    with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
        data = json.loads(response.read())

    records = data["outputs"]["hourly"]
    hourly = pd.DataFrame(records)[["time", "P"]]
    hourly["timestamp"] = pd.to_datetime(hourly["time"], format="%Y%m%d:%H%M", errors="coerce")
    hourly["pv_per_kwp_kW"] = _to_numeric(hourly["P"]) / 1000.0
    hourly = hourly.dropna(subset=["timestamp"])

    hourly["month"] = hourly["timestamp"].dt.month
    hourly["day"] = hourly["timestamp"].dt.day
    hourly["hour"] = hourly["timestamp"].dt.hour

    typical_year = (
        hourly.groupby(["month", "day", "hour"], as_index=False)["pv_per_kwp_kW"]
        .mean()
        .sort_values(["month", "day", "hour"])
    )
    typical_year["timestamp"] = pd.to_datetime(
        typical_year.apply(
            lambda row: (
                f"{target_year}-{int(row['month']):02d}-{int(row['day']):02d} "
                f"{int(row['hour']):02d}:00"
            ),
            axis=1,
        ),
        errors="coerce",
    )

    return typical_year[["timestamp", "pv_per_kwp_kW"]].dropna(subset=["timestamp"])


def build_hourly_pv_profile(
    timestamps: pd.Series | list[pd.Timestamp],
    pv_capacity_MWp: float,
    capacity_factor_df: pd.DataFrame | None = None,
    district_code: str | None = None,
    district_name: str | None = None,
    annual_yield_kwh_per_kwp: float = 900.0,
) -> pd.DataFrame:
    """
    Build an hourly PV generation profile in MW.

    If a PVGIS cache is supplied, ``pv_per_kwp_kW`` is multiplied by installed
    capacity. Since kW per kWp times MWp equals MW, the conversion is direct.
    If no cache is supplied, a simple bell-shaped profile is used as a clear
    placeholder and normalized to ``annual_yield_kwh_per_kwp``.
    """
    out = pd.DataFrame({"timestamp": pd.to_datetime(pd.Series(timestamps), errors="coerce")})
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")

    if capacity_factor_df is not None:
        cf = capacity_factor_df.copy()
        cf["timestamp"] = pd.to_datetime(cf["timestamp"], errors="coerce")
        cf = cf.dropna(subset=["timestamp"]).sort_values("timestamp")
        merged = out.merge(cf[["timestamp", "pv_per_kwp_kW"]], on="timestamp", how="left")
        merged["pv_per_kwp_kW"] = merged["pv_per_kwp_kW"].interpolate().fillna(0.0)
        out["pv_generation_MW"] = merged["pv_per_kwp_kW"].clip(lower=0.0) * pv_capacity_MWp
    else:
        out["pv_generation_MW"] = _bell_curve_pv_generation_MW(
            out["timestamp"],
            pv_capacity_MWp,
            annual_yield_kwh_per_kwp=annual_yield_kwh_per_kwp,
        )

    out["pv_capacity_MWp"] = pv_capacity_MWp
    if district_code is not None:
        out["district_code"] = district_code
    if district_name is not None:
        out["district_name"] = district_name

    ordered = ["timestamp", "district_code", "district_name", "pv_generation_MW", "pv_capacity_MWp"]
    return out[[col for col in ordered if col in out.columns]]


def _bell_curve_pv_generation_MW(
    timestamps: pd.Series,
    pv_capacity_MWp: float,
    annual_yield_kwh_per_kwp: float,
) -> pd.Series:
    """Create a simple hourly PV shape normalized to annual kWh per kWp."""
    ts = pd.to_datetime(timestamps)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    day = ts.dt.dayofyear
    daylight_shape = np.where((hour >= 6) & (hour <= 19), np.sin((hour - 6) * np.pi / 13) ** 2, 0.0)
    seasonal_shape = 0.5 + 0.5 * np.sin((day - 80) * 2 * np.pi / 365.0)
    pv_per_kwp_kW = daylight_shape * seasonal_shape
    total = pv_per_kwp_kW.sum()
    if total > 0:
        # For hourly data, sum(kW over 1h) gives annual kWh per installed kWp.
        pv_per_kwp_kW = pv_per_kwp_kW * annual_yield_kwh_per_kwp / total
    return pd.Series(pv_per_kwp_kW * pv_capacity_MWp, index=timestamps.index).clip(lower=0.0)
