from __future__ import annotations

from pathlib import Path
import re
import warnings

import geopandas as gpd
import pandas as pd


def normalize_cbs_code(series: pd.Series) -> pd.Series:
    """
    Normalize CBS area codes so Excel statistics can be joined to geometry.

    Handles common forms such as:
    - BU00340000
    - 2024BU00340000
    - bu00340000
    """
    normalized = series.astype("string").str.strip().str.upper()
    normalized = normalized.str.replace(r"\s+", "", regex=True)
    normalized = normalized.str.replace(".", "", regex=False)
    normalized = normalized.str.replace("-", "", regex=False)
    normalized = normalized.str.replace(r"^20\d{2}(BU|WK|GM)", r"\1", regex=True)
    normalized = normalized.replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA, "<NA>": pd.NA})
    return normalized


def detect_geometry_code_column(gdf: gpd.GeoDataFrame) -> str:
    """
    Detect the most likely CBS code column in a geometry GeoDataFrame.

    For buurt-level geometry, this should normally be `buurtcode` or
    `buurt_code`. Wijk and gemeente columns are included as fallbacks.
    """
    candidates = [
        "area_code",
        "buurt_code",
        "buurtcode",
        "wijk_code",
        "wijkcode",
        "municipality_code",
        "gemeentecode",
        "jrstatcode",
        "statcode",
        "code",
    ]

    lookup = {str(col).strip().lower(): col for col in gdf.columns}
    for candidate in candidates:
        if candidate in lookup:
            detected = lookup[candidate]
            print(f"Detected geometry code column: {detected}")
            return detected

    code_like = [col for col in gdf.columns if "code" in str(col).lower()]
    if code_like:
        detected = code_like[0]
        print(f"Detected geometry code column by fallback: {detected}")
        return detected

    raise ValueError("Could not detect a CBS code column in the geometry GeoDataFrame.")


def _detect_kwb_code_column(kwb_df: pd.DataFrame) -> str:
    """Detect the most useful CBS code column in the KWB statistics table."""
    for candidate in ["gwb_code", "gwb_code_8", "gwb_code_10"]:
        if candidate in kwb_df.columns:
            print(f"Detected KWB code column: {candidate}")
            return candidate
    raise ValueError("Could not find one of these KWB code columns: gwb_code, gwb_code_8, gwb_code_10.")


def merge_kwb_with_geometry(kwb_df: pd.DataFrame, geometry_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Merge cleaned CBS KWB statistics with CBS/PDOK geometry.

    The geometry is kept as the left table so the result remains a GeoDataFrame
    suitable for mapping and district selection.
    """
    if not isinstance(geometry_gdf, gpd.GeoDataFrame):
        raise TypeError("geometry_gdf must be a GeoDataFrame.")

    kwb_code_col = _detect_kwb_code_column(kwb_df)
    geometry_code_col = detect_geometry_code_column(geometry_gdf)

    kwb = kwb_df.copy()
    geometry = geometry_gdf.copy()

    kwb["_join_code"] = normalize_cbs_code(kwb[kwb_code_col])
    geometry["_join_code"] = normalize_cbs_code(geometry[geometry_code_col])

    kwb = kwb.dropna(subset=["_join_code"]).drop_duplicates(subset=["_join_code"])

    merged = geometry.merge(
        kwb,
        on="_join_code",
        how="left",
        suffixes=("_geom", ""),
        indicator=True,
    )

    matched = int((merged["_merge"] == "both").sum())
    unmatched_geometry = int((merged["_merge"] == "left_only").sum())

    print("Merge summary:")
    print(f"  Geometry rows: {len(geometry):,}")
    print(f"  KWB rows: {len(kwb):,}")
    print(f"  Matched geometry rows: {matched:,}")
    print(f"  Geometry rows without KWB statistics: {unmatched_geometry:,}")

    if unmatched_geometry:
        warnings.warn(
            f"{unmatched_geometry:,} geometry rows did not receive KWB statistics. "
            "Check whether the geometry layer and KWB statistics use the same region level/year.",
            stacklevel=2,
        )

    merged = merged.drop(columns=["_merge"])
    return gpd.GeoDataFrame(merged, geometry=geometry_gdf.geometry.name, crs=geometry_gdf.crs)


def save_merged_geopackage(gdf: gpd.GeoDataFrame, output_path: str | Path) -> None:
    """Save the merged CBS geometry/statistics model inputs to a GeoPackage."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("Expected a GeoDataFrame.")

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() != ".gpkg":
        raise ValueError("Merged spatial output should be a .gpkg file.")

    layer_name = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_")
    gdf.to_file(path, layer=layer_name, driver="GPKG", index=False)
    print(f"Saved merged GeoPackage to: {path}")
