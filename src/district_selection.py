from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

from src.cbs_merge import normalize_cbs_code


CODE_COLUMNS = [
    "gwb_code",
    "area_code",
    "buurt_code",
    "buurtcode",
    "wijk_code",
    "wijkcode",
    "_join_code",
]

NAME_COLUMNS = [
    "regio",
    "area_name",
    "buurt_name",
    "buurtnaam",
    "wijk_name",
    "wijknaam",
]


def load_model_inputs(path: str | Path) -> pd.DataFrame | gpd.GeoDataFrame:
    """
    Load prepared district model inputs from CSV, Parquet, GeoPackage, or GeoJSON.

    Use the GeoPackage when you want maps. Use the CSV when you only need the
    table values for modelling.
    """
    input_path = Path(path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Model input file not found: {input_path}")

    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(input_path, dtype={"gwb_code": "string"})
    elif suffix == ".parquet":
        df = pd.read_parquet(input_path)
    elif suffix in {".gpkg", ".geojson", ".json"}:
        df = gpd.read_file(input_path)
    else:
        raise ValueError(f"Unsupported model input format: {suffix}")

    print(f"Loaded model inputs: {input_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    return df


def _first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column that exists in the DataFrame."""
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def _preview_matches(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Create a compact preview for selection errors."""
    preview_columns = [
        col for col in ["gwb_code", "regio", "gm_naam", "recs", "a_woning", "a_hh"]
        if col in df.columns
    ]
    if not preview_columns:
        return df.head(max_rows).to_string(index=False)
    return df[preview_columns].head(max_rows).to_string(index=False)


def select_district(
    model_inputs: pd.DataFrame | gpd.GeoDataFrame,
    area_code: str | None = None,
    area_name: str | None = None,
    exact: bool = True,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """
    Select one district/buurt from the prepared model-input dataset.

    Prefer selecting by CBS code because names are not always unique.
    """
    if area_code is None and area_name is None:
        raise ValueError("Provide either area_code or area_name.")

    df = model_inputs
    mask = pd.Series(True, index=df.index, dtype=bool)

    if area_code is not None:
        code_col = _first_existing_column(df, CODE_COLUMNS)
        if code_col is None:
            raise ValueError(f"No code column found. Tried: {CODE_COLUMNS}")

        normalized_target = normalize_cbs_code(pd.Series([area_code])).iloc[0]
        normalized_codes = normalize_cbs_code(df[code_col])
        mask &= normalized_codes.eq(normalized_target)

    if area_name is not None:
        name_col = _first_existing_column(df, NAME_COLUMNS)
        if name_col is None:
            raise ValueError(f"No name column found. Tried: {NAME_COLUMNS}")

        values = df[name_col].astype("string").str.strip().str.casefold()
        target = str(area_name).strip().casefold()
        if exact:
            mask &= values.eq(target)
        else:
            mask &= values.str.contains(target, na=False)

    selected = df.loc[mask].copy()

    if selected.empty:
        raise ValueError(
            "No district matched the selection.\n"
            f"area_code={area_code!r}, area_name={area_name!r}, exact={exact}"
        )

    if len(selected) > 1:
        raise ValueError(
            "Selection returned multiple districts. Use a CBS code or refine the name.\n"
            f"area_code={area_code!r}, area_name={area_name!r}, exact={exact}\n"
            f"Matches:\n{_preview_matches(selected)}"
        )

    print("Selected district:")
    print(_preview_matches(selected, max_rows=1))
    return selected


def get_district_summary(selected_district: pd.DataFrame | gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Build a small summary table for the selected district.

    This is useful in notebooks to check that the selected district is the one
    you intended to model.
    """
    if len(selected_district) != 1:
        raise ValueError("Expected exactly one selected district.")

    row = selected_district.iloc[0]
    summary_items = {
        "CBS code": row.get("gwb_code", row.get("buurtcode", pd.NA)),
        "District name": row.get("regio", row.get("buurtnaam", pd.NA)),
        "Municipality": row.get("gm_naam", row.get("gemeentenaam", pd.NA)),
        "Region level": row.get("recs", pd.NA),
        "Dwellings": row.get("a_woning", pd.NA),
        "Households": row.get("a_hh", pd.NA),
        "Average household size": row.get("g_hhgro", pd.NA),
        "Apartments": row.get("n_apartment", pd.NA),
        "Terraced houses": row.get("n_terraced", pd.NA),
        "Corner houses": row.get("n_corner", pd.NA),
        "Semi-detached houses": row.get("n_semi_detached", pd.NA),
        "Detached houses": row.get("n_detached", pd.NA),
        "Average electricity delivery kWh": row.get("g_ele", pd.NA),
        "Average electricity feed-in kWh": row.get("g_ele_tr", pd.NA),
        "Average gas use m3": row.get("g_gas", pd.NA),
        "Dwellings with PV percent": row.get("p_won_zs", pd.NA),
        "Mainly electric heating percent": row.get("p_won_ev", pd.NA),
    }

    summary = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in summary_items.items()]
    )
    return summary


def get_context_areas(
    model_inputs_gdf: gpd.GeoDataFrame,
    selected_district: gpd.GeoDataFrame,
    buffer_meters: float = 1_000,
) -> gpd.GeoDataFrame:
    """Return nearby areas around the selected district for map context."""
    if not isinstance(model_inputs_gdf, gpd.GeoDataFrame):
        raise TypeError("model_inputs_gdf must be a GeoDataFrame.")
    if not isinstance(selected_district, gpd.GeoDataFrame):
        raise TypeError("selected_district must be a GeoDataFrame.")

    selected_geometry = selected_district.geometry.iloc[0]
    context_geometry = selected_geometry.buffer(buffer_meters)
    context = model_inputs_gdf.loc[model_inputs_gdf.intersects(context_geometry)].copy()

    if context.empty:
        context = selected_district.copy()

    return context


def plot_selected_district(
    model_inputs_gdf: gpd.GeoDataFrame,
    selected_district: gpd.GeoDataFrame,
    buffer_meters: float = 1_000,
    figsize: tuple[int, int] = (9, 8),
):
    """
    Plot a selected district with nearby areas for visual checking.

    The plot is meant for notebooks. It displays by default and does not save
    unless the notebook explicitly calls `plt.savefig`.
    """
    if len(selected_district) != 1:
        raise ValueError("Expected exactly one selected district.")

    context = get_context_areas(model_inputs_gdf, selected_district, buffer_meters=buffer_meters)

    row = selected_district.iloc[0]
    code = row.get("gwb_code", row.get("buurtcode", "unknown code"))
    name = row.get("regio", row.get("buurtnaam", "selected district"))
    municipality = row.get("gm_naam", row.get("gemeentenaam", ""))

    fig, ax = plt.subplots(figsize=figsize)

    context.plot(
        ax=ax,
        color="#ECEFF1",
        edgecolor="#FFFFFF",
        linewidth=0.6,
    )
    context.boundary.plot(
        ax=ax,
        color="#B0BEC5",
        linewidth=0.4,
    )
    selected_district.plot(
        ax=ax,
        color="#0072B2",
        edgecolor="#0B1F33",
        linewidth=1.6,
    )

    centroid = selected_district.geometry.iloc[0].representative_point()
    ax.annotate(
        f"{name}\n{code}",
        xy=(centroid.x, centroid.y),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=10,
        weight="bold",
        color="#0B1F33",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#90A4AE",
            "alpha": 0.95,
        },
    )

    title = f"Selected district: {name} ({code})"
    if pd.notna(municipality) and str(municipality).strip():
        title += f"\nMunicipality: {municipality}"

    ax.set_title(title, fontsize=13, pad=14)
    ax.set_axis_off()
    fig.tight_layout()

    return fig, ax
