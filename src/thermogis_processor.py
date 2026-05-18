from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from src.cbs_merge import detect_geometry_code_column
from src.config import CBS_BUURTEN_GPKG, THERMOGIS_PROCESSED_GPKG


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_AGG_METRICS: list[str] = ["thermal_power", "npv", "capex", "opex"]
DEFAULT_AGG_FUNCS:   list[str] = ["mean", "sum", "count"]

CRS_RD_NEW = "EPSG:28992"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _detect_code_name_cols(
    gdf: gpd.GeoDataFrame,
) -> tuple[str, str | None]:
    """
    Detect the buurt code and name columns in a CBS GeoDataFrame.

    Uses :func:`src.cbs_merge.detect_geometry_code_column` for the code
    column and falls back through a list of common name column candidates.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        A CBS buurt or wijk GeoDataFrame.

    Returns
    -------
    tuple[str, str | None]
        ``(code_col, name_col)``. ``name_col`` is ``None`` if not found.
    """
    code_col = detect_geometry_code_column(gdf)

    name_candidates = ["buurtnaam", "statnaam", "wijknaam", "regio", "area_name"]
    lookup = {str(c).strip().lower(): c for c in gdf.columns}
    name_col = next((lookup[c] for c in name_candidates if c in lookup), None)

    if name_col:
        print(f"Detected name column: {name_col}")
    else:
        print("Warning: no name column detected. Aggregation will use code only.")

    return code_col, name_col


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_buurten(
    path: str | Path | None = None,
    layer: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Load CBS buurt polygons from a local GeoPackage.

    Parameters
    ----------
    path : str | Path | None
        Path to the GeoPackage. Defaults to ``config.CBS_BUURTEN_GPKG``.
    layer : str | None
        Layer name to load. If ``None``, the first available layer is used
        and its name is printed so you can be explicit next time.

    Returns
    -------
    gpd.GeoDataFrame
        Buurt polygons in EPSG:28992.

    Raises
    ------
    FileNotFoundError
        If the GeoPackage does not exist at ``path``.
    ValueError
        If the requested ``layer`` is not present in the file.
    """
    import pyogrio

    gpkg_path = _as_path(path) if path is not None else CBS_BUURTEN_GPKG
    if not gpkg_path.exists():
        raise FileNotFoundError(
            f"CBS buurten GeoPackage not found:\n  {gpkg_path}\n"
            "Download the Wijk- en buurtkaart from:\n"
            "  https://www.cbs.nl/nl-nl/dossier/nederland-regionaal/"
            "geografische-data/wijk-en-buurtkaart\n"
            f"and place it at:\n  {gpkg_path}"
        )

    available = [row[0] for row in pyogrio.list_layers(gpkg_path)]
    print(f"Available layers in {gpkg_path.name}: {available}")

    if layer is None:
        layer = available[0]
        print(f"No layer specified — using: '{layer}'")
    elif layer not in available:
        raise ValueError(
            f"Layer '{layer}' not found in {gpkg_path.name}.\n"
            f"Available layers: {available}"
        )

    gdf = gpd.read_file(gpkg_path, layer=layer)

    if gdf.crs is None:
        gdf = gdf.set_crs(CRS_RD_NEW)
        print(f"No CRS found — assumed {CRS_RD_NEW}.")
    elif gdf.crs.to_epsg() != 28992:
        gdf = gdf.to_crs(CRS_RD_NEW)
        print(f"Reprojected to {CRS_RD_NEW}.")

    print(f"Loaded {len(gdf):,} buurten (layer: '{layer}', CRS: {gdf.crs})")
    return gdf


def cells_to_geodataframe(
    df: pd.DataFrame,
    crs: str = CRS_RD_NEW,
) -> gpd.GeoDataFrame:
    """
    Convert a flat DataFrame of ThermoGIS cell results to a point GeoDataFrame.

    The ``x`` and ``y`` columns are consumed into the geometry; all other
    columns are preserved as attributes.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ``x`` and ``y`` (RD New cell centre coordinates).
    crs : str
        CRS for the output. Defaults to EPSG:28992.

    Returns
    -------
    gpd.GeoDataFrame
        Point GeoDataFrame — ``x`` and ``y`` columns are dropped.

    Raises
    ------
    ValueError
        If ``x`` or ``y`` columns are missing.
    """
    if "x" not in df.columns or "y" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'x' and 'y' columns representing "
            "RD New cell centre coordinates."
        )
    geometry = [Point(x, y) for x, y in zip(df["x"], df["y"])]
    gdf = gpd.GeoDataFrame(df.drop(columns=["x", "y"]), geometry=geometry, crs=crs)
    print(f"Created point GeoDataFrame: {len(gdf):,} cells (CRS: {crs})")
    return gdf


def spatial_join_buurten(
    gdf_cells: gpd.GeoDataFrame,
    gdf_buurten: gpd.GeoDataFrame,
    how: str = "left",
) -> gpd.GeoDataFrame:
    """
    Assign each 1 km² grid cell point to its CBS buurt polygon.

    Parameters
    ----------
    gdf_cells : gpd.GeoDataFrame
        Point GeoDataFrame of simulation results.
    gdf_buurten : gpd.GeoDataFrame
        Polygon GeoDataFrame of CBS buurten in EPSG:28992.
    how : str
        Join type. ``'left'`` retains all cells, including those that fall
        outside any buurt polygon (e.g. offshore or border cells).

    Returns
    -------
    gpd.GeoDataFrame
        Cells with buurt code and name columns appended.
    """
    code_col, name_col = _detect_code_name_cols(gdf_buurten)
    keep_cols = [c for c in [code_col, name_col, "geometry"] if c]
    gdf_slim = gdf_buurten[keep_cols].copy()

    gdf_joined = gpd.sjoin(gdf_cells, gdf_slim, how=how, predicate="within")

    matched = gdf_joined["index_right"].notna().sum()
    unmatched = len(gdf_joined) - matched
    print(
        f"Spatial join complete: {matched:,} cells matched to a buurt, "
        f"{unmatched:,} unmatched (outside all polygons)"
    )
    return gdf_joined


def aggregate_per_buurt(
    gdf_joined: gpd.GeoDataFrame,
    gdf_buurten: gpd.GeoDataFrame,
    metrics: list[str] | None = None,
    agg_funcs: list[str] | None = None,
) -> gpd.GeoDataFrame:
    """
    Aggregate cell-level simulation results to CBS buurt polygons.

    For each metric the mean, sum, and count across all cells in the buurt
    are computed. The result is merged back onto the buurt polygon geometry.

    Parameters
    ----------
    gdf_joined : gpd.GeoDataFrame
        Output of :func:`spatial_join_buurten`.
    gdf_buurten : gpd.GeoDataFrame
        Original buurt polygon GeoDataFrame (provides geometry for output).
    metrics : list[str] | None
        Columns to aggregate. Defaults to ``DEFAULT_AGG_METRICS``
        (``thermal_power``, ``npv``, ``capex``, ``opex``).
    agg_funcs : list[str] | None
        Aggregation functions. Defaults to ``DEFAULT_AGG_FUNCS``
        (``mean``, ``sum``, ``count``).

    Returns
    -------
    gpd.GeoDataFrame
        Buurt polygons with aggregated metric columns, e.g.
        ``thermal_power_mean``, ``thermal_power_sum``, ``thermal_power_count``.

    Raises
    ------
    ValueError
        If none of the requested metrics are present in ``gdf_joined``.
    """
    if metrics is None:
        metrics = DEFAULT_AGG_METRICS
    if agg_funcs is None:
        agg_funcs = DEFAULT_AGG_FUNCS

    code_col, name_col = _detect_code_name_cols(gdf_buurten)
    group_cols = [c for c in [code_col, name_col] if c and c in gdf_joined.columns]

    available = [m for m in metrics if m in gdf_joined.columns]
    missing = [m for m in metrics if m not in gdf_joined.columns]
    if missing:
        print(f"Warning: metrics not found and skipped: {missing}")
    if not available:
        raise ValueError(
            f"None of the requested metrics {metrics} are present in the joined data.\n"
            f"Available columns: {list(gdf_joined.columns)}"
        )

    df_agg = (
        gdf_joined
        .dropna(subset=group_cols)
        .groupby(group_cols)[available]
        .agg(agg_funcs)
    )
    df_agg.columns = ["_".join(c) for c in df_agg.columns]
    df_agg = df_agg.reset_index()

    keep_buurt_cols = [c for c in [code_col, name_col, "geometry"] if c]
    gdf_out = gdf_buurten[keep_buurt_cols].merge(df_agg, on=group_cols, how="inner")

    print(f"Aggregated: {len(gdf_out):,} buurten contain at least one grid cell")
    return gdf_out


def process_formations(
    df_all: pd.DataFrame,
    gdf_buurten: gpd.GeoDataFrame,
    metrics: list[str] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Full pipeline: flatten cells → spatial join → aggregate per buurt.

    Convenience wrapper around :func:`cells_to_geodataframe`,
    :func:`spatial_join_buurten`, and :func:`aggregate_per_buurt`.

    Parameters
    ----------
    df_all : pd.DataFrame
        Best-per-location simulation results from
        ``thermogis_loader.stack_best_npv()``. Must contain ``x``, ``y``,
        and all metric columns.
    gdf_buurten : gpd.GeoDataFrame
        CBS buurt polygons from :func:`load_buurten`.
    metrics : list[str] | None
        Columns to aggregate. Defaults to ``DEFAULT_AGG_METRICS``.

    Returns
    -------
    tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]
        ``(gdf_cells, gdf_buurten_agg)`` — point GeoDataFrame of all cells
        and polygon GeoDataFrame of aggregated buurt results.
    """
    gdf_cells       = cells_to_geodataframe(df_all)
    gdf_joined      = spatial_join_buurten(gdf_cells, gdf_buurten)
    gdf_buurten_agg = aggregate_per_buurt(gdf_joined, gdf_buurten, metrics=metrics)
    return gdf_cells, gdf_buurten_agg


def save_results(
    gdf: gpd.GeoDataFrame,
    path: str | Path | None = None,
    layer: str = "thermogis_results",
) -> None:
    """
    Save a GeoDataFrame as a layer in a GeoPackage.

    If the file already exists, the layer is appended or replaced. Parent
    directories are created automatically.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        GeoDataFrame to save.
    path : str | Path | None
        Output GeoPackage path. Defaults to ``config.THERMOGIS_PROCESSED_GPKG``.
    layer : str
        Layer name within the GeoPackage.
    """
    out_path = _as_path(path) if path is not None else THERMOGIS_PROCESSED_GPKG
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="GPKG", layer=layer)
    print(f"Saved {len(gdf):,} rows → {out_path}  (layer: '{layer}')")
