from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geopandas as gpd

from shapely.geometry import box

from src.thermogis_loader import _VARIABLE_PATTERNS, load_grid

CELL_SIZE_M = 1000  # ThermoGIS grid resolution in metres


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Colour palette aligned with guidehouse-peakmodel conventions.
_COLOR_CONTEXT = "#ECEFF1"
_COLOR_EDGE    = "#B0BEC5"

# Human-readable labels and units for input variables.
_VARIABLE_LABELS: dict[str, tuple[str, str]] = {
    "depth":        ("Depth",         "m"),
    "thickness":    ("Thickness",     "m"),
    "porosity":     ("Porosity",      "fraction"),
    "permeability": ("Permeability",  "mD"),
    "temperature":  ("Temperature",   "°C"),
    "ntg":          ("Net-to-gross",  "–"),
}

# Human-readable labels, units, and default colourmap for result columns.
_RESULT_LABELS: dict[str, tuple[str, str, str]] = {
    "thermal_power": ("Heat pump power", "MW",      "inferno"),
    "capex":         ("CAPEX",           "M€",      "YlOrRd"),
    "opex":          ("OPEX",            "M€ yr⁻¹", "YlOrRd"),
    "npv":           ("NPV",             "M€",      "RdYlGn"),
    "depth":         ("Depth",           "m",       "viridis_r"),
    "temperature":   ("Temperature",     "°C",      "plasma"),
    "flow_rate":     ("Flow rate",       "m³ h⁻¹",  "Blues"),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _result_label(column: str) -> tuple[str, str, str]:
    """Return (label, unit, cmap) for a result column, with safe fallback."""
    return _RESULT_LABELS.get(column, (column, "", "viridis"))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_formation_inputs(
    hp_dir: str | Path,
    figsize: tuple[float, float] = (16, 10),
    cmap: str = "viridis",
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plot all six raw input grids for a single ThermoGIS formation.

    Parameters
    ----------
    hp_dir : str | Path
        Path to the scenario folder (e.g. ``.../Heat Pump``).
    figsize : tuple[float, float]
        Figure size in inches.
    cmap : str
        Matplotlib colormap applied to all six panels.

    Returns
    -------
    tuple[Figure, ndarray]
        Matplotlib figure and 2-D array of axes (shape 2 × 3).
    """
    hp_dir = _as_path(hp_dir)
    formation_name = hp_dir.parent.name

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(f"Input grids — {formation_name}", fontsize=13, fontweight="bold")

    for ax, variable in zip(axes.flat, _VARIABLE_LABELS):
        try:
            da = load_grid(hp_dir, variable)
        except FileNotFoundError:
            ax.set_title(f"{variable} (not found)")
            ax.axis("off")
            continue

        label, unit = _VARIABLE_LABELS[variable]
        img = ax.pcolormesh(
            da.x.values, da.y.values, da.values,
            cmap=cmap, shading="auto",
        )
        plt.colorbar(img, ax=ax, label=unit, fraction=0.046, pad=0.04)
        ax.set_title(label)
        ax.set_xlabel("RD X [m]")
        ax.set_ylabel("RD Y [m]")
        ax.ticklabel_format(style="sci", axis="both", scilimits=(3, 3))

    plt.tight_layout()
    return fig, axes


def plot_cells(
    df: pd.DataFrame,
    column: str,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 8),
    markersize: float = 4,
    buurten_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Scatter-map simulation results at cell level (one point per 1 km² cell).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns ``x``, ``y``, and ``column``.
    column : str
        Column to colour-encode (e.g. ``'thermal_power'``, ``'npv'``).
    title : str | None
        Plot title. Auto-generated from the column name if ``None``.
    figsize : tuple[float, float]
        Figure size in inches.
    markersize : float
        Scatter point size.
    buurten_gdf : GeoDataFrame | None
        Optional buurt polygons drawn as a grey context layer.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    label, unit, default_cmap = _result_label(column)
    auto_title = title or f"{label} per cell"

    fig, ax = plt.subplots(figsize=figsize)

    if buurten_gdf is not None:
        buurten_gdf.plot(
            ax=ax, color=_COLOR_CONTEXT, edgecolor=_COLOR_EDGE, linewidth=0.4
        )

    sc = ax.scatter(
        df["x"], df["y"],
        c=df[column], cmap=default_cmap,
        s=markersize, linewidths=0,
    )
    plt.colorbar(sc, ax=ax, label=f"{label} [{unit}]", shrink=0.7)

    ax.set_title(auto_title, fontweight="bold")
    ax.set_xlabel("RD X [m]")
    ax.set_ylabel("RD Y [m]")
    ax.ticklabel_format(style="sci", axis="both", scilimits=(3, 3))
    ax.set_aspect("equal")
    plt.tight_layout()
    return fig, ax


def plot_formation_comparison(
    df_all: pd.DataFrame,
    column: str = "thermal_power",
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Side-by-side scatter maps of one output variable for each formation.

    A shared colour scale is applied across all panels so formations are
    directly comparable.

    Parameters
    ----------
    df_all : pd.DataFrame
        Combined results from multiple formations. Must contain columns
        ``x``, ``y``, ``formation``, and ``column``.
    column : str
        Result column to map. Defaults to ``'thermal_power'``.
    figsize : tuple | None
        Figure size in inches. Auto-calculated if ``None``.

    Returns
    -------
    tuple[Figure, ndarray]
        Matplotlib figure and 2-D array of axes.
    """
    formations = df_all["formation"].unique()
    n = len(formations)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    if figsize is None:
        figsize = (6 * ncols, 5 * nrows)

    label, unit, default_cmap = _result_label(column)
    vmin = df_all[column].quantile(0.02)
    vmax = df_all[column].quantile(0.98)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    fig.suptitle(f"{label} per formation", fontsize=13, fontweight="bold")

    for ax, formation in zip(axes.flat, formations):
        sub = df_all[df_all["formation"] == formation]
        ax.scatter(
            sub["x"], sub["y"],
            c=sub[column], cmap=default_cmap, norm=norm,
            s=3, linewidths=0,
        )
        ax.set_title(formation, fontsize=9)
        ax.set_xlabel("RD X [m]")
        ax.set_ylabel("RD Y [m]")
        ax.ticklabel_format(style="sci", axis="both", scilimits=(3, 3))
        ax.set_aspect("equal")

    for ax in axes.flat[n:]:
        ax.set_visible(False)

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=default_cmap),
        ax=axes.flat[:n],
        label=f"{label} [{unit}]",
        shrink=0.6,
    )
    plt.tight_layout()
    return fig, axes


def plot_grid_cells(
    df: pd.DataFrame,
    column: str,
    buurt_gdf: gpd.GeoDataFrame | None = None,
    title: str | None = None,
    crs: str = "EPSG:28992",
    figsize: tuple[float, float] = (10, 8),
    cell_size_m: float = CELL_SIZE_M,
    edgecolor: str = "none",
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot ThermoGIS cells as filled 1 km x 1 km squares coloured by a result column.

    Each cell centre (x, y) is expanded into a square polygon of ``cell_size_m``
    so the map shows continuous coloured coverage rather than isolated dots.
    An optional buurt boundary is drawn on top for spatial context.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns ``x``, ``y``, and ``column``.
    column : str
        Result column to colour-encode (e.g. ``'thermal_power'``, ``'npv'``).
    buurt_gdf : GeoDataFrame | None
        Optional buurt polygon(s) drawn as a boundary overlay.
    title : str | None
        Plot title. Auto-generated if ``None``.
    crs : str
        Coordinate reference system. Defaults to EPSG:28992.
    figsize : tuple[float, float]
        Figure size in inches.
    cell_size_m : float
        Side length of each grid cell in metres. Defaults to 1000 m.
    edgecolor : str
        Edge colour for cell polygons. Defaults to ``'none'`` (no border).

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    half = cell_size_m / 2.0
    label, unit, default_cmap = _result_label(column)

    squares = [box(x - half, y - half, x + half, y + half)
               for x, y in zip(df["x"], df["y"])]
    gdf_squares = gpd.GeoDataFrame(df.copy(), geometry=squares, crs=crs)

    fig, ax = plt.subplots(figsize=figsize)

    gdf_squares.plot(
        column=column,
        ax=ax,
        cmap=default_cmap,
        edgecolor=edgecolor,
        legend=True,
        legend_kwds={"label": f"{label} [{unit}]", "shrink": 0.7},
    )

    if buurt_gdf is not None:
        buurt_gdf.boundary.plot(ax=ax, color="#0B1F33", linewidth=1.8)

    ax.set_title(title or f"{label} per 1 km cell", fontweight="bold")
    ax.set_xlabel("RD X [m]")
    ax.set_ylabel("RD Y [m]")
    ax.ticklabel_format(style="sci", axis="both", scilimits=(3, 3))
    ax.set_aspect("equal")
    plt.tight_layout()
    return fig, ax


def save_figure(
    fig: plt.Figure,
    path: str | Path,
    dpi: int = 150,
) -> None:
    """
    Save a figure to disk, creating parent directories as needed.

    Parameters
    ----------
    fig : Figure
        Matplotlib figure to save.
    path : str | Path
        Output file path. The suffix determines the format (.png, .pdf, etc.).
    dpi : int
        Resolution in dots per inch.
    """
    out = _as_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"Figure saved → {out}")
