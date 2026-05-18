from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.config import THERMOGIS_ATES_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maps variable names to keyword patterns used in the ATES NetCDF file stems.
ATES_VARIABLE_PATTERNS: dict[str, str] = {
    "depth":              "depth",
    "thickness":          "thickness",
    "porosity":           "porosity",
    "permeability":       "permeability",
    "temperature":        "temperature",
    "net_to_gross":       "net_to_gross",
    "flow_rate":          "flow_rate",
    "power":              "power_in_y15",
    "energy_produced":    "energy_produced_in_y15",
    "energy_stored":      "energy_stored_in_y15",
    "thermal_efficiency": "thermal_efficiency_in_y15",
}

# Human-readable labels and units for each ATES variable.
ATES_VARIABLE_LABELS: dict[str, tuple[str, str]] = {
    "depth":              ("Depth",                    "m"),
    "thickness":          ("Thickness",                "m"),
    "porosity":           ("Porosity",                 "fraction"),
    "permeability":       ("Permeability",             "mD"),
    "temperature":        ("Temperature",              "degC"),
    "net_to_gross":       ("Net-to-gross",             "-"),
    "flow_rate":          ("Flow rate",                "m3/h"),
    "power":              ("Thermal power (y15)",      "MW"),
    "energy_produced":    ("Energy produced (y15)",    "MWh/yr"),
    "energy_stored":      ("Energy stored (y15)",      "MWh/yr"),
    "thermal_efficiency": ("Thermal efficiency (y15)", "-"),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_ates_file(ates_dir: Path, variable: str) -> Path:
    if variable not in ATES_VARIABLE_PATTERNS:
        raise KeyError(
            f"Unknown ATES variable '{variable}'. "
            f"Choose from: {sorted(ATES_VARIABLE_PATTERNS)}"
        )
    pattern = ATES_VARIABLE_PATTERNS[variable]
    matches = sorted(ates_dir.glob(f"*{pattern}*.nc"))
    if not matches:
        raise FileNotFoundError(
            f"No NetCDF file matching '*{pattern}*.nc' in:\n  {ates_dir}"
        )
    return matches[0]


def _load_nc(path: Path) -> xr.DataArray:
    ds = xr.open_dataset(path)
    da = ds["data"].drop_vars(
        [v for v in ds["data"].coords if v not in ("x", "y")],
        errors="ignore",
    )
    return da


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_ates_grid(
    variable: str,
    ates_dir: str | Path | None = None,
) -> xr.DataArray:
    """
    Load a single HT-ATES variable grid.

    Parameters
    ----------
    variable : str
        One of the keys in ``ATES_VARIABLE_PATTERNS``.
    ates_dir : str | Path | None
        Path to the ATES folder. Defaults to ``config.THERMOGIS_ATES_DIR``.

    Returns
    -------
    xr.DataArray
        DataArray with dimensions ``(y, x)`` in EPSG:28992 coordinates.
    """
    ates_dir = Path(ates_dir) if ates_dir is not None else THERMOGIS_ATES_DIR
    path = _find_ates_file(ates_dir, variable)
    da = _load_nc(path)
    if variable == "porosity":
        da = da / 100.0
    return da


def load_ates_cells(
    ates_dir: str | Path | None = None,
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load all HT-ATES grids and flatten to a cell-level DataFrame.

    Only cells where ``power`` is non-NaN are included — these are the
    locations where HT-ATES is modelled as viable.

    Parameters
    ----------
    ates_dir : str | Path | None
        Path to the ATES folder. Defaults to ``config.THERMOGIS_ATES_DIR``.
    variables : list[str] | None
        Variables to load. Defaults to all variables in
        ``ATES_VARIABLE_PATTERNS``.

    Returns
    -------
    pd.DataFrame
        One row per valid cell. Columns: ``x``, ``y``, and one column per
        variable.
    """
    ates_dir = Path(ates_dir) if ates_dir is not None else THERMOGIS_ATES_DIR
    if variables is None:
        variables = list(ATES_VARIABLE_PATTERNS)

    # Use power grid to define valid (non-NaN) cells.
    power_da = load_ates_grid("power", ates_dir)
    xs, ys = power_da.x.values, power_da.y.values
    XX, YY = np.meshgrid(xs, ys)
    mask = ~np.isnan(power_da.values)

    data: dict[str, np.ndarray] = {"x": XX[mask], "y": YY[mask]}

    for var in variables:
        try:
            da = load_ates_grid(var, ates_dir)
            data[var] = da.values[mask]
        except FileNotFoundError:
            print(f"  Warning: '{var}' grid not found, skipped.")

    df = pd.DataFrame(data)
    print(f"Loaded {len(df):,} valid HT-ATES cells")
    return df
