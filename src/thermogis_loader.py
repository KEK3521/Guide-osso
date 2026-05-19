from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from src.config import THERMOGIS_RAW_DIR

# ---------------------------------------------------------------------------
# JVM setup — must run before `import pythermogis`.
# pythermogis tries to auto-download Corretto 17 on Apple Silicon, which
# fails. We point it at the already-installed Temurin 17 instead.
# ---------------------------------------------------------------------------
_spec = importlib.util.find_spec("pythermogis")
if _spec is not None:
    _pkg_root = Path(_spec.origin).parent
    _jvm17_link = _pkg_root / "resources" / "JVM17" / "jdk17"
    _temurin17 = Path("/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home")
    if not _jvm17_link.exists() and _temurin17.exists():
        _jvm17_link.parent.mkdir(parents=True, exist_ok=True)
        _jvm17_link.symlink_to(_temurin17)
        print(f"  JVM17 symlink created → {_temurin17}")

import pythermogis  # noqa: E402 — must follow JVM setup above
from pythermogis.aquifer import Aquifer
from pythermogis.doublet import ThermoGISDoublet
from pythermogis.settings import UTCSettings


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCENARIO_HEAT_PUMP = "Heat Pump"
SCENARIO_BASE_CASE = "BaseCase"
SCENARIO_STIMULATION = "Well Stimulation"
SCENARIO_STIM_HP = "Well Stimulation & Heat Pump"

# Maps internal variable names to filename keyword patterns used in ThermoGIS
# NetCDF file stems (matched as substrings).
_VARIABLE_PATTERNS: dict[str, str] = {
    "depth":        "depth",
    "thickness":    "thickness",
    "porosity":     "porosity",
    "permeability": "permeability",
    "temperature":  "temperature",
    "ntg":          "net_to_gross",
}

# Columns produced by simulate_formation / simulate_formations.
RESULT_COLUMNS: list[str] = [
    "thermal_power",
    "capex",
    "opex",
    "npv",
    "depth",
    "temperature",
    "flow_rate",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _find_variable_file(hp_dir: Path, variable: str) -> Path:
    """
    Find the NetCDF file for a given variable inside a scenario folder.

    Parameters
    ----------
    hp_dir : Path
        Path to a scenario folder (e.g. ``.../Heat Pump``).
    variable : str
        One of the keys in ``_VARIABLE_PATTERNS``.

    Returns
    -------
    Path
        Path to the first matching NetCDF file.

    Raises
    ------
    KeyError
        If ``variable`` is not a recognised variable name.
    FileNotFoundError
        If no matching file is found in ``hp_dir``.
    """
    if variable not in _VARIABLE_PATTERNS:
        raise KeyError(
            f"Unknown variable '{variable}'. "
            f"Choose from: {sorted(_VARIABLE_PATTERNS)}"
        )
    pattern = _VARIABLE_PATTERNS[variable]
    matches = sorted(hp_dir.glob(f"*{pattern}*.nc"))
    if not matches:
        raise FileNotFoundError(
            f"No NetCDF file matching '*{pattern}*.nc' in:\n  {hp_dir}"
        )
    return matches[0]


def _load_nc(path: Path) -> xr.DataArray:
    """Load the 'data' variable from a ThermoGIS NetCDF as a DataArray."""
    ds = xr.open_dataset(path)
    da = ds["data"].drop_vars(
        [v for v in ds["data"].coords if v not in ("x", "y")],
        errors="ignore",
    )
    return da


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_formations(
    data_dir: str | Path | None = None,
    scenario: str = SCENARIO_HEAT_PUMP,
) -> list[Path]:
    """
    Find all formation scenario folders under the ThermoGIS data directory.

    The ``0_Overview`` folder is excluded because it contains aggregate
    grids rather than individual formation inputs.

    Parameters
    ----------
    data_dir : str | Path | None
        Root of the ThermoGIS directory. Defaults to
        ``config.THERMOGIS_RAW_DIR``.
    scenario : str
        Scenario subfolder name. Defaults to ``'Heat Pump'``.

    Returns
    -------
    list[Path]
        Sorted list of paths to matching scenario folders.
    """
    root = _as_path(data_dir) if data_dir is not None else THERMOGIS_RAW_DIR
    folders = sorted(
        p for p in root.glob(f"*/*/{scenario}")
        if "0_Overview" not in str(p)
    )
    print(f"Found {len(folders)} formations for scenario '{scenario}':")
    for f in folders:
        print(f"  {f.parent.name}")
    return folders


def load_grid(hp_dir: str | Path, variable: str) -> xr.DataArray:
    """
    Load a single input variable grid from a ThermoGIS scenario folder.

    Porosity is automatically converted from percentage (0–100) to
    fraction (0–1) as required by ``pythermogis.Aquifer``.

    Parameters
    ----------
    hp_dir : str | Path
        Path to the scenario folder (e.g. ``.../Heat Pump``).
    variable : str
        Variable to load. One of: ``depth``, ``thickness``, ``porosity``,
        ``permeability``, ``temperature``, ``ntg``.

    Returns
    -------
    xr.DataArray
        DataArray with dimensions ``(y, x)`` in EPSG:28992 coordinates,
        1 km cell spacing.
    """
    hp_dir = _as_path(hp_dir)
    nc_path = _find_variable_file(hp_dir, variable)
    da = _load_nc(nc_path)
    if variable == "porosity":
        da = da / 100.0  # stored as % in ThermoGIS; Aquifer expects 0–1
    return da


def simulate_formation(
    hp_dir: str | Path,
    settings: UTCSettings | None = None,
) -> pd.DataFrame:
    """
    Run a deterministic doublet simulation for one ThermoGIS formation.

    Loads all six required input grids, constructs an ``Aquifer``, runs
    ``ThermoGISDoublet.simulate()``, and flattens the results to a
    DataFrame containing only valid (non-NaN) cells.

    Parameters
    ----------
    hp_dir : str | Path
        Path to the scenario folder (e.g. ``.../Heat Pump``).
    settings : UTCSettings | None
        Simulation settings. Defaults to ``UTCSettings(use_heatpump=True)``.

    Returns
    -------
    pd.DataFrame
        One row per valid cell. Columns: ``x``, ``y``, ``formation``,
        ``thermal_power``, ``capex``, ``opex``, ``npv``, ``depth``,
        ``temperature``, ``flow_rate``.
    """
    hp_dir = _as_path(hp_dir)
    formation_name = hp_dir.parent.name

    if settings is None:
        settings = UTCSettings(use_heatpump=True)

    depth_da     = load_grid(hp_dir, "depth")
    thickness    = load_grid(hp_dir, "thickness")
    porosity     = load_grid(hp_dir, "porosity")
    permeability = load_grid(hp_dir, "permeability")
    temperature  = load_grid(hp_dir, "temperature")
    ntg          = load_grid(hp_dir, "ntg")

    aquifer = Aquifer(
        depth=depth_da,
        thickness=thickness,
        porosity=porosity,
        permeability=permeability,
        temperature=temperature,
        ntg=ntg,
    )
    results = ThermoGISDoublet(aquifer, settings).simulate(mask_value=np.nan)
    ds_r = results.to_dataset()

    xs, ys = depth_da.x.values, depth_da.y.values
    XX, YY = np.meshgrid(xs, ys)
    mask = ~np.isnan(depth_da.values) & ~np.isnan(ds_r["npv"].values)

    return pd.DataFrame({
        "x"             : XX[mask],
        "y"             : YY[mask],
        "formation"     : formation_name,
        "thermal_power" : ds_r["heat_pump_power"].values[mask],
        "capex"         : ds_r["capex"].values[mask],
        "opex"          : ds_r["opex"].values[mask],
        "npv"           : ds_r["npv"].values[mask],
        "depth"         : depth_da.values[mask],
        "temperature"   : temperature.values[mask],
        "flow_rate"     : ds_r["flow_rate"].values[mask],
    })


def simulate_formations(
    formation_paths: Iterable[str | Path],
    settings: UTCSettings | None = None,
) -> pd.DataFrame:
    """
    Run doublet simulations across multiple formations and concatenate results.

    Parameters
    ----------
    formation_paths : iterable of str | Path
        Scenario folder paths, e.g. from :func:`list_formations`.
    settings : UTCSettings | None
        Shared settings for all formations. Defaults to
        ``UTCSettings(use_heatpump=True)``.

    Returns
    -------
    pd.DataFrame
        All valid cells from all formations. Includes a ``formation``
        column identifying the source.
    """
    frames: list[pd.DataFrame] = []
    for path in formation_paths:
        name = Path(path).parent.name
        print(f"  Simulating {name} …", end=" ", flush=True)
        df = simulate_formation(path, settings=settings)
        frames.append(df)
        print(f"{len(df):,} valid cells")

    if not frames:
        raise ValueError(
            "No formations were simulated. Check that formation_paths is not empty."
        )

    df_all = pd.concat(frames, ignore_index=True)
    print(f"\nTotal : {len(df_all):,} cells across {len(frames)} formations")
    return df_all


def stack_best_npv(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    Select the formation with the highest NPV at each grid cell location.

    Where multiple formations overlap at the same (x, y) coordinate —
    which is geologically normal — only the row with the maximum NPV is
    kept. This represents the formation you would actually develop.

    Parameters
    ----------
    df_all : pd.DataFrame
        Combined results from :func:`simulate_formations`. Must contain
        columns ``x``, ``y``, and ``npv``.

    Returns
    -------
    pd.DataFrame
        One row per unique (x, y) location.
    """
    df_best = (
        df_all
        .sort_values("npv", ascending=False)
        .drop_duplicates(subset=["x", "y"], keep="first")
        .reset_index(drop=True)
    )
    print(f"Best-per-location cells : {len(df_best):,}")
    print("Formation breakdown:")
    print(df_best["formation"].value_counts().to_string())
    return df_best
