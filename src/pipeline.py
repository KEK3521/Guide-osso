from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from battery_cost_model import (
    calculate_modular_community_battery_costs,
    calculate_home_battery_costs,
    capital_recovery_factor,
    estimate_annual_grid_charged_electricity,
)
from battery_dispatch_model import prepare_baseline_profile, save_dispatch_profile
from battery_plotting import save_battery_dispatch_plots
from battery_sizing_model import (
    build_battery_sizing_summary_table,
    run_battery_sizing_for_scenario,
    run_modular_community_battery_sizing,
)
from config import (
    BATTERY_LIFETIME_YR,
    BASELINE_EXCEEDANCE_CSV,
    BUURT_COORDINATES_CSV,
    DWELLING_ENERGY_BY_TYPE_CSV,
    COMMUNITY_BATTERY_MAX_MODULES_PER_BASE_UNIT,
    COMMUNITY_BATTERY_PARAMETERS_CSV,
    ELECTRICITY_PRICE_EUR_PER_MWH,
    EXCEEDANCE_REFERENCE_PERCENTILE,
    HOME_BATTERY_AGGREGATOR_AVAILABLE_FRACTION,
    HOME_BATTERY_PARAMETERS_CSV,
    HTATES_BUFFER_M,
    HTATES_BASE_CAPEX_EUR,
    HTATES_CONTINGENCY_FRACTION,
    HTATES_COP_CH,
    HTATES_COP_REF,
    HTATES_LIFETIME_YR,
    HTATES_N_WELLS,
    HTATES_OPEX_BASE_EUR_PER_YEAR,
    HTATES_OPEX_EUR_PER_KW_PER_YEAR,
    HTATES_PUMP_THERMAL_TO_ELECTRICITY_RATIO,
    HTATES_VARIABLE_CAPEX_EUR_PER_KW,
    KWB_MODEL_INPUTS_CSV,
    KWB_MODEL_INPUTS_GPKG,
    NEDU_LOADPROFILES_CSV,
    OUTPUT_FIGURES_DIR,
    OUTPUT_TABLES_DIR,
    PV_INSTALLED_2022_CSV,
    PV_MUNICIPAL_2024_CSV,
    PV_PROFILE_YEAR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    PROJECT_WACC,
    SELECTED_AREA_CODE,
)
from demand_profile_loader import (
    build_hourly_demand_profile_from_nedu,
    estimate_annual_demand_kwh,
    load_dwelling_energy_table,
    load_kwb_model_inputs,
    load_nedu_profiles,
    select_region_from_kwb,
)

ProgressCallback = Callable[[int, int, str], None]
from district_selection import load_model_inputs, select_district
from exceedance_model import (
    calculate_exceedance,
    calculate_net_load,
    calculate_percentile_limits,
    save_baseline_exceedance_plots,
    summarize_annual_exceedance,
)
from htates_cost_model import (
    calculate_htates_costs_thermogis,
    estimate_htates_auxiliary_pump_electricity,
)
from htates_sizing import (
    charging_profile_to_annual_injected_volume,
    compute_demand_capacity,
    compute_geological_power,
    thermal_power_to_flow_capacity,
)
from pv_model import (
    add_municipality_codes_to_pv_2024,
    build_hourly_pv_profile,
    estimate_pv_capacity_for_district,
    fetch_pvgis_hourly_profile,
    load_buurt_coordinates,
    load_pv_installed_table,
    load_pv_municipal_2024_table,
    load_pvgis_cache_file,
    resolve_area_coordinates,
    save_pvgis_cache_file,
)
from thermogis_ates_loader import load_ates_cells
from thermogis_processor import cells_to_geodataframe


TIMESTEP_HOURS = 1.0


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime settings for the command-line pipeline."""

    output_dir: Path = PROJECT_ROOT / "outputs"
    no_plots: bool = False
    area_code: str | None = SELECTED_AREA_CODE

    @property
    def results_dir(self) -> Path:
        return self.output_dir / "results"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"


def _ensure_dirs(config: PipelineConfig) -> None:
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _require_file(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}:\n  {path}\n"
            "Run the upstream notebook or data-preparation step that creates this file."
        )
    return path


def _save_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(val) for val in value]
    return value


def _normalize_area_code(area_code: str | None) -> str:
    code = str(area_code or SELECTED_AREA_CODE or "").strip().upper()
    if not code:
        raise ValueError("No area code provided. Use --area-code BU... or set SELECTED_AREA_CODE.")
    if not (code.startswith("BU") or code.startswith("WK") or code.startswith("GM")):
        raise ValueError(f"Unsupported CBS area code: {area_code!r}")
    return code


def _buurt_prefix_for_area(area_code: str) -> str:
    """Return the BU-code prefix that belongs to a BU, WK, or GM code."""
    code = _normalize_area_code(area_code)
    if code.startswith("BU"):
        return code
    if code.startswith("WK"):
        return "BU" + code[2:]
    if code.startswith("GM"):
        return "BU" + code[2:]
    raise ValueError(f"Unsupported CBS area code: {area_code!r}")


def _weighted_average(values: pd.Series, weights: pd.Series) -> float:
    """Return a numeric weighted average, ignoring missing values."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    numeric_weights = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    mask = numeric_values.notna() & numeric_weights.gt(0)
    if not mask.any():
        return float(numeric_values.mean()) if numeric_values.notna().any() else float("nan")
    return float(np.average(numeric_values[mask], weights=numeric_weights[mask]))


def _aggregate_kwb_buurten_to_area(
    kwb_df: pd.DataFrame,
    area_code: str,
) -> pd.Series:
    """
    Aggregate buurt-level KWB rows to a synthetic wijk/gemeente row.

    The processed project input currently stores BU rows. For WK/GM model runs,
    counts are summed and percentage/average indicators are dwelling-weighted.
    """
    code = _normalize_area_code(area_code)
    prefix = _buurt_prefix_for_area(code)
    matches = kwb_df[
        kwb_df["gwb_code"].astype("string").str.strip().str.startswith(prefix, na=False)
    ].copy()
    if matches.empty:
        raise ValueError(
            "No underlying buurten were found for the selected area. "
            f"area_code={area_code!r}, expected BU prefix={prefix!r}"
        )

    weights = pd.to_numeric(matches.get("a_woning", pd.Series(1.0, index=matches.index)), errors="coerce")
    weights = weights.fillna(0.0)
    out: dict[str, Any] = {}
    first = matches.iloc[0]
    out["gwb_code"] = code
    out["regio"] = f"{'Wijk' if code.startswith('WK') else 'Gemeente'} {code}"
    out["gm_naam"] = (
        str(first.get("gm_naam", "")).strip()
        if matches["gm_naam"].astype("string").nunique(dropna=True) == 1
        else "multiple municipalities"
    )
    out["recs"] = "Wijk" if code.startswith("WK") else "Gemeente"

    sum_columns = {
        "a_inw",
        "a_man",
        "a_vrouw",
        "a_00_14",
        "a_15_24",
        "a_25_44",
        "a_45_64",
        "a_65_oo",
        "a_hh",
        "a_woning",
        "n_apartment",
        "n_terraced",
        "n_corner",
        "n_semi_detached",
        "n_detached",
    }
    for col in matches.columns:
        if col in out or col == "geometry":
            continue
        if col in {"gwb_code", "regio", "gm_naam", "recs"}:
            continue
        numeric = pd.to_numeric(matches[col], errors="coerce")
        if numeric.notna().any():
            if col in sum_columns or col.startswith("a_") or col.startswith("n_"):
                out[col] = float(numeric.fillna(0.0).sum())
            elif col.startswith("p_") or col.startswith("g_"):
                out[col] = _weighted_average(numeric, weights)
            else:
                out[col] = _weighted_average(numeric, weights)
        else:
            values = matches[col].dropna().astype(str).str.strip()
            out[col] = values.iloc[0] if not values.empty else pd.NA

    print(
        f"  Aggregated {len(matches)} buurten into {code}: "
        f"{out.get('a_woning', 0):.0f} dwellings, {out.get('a_hh', 0):.0f} households"
    )
    return pd.Series(out)


def _select_kwb_area(kwb_df: pd.DataFrame, area_code: str) -> pd.Series:
    """Select a BU row or aggregate BU rows for WK/GM model runs."""
    code = _normalize_area_code(area_code)
    if code.startswith("BU"):
        return select_region_from_kwb(
            kwb_df,
            district_code=code,
            region_level="Buurt",
        )
    return _aggregate_kwb_buurten_to_area(kwb_df, code)


def _estimate_annual_demand_for_area(
    kwb_df: pd.DataFrame,
    kwb_row: pd.Series,
    energy_df: pd.DataFrame,
    area_code: str,
) -> tuple[float, float, pd.DataFrame]:
    """Estimate demand for BU directly or sum underlying BU estimates for WK/GM."""
    code = _normalize_area_code(area_code)
    if code.startswith("BU"):
        return estimate_annual_demand_kwh(kwb_row, energy_df=energy_df)

    prefix = _buurt_prefix_for_area(code)
    buurt_rows = kwb_df[
        kwb_df["gwb_code"].astype("string").str.strip().str.startswith(prefix, na=False)
    ].copy()
    if buurt_rows.empty:
        raise ValueError(f"No underlying buurten found for demand aggregation: {code}")

    total_kwh = 0.0
    breakdown_frames: list[pd.DataFrame] = []
    for _, buurt_row in buurt_rows.iterrows():
        buurt_total, _, buurt_breakdown = estimate_annual_demand_kwh(
            buurt_row,
            energy_df=energy_df,
        )
        total_kwh += buurt_total
        buurt_breakdown = buurt_breakdown.copy()
        buurt_breakdown["source_buurt_code"] = str(buurt_row.get("gwb_code", ""))
        buurt_breakdown["source_buurt_name"] = str(buurt_row.get("regio", ""))
        breakdown_frames.append(buurt_breakdown)

    n_dwellings = float(kwb_row.get("a_woning", 0) or 0)
    avg_kwh = total_kwh / n_dwellings if n_dwellings > 0 else float("nan")
    breakdown = pd.concat(breakdown_frames, ignore_index=True)
    return float(total_kwh), float(avg_kwh), breakdown


def _pv_profile_mode_label(pv_profile_year: int | None) -> str:
    return "average 2005-2020" if pv_profile_year is None else f"year {int(pv_profile_year)}"


def _pv_profile_cache_suffix(pv_profile_year: int | None) -> str:
    return "" if pv_profile_year is None else f"_{int(pv_profile_year)}"


def _build_hourly_profile_for_area(
    area_code: str,
    pv_profile_year: int | None = PV_PROFILE_YEAR,
) -> pd.DataFrame:
    """Build the hourly demand/PV profile for one CBS area code."""
    print(f"  Building hourly profile for {area_code}")
    kwb_df = load_kwb_model_inputs(KWB_MODEL_INPUTS_CSV)
    kwb_row = _select_kwb_area(kwb_df, area_code)
    district_name = str(kwb_row.get("regio", "selected district")).strip()

    energy_df = load_dwelling_energy_table(
        DWELLING_ENERGY_BY_TYPE_CSV,
        relative_path=DWELLING_ENERGY_BY_TYPE_CSV.name,
    )
    annual_demand_kWh, _, demand_breakdown = _estimate_annual_demand_for_area(
        kwb_df,
        kwb_row,
        energy_df,
        area_code,
    )
    demand_breakdown.to_csv(
        OUTPUT_TABLES_DIR / f"demand_archetype_breakdown_{area_code}.csv",
        index=False,
    )

    nedu_df = load_nedu_profiles(
        NEDU_LOADPROFILES_CSV,
        relative_path=NEDU_LOADPROFILES_CSV.name,
    )
    demand = build_hourly_demand_profile_from_nedu(
        nedu_df,
        annual_demand_kWh=annual_demand_kWh,
        district_code=area_code,
        district_name=district_name,
    )

    pv_installed_2022 = load_pv_installed_table(
        PV_INSTALLED_2022_CSV,
        relative_path=PV_INSTALLED_2022_CSV.name,
    )
    pv_municipal_raw = load_pv_municipal_2024_table(
        PV_MUNICIPAL_2024_CSV,
        relative_path=PV_MUNICIPAL_2024_CSV.name,
    )
    pv_municipal_2024 = add_municipality_codes_to_pv_2024(
        pv_municipal_raw,
        pv_installed_2022,
    )
    pv_capacity = estimate_pv_capacity_for_district(
        kwb_row,
        pv_installed_2022=pv_installed_2022,
        pv_municipal_2024=pv_municipal_2024,
        kwb_df=kwb_df,
    )

    coordinates = load_buurt_coordinates(
        BUURT_COORDINATES_CSV,
        relative_path=BUURT_COORDINATES_CSV.name,
    )
    lat, lon = resolve_area_coordinates(area_code, coordinates)
    pv_cache_suffix = _pv_profile_cache_suffix(pv_profile_year)
    pv_mode_label = _pv_profile_mode_label(pv_profile_year)
    cache_path = PROCESSED_DATA_DIR / "pv_cache" / f"pvgis_cache_{area_code}{pv_cache_suffix}.csv"
    if cache_path.exists():
        print(f"  Using cached PVGIS profile ({pv_mode_label}): {cache_path}")
        pvgis_profile = load_pvgis_cache_file(cache_path)
    else:
        print(
            "  PVGIS cache not found. Fetching a new PVGIS profile "
            f"({pv_mode_label}) for {area_code} ({lat:.5f}, {lon:.5f})."
        )
        pvgis_profile = fetch_pvgis_hourly_profile(
            lat=lat,
            lon=lon,
            target_year=2024,
            profile_year=pv_profile_year,
        )
        save_pvgis_cache_file(pvgis_profile, cache_path)
        print(f"  Saved PVGIS cache: {cache_path}")

    pv = build_hourly_pv_profile(
        timestamps=demand["timestamp"],
        pv_capacity_MWp=float(pv_capacity["pv_capacity_MWp"]),
        capacity_factor_df=pvgis_profile,
        district_code=area_code,
        district_name=district_name,
    )
    profile = demand.merge(
        pv[["timestamp", "pv_generation_MW", "pv_capacity_MWp"]],
        on="timestamp",
        how="left",
    )
    profile["pv_generation_MW"] = profile["pv_generation_MW"].fillna(0.0)
    profile["n_dwellings"] = float(kwb_row.get("a_woning", np.nan))
    profile["n_households"] = float(kwb_row.get("a_hh", np.nan))
    profile["pv_profile_year"] = "average_2005_2020" if pv_profile_year is None else int(pv_profile_year)
    profile["pv_profile_source"] = f"pvgis:{pv_mode_label}"

    profile_path = PROCESSED_DATA_DIR / "hourly_demand_pv_profile.csv"
    profile.to_csv(profile_path, index=False)
    profile.to_csv(PROCESSED_DATA_DIR / f"hourly_demand_pv_profile_{area_code}.csv", index=False)
    profile.to_csv(
        PROCESSED_DATA_DIR / f"hourly_demand_pv_profile_{area_code}{pv_cache_suffix}.csv",
        index=False,
    )
    demand.to_csv(PROCESSED_DATA_DIR / "demand_profile.csv", index=False)
    pv.to_csv(PROCESSED_DATA_DIR / "pv_profile.csv", index=False)
    print(
        f"  Demand: {profile['demand_MW'].sum():.1f} MWh/year; "
        f"PV capacity: {pv_capacity['pv_capacity_MWp']:.3f} MWp "
        f"({pv_capacity['pv_capacity_method']})"
    )
    return profile


def _require_scipy_optimizer() -> None:
    """
    Require SciPy for command-line battery sizing.

    The battery dispatch module has a rule-based fallback for explanation and
    development, but the report/base-case results use the rolling-horizon linear
    optimization path. The CLI should fail loudly rather than produce different
    sizing results from a minimal Python runtime.
    """
    try:
        import scipy.optimize  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "SciPy is required for command-line battery sizing so the optimized "
            "dispatch is used. Activate the project environment first:\n"
            "  conda activate guidehouse-peakmodel\n"
            "Then rerun the command."
        ) from exc


def _district_metadata(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "district_code": str(
            df["district_code"].iloc[0]
            if "district_code" in df.columns
            else SELECTED_AREA_CODE
        ),
        "district_name": str(
            df["district_name"].iloc[0]
            if "district_name" in df.columns
            else "selected district"
        ),
        "n_dwellings": float(
            df["n_dwellings"].iloc[0]
            if "n_dwellings" in df.columns
            else np.nan
        ),
        "n_households": float(
            df["n_households"].iloc[0]
            if "n_households" in df.columns
            else np.nan
        ),
    }


def _summarize_after_net_load(
    df: pd.DataFrame,
    after_col: str,
    tolerance_MW: float = 0.001,
) -> dict[str, float | int | bool]:
    required = [
        "import_limit_MW",
        "export_limit_MW",
        "import_exceedance_MW",
        "export_exceedance_MW",
        "total_exceedance_MW",
        after_col,
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for dispatch summary: {missing}")

    import_limit = float(df["import_limit_MW"].iloc[0])
    export_limit = float(df["export_limit_MW"].iloc[0])
    net_after = pd.to_numeric(df[after_col], errors="coerce")
    if net_after.isna().any():
        raise ValueError(f"{after_col} contains missing values.")

    import_after = net_after.clip(lower=0.0)
    export_after = (-net_after).clip(lower=0.0)
    import_ex_after = (import_after - import_limit).clip(lower=0.0)
    export_ex_after = (export_after - export_limit).clip(lower=0.0)
    total_ex_after = import_ex_after + export_ex_after

    baseline_import = float(df["import_exceedance_MW"].sum() * TIMESTEP_HOURS)
    baseline_export = float(df["export_exceedance_MW"].sum() * TIMESTEP_HOURS)
    baseline_total = float(df["total_exceedance_MW"].sum() * TIMESTEP_HOURS)
    residual_import = float(import_ex_after.sum() * TIMESTEP_HOURS)
    residual_export = float(export_ex_after.sum() * TIMESTEP_HOURS)
    residual_total = float(total_ex_after.sum() * TIMESTEP_HOURS)

    baseline_critical_hours = int(
        (df["import_exceedance_MW"] > tolerance_MW).sum()
        + (df["export_exceedance_MW"] > tolerance_MW).sum()
    )
    residual_critical_hours = int(
        (import_ex_after > tolerance_MW).sum()
        + (export_ex_after > tolerance_MW).sum()
    )

    return {
        "annual_baseline_import_exceedance_MWh": baseline_import,
        "annual_baseline_export_exceedance_MWh": baseline_export,
        "annual_baseline_total_exceedance_MWh": baseline_total,
        "annual_residual_import_exceedance_MWh": residual_import,
        "annual_residual_export_exceedance_MWh": residual_export,
        "annual_residual_total_exceedance_MWh": residual_total,
        "annual_import_relief_MWh": baseline_import - residual_import,
        "annual_export_relief_MWh": baseline_export - residual_export,
        "annual_total_relief_MWh": baseline_total - residual_total,
        "max_import_exceedance_after_MW": float(import_ex_after.max()),
        "max_export_exceedance_after_MW": float(export_ex_after.max()),
        "n_import_exceedance_hours_after": int((import_ex_after > tolerance_MW).sum()),
        "n_export_exceedance_hours_after": int((export_ex_after > tolerance_MW).sum()),
        "critical_hours_reduced": baseline_critical_hours - residual_critical_hours,
        "import_target_met": bool(import_ex_after.max() <= tolerance_MW),
        "export_target_met": bool(export_ex_after.max() <= tolerance_MW),
        "both_targets_met": bool(
            import_ex_after.max() <= tolerance_MW
            and export_ex_after.max() <= tolerance_MW
        ),
    }


def _kpi_row(
    technology: str,
    cost: dict[str, Any] | pd.Series,
    relief: dict[str, Any] | pd.Series,
    sizing: str,
    required_units: int | str | None = None,
) -> dict[str, Any]:
    cost_dict = cost.to_dict() if isinstance(cost, pd.Series) else dict(cost)
    relief_dict = relief.to_dict() if isinstance(relief, pd.Series) else dict(relief)

    annualized_cost = float(cost_dict["total_annualized_cost_eur_per_year"])
    annualized_capex = float(cost_dict["annualized_capex_eur_per_year"])
    annual_opex = float(cost_dict["annual_opex_eur_per_year"])
    total_relief = float(relief_dict["annual_total_relief_MWh"])
    lcer = annualized_cost / total_relief if total_relief > 0 else float("nan")
    n_dwellings = float(cost_dict.get("n_dwellings", relief_dict.get("n_dwellings", np.nan)))
    cost_per_dwelling = (
        annualized_cost / n_dwellings
        if np.isfinite(n_dwellings) and n_dwellings > 0
        else float("nan")
    )

    return {
        "technology": technology,
        "required_units": required_units,
        "sizing_basis": sizing,
        "total_annualized_cost_eur_per_year": annualized_cost,
        "annualized_capex_eur_per_year": annualized_capex,
        "annual_opex_eur_per_year": annual_opex,
        "total_exceedance_relief_mwh_per_year": total_relief,
        "import_exceedance_relief_mwh_per_year": float(
            relief_dict["annual_import_relief_MWh"]
        ),
        "export_exceedance_relief_mwh_per_year": float(
            relief_dict["annual_export_relief_MWh"]
        ),
        "residual_import_exceedance_mwh_per_year": float(
            relief_dict["annual_residual_import_exceedance_MWh"]
        ),
        "residual_export_exceedance_mwh_per_year": float(
            relief_dict["annual_residual_export_exceedance_MWh"]
        ),
        "critical_hours_reduced": int(relief_dict["critical_hours_reduced"]),
        "lcer_eur_per_mwh": lcer,
        "n_dwellings": n_dwellings,
        "annualized_cost_per_dwelling_eur_per_year": cost_per_dwelling,
        "capex_share_percent": (
            annualized_capex / annualized_cost * 100.0
            if annualized_cost > 0
            else float("nan")
        ),
        "opex_share_percent": (
            annual_opex / annualized_cost * 100.0
            if annualized_cost > 0
            else float("nan")
        ),
        "import_target_met": bool(relief_dict["import_target_met"]),
        "export_target_met": bool(relief_dict["export_target_met"]),
        "both_targets_met": bool(relief_dict["both_targets_met"]),
    }


@lru_cache(maxsize=16)
def _select_htates_geology_for_area(area_code: str) -> dict[str, float | int]:
    """Clip ThermoGIS ATES cells to the selected buurt plus buffer."""
    try:
        import geopandas as gpd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "geopandas is required for HT-ATES area selection. "
            "Activate the guidehouse-peakmodel environment."
        ) from exc

    model_inputs = load_model_inputs(KWB_MODEL_INPUTS_GPKG)
    selected = _select_area_geometry(model_inputs, area_code)
    if selected.crs is None:
        selected = selected.set_crs("EPSG:28992")
    elif selected.crs.to_epsg() != 28992:
        selected = selected.to_crs("EPSG:28992")

    df_ates = load_ates_cells()
    df_ates["P_geology_MW"] = compute_geological_power(df_ates)
    gdf_cells = cells_to_geodataframe(df_ates)
    buurt_buffer = selected.copy()
    buurt_buffer["geometry"] = selected.geometry.buffer(HTATES_BUFFER_M)
    gdf_area = gpd.sjoin(gdf_cells, buurt_buffer[["geometry"]], how="inner", predicate="within")
    valid = gdf_area[gdf_area["P_geology_MW"] > 0].copy()
    if valid.empty:
        raise ValueError(
            f"No usable HT-ATES ThermoGIS cells found for {area_code} within "
            f"the {HTATES_BUFFER_M:g} m buffer."
        )

    return {
        "n_cells": int(len(valid)),
        "P_geology_single_MW": float(valid["P_geology_MW"].mean()),
        "E_geology_single_MWh_per_year": float(valid["energy_produced"].mean()),
        "Vdot_geology_mean_m3_per_h": float(valid["flow_rate"].mean()),
        "well_depth_m": float(valid["depth"].mean()),
    }


def _select_area_geometry(
    model_inputs: pd.DataFrame,
    area_code: str,
) -> pd.DataFrame:
    """Select BU geometry or dissolve BU geometries to a WK/GM geometry."""
    code = _normalize_area_code(area_code)
    if code.startswith("BU"):
        return select_district(model_inputs, area_code=code)

    try:
        import geopandas as gpd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "geopandas is required for aggregated WK/GM geometry selection."
        ) from exc

    prefix = _buurt_prefix_for_area(code)
    matches = model_inputs[
        model_inputs["gwb_code"].astype("string").str.strip().str.startswith(prefix, na=False)
    ].copy()
    if matches.empty:
        raise ValueError(
            "No underlying buurt geometries were found for the selected area. "
            f"area_code={area_code!r}, expected BU prefix={prefix!r}"
        )

    geometry = matches.geometry.union_all() if hasattr(matches.geometry, "union_all") else matches.geometry.unary_union
    row = matches.iloc[[0]].copy()
    row["gwb_code"] = code
    row["regio"] = f"{'Wijk' if code.startswith('WK') else 'Gemeente'} {code}"
    row["recs"] = "Wijk" if code.startswith("WK") else "Gemeente"
    row["a_woning"] = pd.to_numeric(matches.get("a_woning"), errors="coerce").fillna(0.0).sum()
    row["a_hh"] = pd.to_numeric(matches.get("a_hh"), errors="coerce").fillna(0.0).sum()
    row["geometry"] = geometry
    selected = gpd.GeoDataFrame(row, geometry="geometry", crs=getattr(model_inputs, "crs", None))
    print("Selected aggregated area:")
    preview_cols = [col for col in ["gwb_code", "regio", "gm_naam", "recs", "a_woning", "a_hh"] if col in selected.columns]
    print(selected[preview_cols].to_string(index=False))
    return selected


def _simulate_htates_dispatch(
    baseline_profile: pd.DataFrame,
    p_th_installed_MW: float,
    e_season_MWh: float,
    import_limit_MW: float,
    export_limit_MW: float,
    cop_ref: float = HTATES_COP_REF,
    cop_ch: float = HTATES_COP_CH,
) -> pd.DataFrame:
    """Simulate the steady-state HT-ATES dispatch used in notebook 07."""
    net_load = baseline_profile["net_load_MW"].to_numpy(dtype=float)
    p_ch_el_max = p_th_installed_MW / cop_ch

    def run_one_year(initial_soc_recovered_th_MWh: float):
        soc_recovered = float(np.clip(initial_soc_recovered_th_MWh, 0.0, e_season_MWh))
        net_after = np.array(net_load, copy=True)
        discharge_el = np.zeros(len(net_load))
        charge_el = np.zeros(len(net_load))
        soc = np.zeros(len(net_load))
        e_injected_total = 0.0

        for i, net in enumerate(net_load):
            if net > import_limit_MW:
                import_exceedance = net - import_limit_MW
                p_dis_th = min(p_th_installed_MW, soc_recovered)
                p_el_save = p_dis_th / cop_ref
                actual_save = min(import_exceedance, p_el_save)
                discharge_el[i] = actual_save
                net_after[i] = net - actual_save
                soc_recovered -= actual_save * cop_ref
            elif net < -export_limit_MW:
                export_exceedance = -export_limit_MW - net
                actual_charge = min(export_exceedance, p_ch_el_max)
                charge_el[i] = actual_charge
                net_after[i] = net + actual_charge
                th_injected = actual_charge * cop_ch
                e_injected_total += th_injected
                # Export-side injection relieves grid exceedance at that hour.
                # Recoverable seasonal storage remains capped at E_season.
                soc_recovered = min(e_season_MWh, soc_recovered + th_injected)
            else:
                net_after[i] = net

            soc_recovered = max(0.0, min(e_season_MWh, soc_recovered))
            soc[i] = soc_recovered

        return net_after, discharge_el, charge_el, soc, e_injected_total

    y1 = run_one_year(0.0)
    soc_final_y1 = float(y1[3][-1])
    net_after, discharge_el, charge_el, soc, e_injected_total = run_one_year(soc_final_y1)

    out = baseline_profile.copy()
    out["net_load_after_ates_MW"] = net_after
    out["htates_discharge_el_MW"] = discharge_el
    out["htates_charge_el_MW"] = charge_el
    out["htates_discharge_th_MW"] = discharge_el * cop_ref
    out["htates_charge_th_MW"] = charge_el * cop_ch
    # Backward-compatible column name used by notebook 08.
    out["htates_charge_th_MWth"] = out["htates_charge_th_MW"]
    out["htates_discharge_th_MWth"] = out["htates_discharge_th_MW"]
    out["soc_MWh"] = soc
    out["import_after_htates_MW"] = out["net_load_after_ates_MW"].clip(lower=0.0)
    out["export_after_htates_MW"] = (-out["net_load_after_ates_MW"]).clip(lower=0.0)
    out["import_exceedance_after_MW"] = (
        out["import_after_htates_MW"] - import_limit_MW
    ).clip(lower=0.0)
    out["export_exceedance_after_MW"] = (
        out["export_after_htates_MW"] - export_limit_MW
    ).clip(lower=0.0)
    out["total_exceedance_after_MW"] = (
        out["import_exceedance_after_MW"] + out["export_exceedance_after_MW"]
    )
    out.attrs["E_injected_total_MWh_th_per_year"] = float(e_injected_total)
    return out


def _htates_unavailable_outputs(
    area_code: str,
    metadata: dict[str, Any],
    baseline_profile: pd.DataFrame,
    config: PipelineConfig,
    reason: str,
    geology: dict[str, float | int] | None = None,
    p_th_max: float = 0.0,
    e_season: float = 0.0,
    cop_ref: float = HTATES_COP_REF,
    cop_ch: float = HTATES_COP_CH,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return zero-effect HT-ATES outputs when the selected area is infeasible."""
    print(f"  HT-ATES not possible for {area_code}: {reason}")

    dispatch = baseline_profile.copy()
    dispatch["net_load_after_ates_MW"] = dispatch["net_load_MW"]
    dispatch["htates_discharge_el_MW"] = 0.0
    dispatch["htates_charge_el_MW"] = 0.0
    dispatch["htates_discharge_th_MW"] = 0.0
    dispatch["htates_charge_th_MW"] = 0.0
    dispatch["htates_charge_th_MWth"] = 0.0
    dispatch["htates_discharge_th_MWth"] = 0.0
    dispatch["soc_MWh"] = 0.0
    dispatch["import_after_htates_MW"] = dispatch["import_MW"]
    dispatch["export_after_htates_MW"] = dispatch["export_MW"]
    dispatch["import_exceedance_after_MW"] = dispatch["import_exceedance_MW"]
    dispatch["export_exceedance_after_MW"] = dispatch["export_exceedance_MW"]
    dispatch["total_exceedance_after_MW"] = dispatch["total_exceedance_MW"]
    dispatch.attrs["E_injected_total_MWh_th_per_year"] = 0.0

    geology = geology or {}
    sizing = pd.DataFrame(
        [
            {
                **metadata,
                "htates_feasible": False,
                "htates_infeasible_reason": reason,
                "P_th_max_MW": float(max(p_th_max, 0.0)),
                "E_season_MWh": float(max(e_season, 0.0)),
                "P_geology_single_MW": float(geology.get("P_geology_single_MW", 0.0)),
                "E_geology_single_MWh_per_year": float(
                    geology.get("E_geology_single_MWh_per_year", 0.0)
                ),
                "Vdot_geology_mean_m3_per_h": float(
                    geology.get("Vdot_geology_mean_m3_per_h", 0.0)
                ),
                "well_depth_m": float(geology.get("well_depth_m", 0.0)),
                "Vdot_max_m3_per_h": 0.0,
                "V_inj_ann_m3_per_year": 0.0,
                "E_injected_total_MWh_th_per_year": 0.0,
                "annual_import_relief_MWh_el": 0.0,
                "annual_export_relief_MWh_el": 0.0,
                "soc_drift_MWh": 0.0,
                "soc_balance_check": "not_applicable",
                "n_thermogis_cells": int(geology.get("n_cells", 0)),
                "cop_ref": float(cop_ref),
                "cop_ch": float(cop_ch),
            }
        ]
    )

    cost = {
        **metadata,
        "technology": "htates",
        "htates_feasible": False,
        "htates_infeasible_reason": reason,
        "required_units": 0,
        "sizing_basis": "HT-ATES not feasible for selected area",
        "well_depth_m": float(geology.get("well_depth_m", 0.0)),
        "installed_capacity_MW": 0.0,
        "installed_capacity_kW": 0.0,
        "annual_pump_electricity_MWh": 0.0,
        "annual_charged_thermal_MWh": 0.0,
        "annual_discharged_thermal_MWh": 0.0,
        "annual_thermal_energy_moved_MWh": 0.0,
        "thermal_to_pump_electricity_ratio_MWhth_per_MWhe": (
            HTATES_PUMP_THERMAL_TO_ELECTRICITY_RATIO
        ),
        "n_wells": 0,
        "lifetime_years": HTATES_LIFETIME_YR,
        "wacc": PROJECT_WACC,
        "crf": capital_recovery_factor(PROJECT_WACC, HTATES_LIFETIME_YR),
        "total_capex_eur": 0.0,
        "annualized_capex_eur_per_year": 0.0,
        "fixed_opex_eur_per_year": 0.0,
        "electricity_opex_eur_per_year": 0.0,
        "annual_opex_eur_per_year": 0.0,
        "total_annualized_cost_eur_per_year": 0.0,
        "electricity_price_eur_per_MWh": ELECTRICITY_PRICE_EUR_PER_MWH,
    }
    dispatch_summary_df = pd.DataFrame(
        [_summarize_after_net_load(dispatch, "net_load_after_ates_MW")]
    )
    cost_df = pd.DataFrame([cost])

    if write_outputs:
        sizing.to_csv(OUTPUT_TABLES_DIR / "htates_sizing_summary.csv", index=False)
        dispatch.to_csv(PROCESSED_DATA_DIR / "htates_dispatch_profile.csv", index=False)
        cost_df.to_csv(OUTPUT_TABLES_DIR / "htates_cost_summary.csv", index=False)
        _save_csv(cost_df, config.results_dir / "htates_cost_summary.csv")
        _save_csv(sizing, config.results_dir / "htates_sizing_summary.csv")
        _save_csv(dispatch, config.results_dir / "htates_dispatch_profile.csv")
    return sizing, dispatch_summary_df, cost_df


def _run_htates_for_area(
    area_code: str,
    metadata: dict[str, Any],
    baseline_profile: pd.DataFrame,
    config: PipelineConfig,
    cop_ref: float = HTATES_COP_REF,
    cop_ch: float = HTATES_COP_CH,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run HT-ATES sizing, dispatch, and cost calculation for one area."""
    try:
        geology = _select_htates_geology_for_area(area_code)
    except ValueError as exc:
        return _htates_unavailable_outputs(
            area_code,
            metadata,
            baseline_profile,
            config,
            reason=str(exc),
            cop_ref=cop_ref,
            cop_ch=cop_ch,
            write_outputs=write_outputs,
        )
    p_demand_dis, e_demand, _ = compute_demand_capacity(
        baseline_profile["import_exceedance_MW"],
        baseline_profile["timestamp"],
        cop_ref=cop_ref,
    )
    p_demand_ch = float(baseline_profile["export_exceedance_MW"].max()) * cop_ch
    p_demand = max(p_demand_dis, p_demand_ch)
    p_th_max = min(float(geology["P_geology_single_MW"]), p_demand)
    e_season = min(float(geology["E_geology_single_MWh_per_year"]), e_demand)
    if p_th_max <= 0 or e_season <= 0:
        return _htates_unavailable_outputs(
            area_code,
            metadata,
            baseline_profile,
            config,
            reason=(
                "HT-ATES sizing produced non-positive usable capacity "
                f"(P={p_th_max:.4g} MWth, E={e_season:.4g} MWhth)."
            ),
            geology=geology,
            p_th_max=p_th_max,
            e_season=e_season,
            cop_ref=cop_ref,
            cop_ch=cop_ch,
            write_outputs=write_outputs,
        )

    dispatch = _simulate_htates_dispatch(
        baseline_profile,
        p_th_installed_MW=p_th_max,
        e_season_MWh=e_season,
        import_limit_MW=float(baseline_profile["import_limit_MW"].iloc[0]),
        export_limit_MW=float(baseline_profile["export_limit_MW"].iloc[0]),
        cop_ref=cop_ref,
        cop_ch=cop_ch,
    )
    vdot_max = thermal_power_to_flow_capacity(p_th_max)
    v_inj_ann = charging_profile_to_annual_injected_volume(
        dispatch["htates_charge_th_MW"],
        timestep_h=TIMESTEP_HOURS,
    )
    annual_charged_th = float(dispatch["htates_charge_th_MW"].sum() * TIMESTEP_HOURS)
    annual_discharged_th = float(dispatch["htates_discharge_th_MW"].sum() * TIMESTEP_HOURS)
    pump = estimate_htates_auxiliary_pump_electricity(
        annual_charged_thermal_MWh=annual_charged_th,
        annual_discharged_thermal_MWh=annual_discharged_th,
    )
    cost = calculate_htates_costs_thermogis(
        well_depth_m=float(geology["well_depth_m"]),
        installed_capacity_MW=p_th_max,
        annual_pump_electricity_MWh=pump["annual_pump_electricity_MWh"],
    )
    cost.update(metadata)
    cost["required_units"] = 1
    cost["sizing_basis"] = "single demand-capped HT-ATES doublet"
    cost.update(pump)

    soc_drift = float(dispatch["soc_MWh"].iloc[-1] - dispatch["soc_MWh"].iloc[0])
    sizing = pd.DataFrame(
        [
            {
                **metadata,
                "P_th_max_MW": p_th_max,
                "E_season_MWh": e_season,
                "P_geology_single_MW": float(geology["P_geology_single_MW"]),
                "E_geology_single_MWh_per_year": float(
                    geology["E_geology_single_MWh_per_year"]
                ),
                "Vdot_geology_mean_m3_per_h": float(
                    geology["Vdot_geology_mean_m3_per_h"]
                ),
                "well_depth_m": float(geology["well_depth_m"]),
                "Vdot_max_m3_per_h": vdot_max,
                "V_inj_ann_m3_per_year": v_inj_ann,
                "E_injected_total_MWh_th_per_year": float(
                    dispatch.attrs.get("E_injected_total_MWh_th_per_year", annual_charged_th)
                ),
                "annual_import_relief_MWh_el": float(
                    baseline_profile["import_exceedance_MW"].sum()
                    - dispatch["import_exceedance_after_MW"].sum()
                ),
                "annual_export_relief_MWh_el": float(
                    baseline_profile["export_exceedance_MW"].sum()
                    - dispatch["export_exceedance_after_MW"].sum()
                ),
                "soc_drift_MWh": soc_drift,
                "soc_balance_check": "passed"
                if abs(soc_drift) <= 0.05 * e_season
                else "FAILED",
                "n_thermogis_cells": int(geology["n_cells"]),
                "cop_ref": float(cop_ref),
                "cop_ch": float(cop_ch),
            }
        ]
    )

    dispatch_summary = _summarize_after_net_load(dispatch, "net_load_after_ates_MW")
    dispatch_summary_df = pd.DataFrame([dispatch_summary])
    cost_df = pd.DataFrame([cost])

    if write_outputs:
        sizing.to_csv(OUTPUT_TABLES_DIR / "htates_sizing_summary.csv", index=False)
        dispatch.to_csv(PROCESSED_DATA_DIR / "htates_dispatch_profile.csv", index=False)
        cost_df.to_csv(OUTPUT_TABLES_DIR / "htates_cost_summary.csv", index=False)
        _save_csv(cost_df, config.results_dir / "htates_cost_summary.csv")
        _save_csv(sizing, config.results_dir / "htates_sizing_summary.csv")
        _save_csv(dispatch, config.results_dir / "htates_dispatch_profile.csv")
    return sizing, dispatch_summary_df, cost_df


def _run_plots_safely(
    make_plots,
    label: str,
) -> list[Path]:
    try:
        return make_plots()
    except (Exception, SystemExit) as exc:  # pragma: no cover - depends on local matplotlib setup.
        print(f"  Warning: skipped {label} plots because plotting failed: {exc}")
        return []


def _save_htates_dispatch_plots(dispatch: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save standard dispatch figures for HT-ATES using the storage plotting helper."""
    if "net_load_after_ates_MW" not in dispatch.columns:
        raise ValueError("HT-ATES dispatch profile is missing net_load_after_ates_MW.")
    plot_df = dispatch.copy()
    plot_df["net_load_after_battery_MW"] = plot_df["net_load_after_ates_MW"]
    return save_battery_dispatch_plots(
        plot_df,
        output_dir,
        "htates_dispatch",
        "HT-ATES",
        storage_label="HT-ATES",
    )


def run_base_case(
    output_dir: str | Path = PROJECT_ROOT / "outputs",
    no_plots: bool = False,
    area_code: str | None = SELECTED_AREA_CODE,
    pv_profile_year: int | None = PV_PROFILE_YEAR,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run the base-case grid exceedance relief pipeline from processed inputs."""
    def report_base_progress(done: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(done, 13, message)

    report_base_progress(0, "Preparing base-case run")
    selected_area_code = _normalize_area_code(area_code)
    config = PipelineConfig(
        output_dir=Path(output_dir),
        no_plots=no_plots,
        area_code=selected_area_code,
    )
    _ensure_dirs(config)

    print("1/6 Building hourly district demand and PV profile")
    report_base_progress(1, "Building hourly demand and PV profile")
    hourly_profile = _build_hourly_profile_for_area(
        selected_area_code,
        pv_profile_year=pv_profile_year,
    )
    metadata = _district_metadata(hourly_profile)
    report_base_progress(2, "Hourly profile ready")

    print("2/6 Calculating fixed baseline import/export limits and exceedance")
    report_base_progress(3, "Calculating baseline limits and exceedance")
    baseline_profile, baseline_summary = prepare_baseline_profile(
        hourly_profile,
        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
        timestep_hours=TIMESTEP_HOURS,
    )
    baseline_profile.to_csv(BASELINE_EXCEEDANCE_CSV, index=False)
    _save_csv(baseline_profile, config.results_dir / "baseline_exceedance_profile.csv")
    _save_csv(baseline_summary, config.results_dir / "baseline_exceedance.csv")
    report_base_progress(4, "Baseline exceedance saved")

    if not config.no_plots:
        _run_plots_safely(
            lambda: save_baseline_exceedance_plots(
                baseline_profile,
                config.figures_dir,
            ),
            "baseline exceedance",
        )

    print("3/6 Running aggregated home battery sizing and dispatch")
    report_base_progress(5, "Running aggregated home battery sizing and dispatch")
    _require_scipy_optimizer()
    home_result = run_battery_sizing_for_scenario(
        baseline_profile,
        HOME_BATTERY_PARAMETERS_CSV,
        scenario_name="home_battery_5kwh",
        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
        available_capacity_fraction=HOME_BATTERY_AGGREGATOR_AVAILABLE_FRACTION,
    )
    home_summary = home_result["summary"]
    home_dispatch = home_result["best_dispatch"]
    home_dispatch_path = save_dispatch_profile(
        home_dispatch,
        PROCESSED_DATA_DIR / "home_battery_5kwh_dispatch_profile.csv",
    )
    _save_csv(home_dispatch, config.results_dir / home_dispatch_path.name)
    _save_csv(home_summary, config.results_dir / "home_battery_sizing_summary.csv")
    report_base_progress(6, "Aggregated home battery results ready")

    if not config.no_plots:
        _run_plots_safely(
            lambda: save_battery_dispatch_plots(
                home_dispatch,
                config.figures_dir,
                "home_battery_5kwh",
                "Aggregated home batteries",
            ),
            "home battery",
        )

    print("4/6 Running modular community battery sizing and dispatch")
    report_base_progress(7, "Running modular community battery sizing and dispatch")
    community_result = run_modular_community_battery_sizing(
        baseline_profile,
        COMMUNITY_BATTERY_PARAMETERS_CSV,
        max_modules_per_base_unit=COMMUNITY_BATTERY_MAX_MODULES_PER_BASE_UNIT,
        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
    )
    community_summary = community_result["summary"]
    community_dispatch = community_result["best_dispatch"]
    community_dispatch_path = save_dispatch_profile(
        community_dispatch,
        PROCESSED_DATA_DIR / "community_battery_modular_dispatch_profile.csv",
    )
    # Compatibility file used by older notebooks.
    community_dispatch.to_csv(
        PROCESSED_DATA_DIR / "community_battery_800kwh_dispatch_profile.csv",
        index=False,
    )
    _save_csv(community_dispatch, config.results_dir / community_dispatch_path.name)
    _save_csv(
        community_result["candidate_history"],
        config.results_dir / "community_battery_modular_candidate_history.csv",
    )
    _save_csv(
        community_summary,
        config.results_dir / "community_battery_modular_results.csv",
    )
    report_base_progress(8, "Community battery results ready")

    if not config.no_plots:
        _run_plots_safely(
            lambda: save_battery_dispatch_plots(
                community_dispatch,
                config.figures_dir,
                "community_battery_modular",
                "Modular community battery",
            ),
            "community battery",
        )

    print("5/6 Calculating technology costs and KPI results")
    report_base_progress(9, "Calculating costs and KPIs")
    battery_sizing_summary = build_battery_sizing_summary_table(
        [home_result, community_result]
    )
    _save_csv(battery_sizing_summary, config.results_dir / "battery_sizing_summary.csv")

    home_units = int(home_summary["required_units_both_targets"].iloc[0])
    home_grid_charged = estimate_annual_grid_charged_electricity(home_dispatch)
    home_cost = calculate_home_battery_costs(
        n_units=home_units,
        annual_grid_charged_electricity_MWh=home_grid_charged,
    )
    home_cost.update(metadata)
    home_cost["required_units"] = home_units
    home_cost["sizing_basis"] = "required 5 kWh / 2.5 kW home battery units"
    home_cost_df = pd.DataFrame([home_cost])

    community_cost_df = community_summary[
        [
            col
            for col in community_summary.columns
            if col
            in {
                "technology",
                "n_base_units",
                "n_modules",
                "max_modules_per_base_unit",
                "base_energy_MWh",
                "base_power_MW",
                "module_energy_MWh",
                "module_power_MW",
                "modular_integration_premium",
                "module_capex_eur",
                "module_opex_eur_per_year",
                "grid_connection_cost_per_base_eur",
                "installed_capacity_MW",
                "lifetime_years",
                "wacc",
                "crf",
                "total_capex_eur",
                "annualized_capex_eur_per_year",
                "base_unit_fixed_opex_eur_per_year",
                "module_fixed_opex_eur_per_year",
                "annual_battery_opex_eur_per_year",
                "annual_grid_tariff_eur_per_year",
                "annual_grid_charged_electricity_MWh",
                "electricity_price_eur_per_MWh",
                "electricity_opex_eur_per_year",
                "fixed_opex_eur_per_year",
                "annual_opex_eur_per_year",
                "annual_total_opex_eur_per_year",
                "total_annualized_cost_eur_per_year",
            }
        ]
    ].copy()
    community_cost_df["district_code"] = metadata["district_code"]
    community_cost_df["district_name"] = metadata["district_name"]
    community_cost_df["n_dwellings"] = metadata["n_dwellings"]
    community_cost_df["n_households"] = metadata["n_households"]
    community_cost_df["required_units"] = community_cost_df["n_base_units"]
    community_cost_df["sizing_basis"] = (
        community_cost_df["n_base_units"].astype(int).astype(str)
        + " base units + "
        + community_cost_df["n_modules"].astype(int).astype(str)
        + " modules"
    )

    htates_sizing, htates_dispatch_summary, htates_cost_df = (
        _run_htates_for_area(selected_area_code, metadata, baseline_profile, config)
    )
    report_base_progress(10, "HT-ATES sizing, dispatch and costs ready")
    if not config.no_plots:
        htates_dispatch = pd.read_csv(config.results_dir / "htates_dispatch_profile.csv")
        _run_plots_safely(
            lambda: _save_htates_dispatch_plots(htates_dispatch, config.figures_dir),
            "HT-ATES",
        )

    technology_cost_summary = pd.concat(
        [htates_cost_df, home_cost_df, community_cost_df],
        ignore_index=True,
        sort=False,
    )
    _save_csv(technology_cost_summary, config.results_dir / "technology_cost_summary.csv")
    _save_csv(home_cost_df, config.results_dir / "home_battery_cost_summary.csv")
    _save_csv(
        community_cost_df,
        config.results_dir / "community_battery_modular_cost_summary.csv",
    )

    home_relief = home_summary.iloc[0].to_dict()
    home_relief["critical_hours_reduced"] = int(
        home_relief["annual_baseline_import_exceedance_MWh"] * 0
        + (baseline_profile["import_exceedance_MW"] > 0.001).sum()
        + (baseline_profile["export_exceedance_MW"] > 0.001).sum()
        - home_relief["n_import_exceedance_hours_after"]
        - home_relief["n_export_exceedance_hours_after"]
    )
    community_relief = community_summary.iloc[0].to_dict()
    community_relief["critical_hours_reduced"] = int(
        community_relief.get("critical_total_hours_removed", 0)
    )

    technology_results = pd.DataFrame(
        [
            _kpi_row(
                "HT-ATES",
                htates_cost_df.iloc[0],
                htates_dispatch_summary.iloc[0],
                "single demand-capped HT-ATES doublet",
                required_units=1,
            ),
            _kpi_row(
                "Aggregated home batteries",
                home_cost,
                home_relief,
                "required 5 kWh / 2.5 kW home battery units",
                required_units=home_units,
            ),
            _kpi_row(
                "Community battery",
                community_cost_df.iloc[0],
                community_relief,
                str(community_cost_df["sizing_basis"].iloc[0]),
                required_units=str(community_cost_df["sizing_basis"].iloc[0]),
            ),
        ]
    )
    technology_results["rank_by_lcer"] = (
        technology_results["lcer_eur_per_mwh"]
        .rank(method="min", na_option="bottom")
        .astype("Int64")
    )
    technology_results = technology_results.sort_values("rank_by_lcer")
    _save_csv(technology_results, config.results_dir / "technology_results.csv")
    _save_csv(technology_results, config.results_dir / "base_case_summary.csv")
    report_base_progress(11, "Technology comparison tables saved")

    print("6/6 Writing run summary")
    report_base_progress(12, "Writing run summary")
    run_summary = {
        "mode": "base",
        "district": metadata,
        "area_code": selected_area_code,
        "pv_profile_year": None if pv_profile_year is None else int(pv_profile_year),
        "pv_profile_mode": _pv_profile_mode_label(pv_profile_year),
        "percentile": EXCEEDANCE_REFERENCE_PERCENTILE,
        "baseline": baseline_summary.iloc[0].to_dict(),
        "results_dir": config.results_dir,
        "figures_dir": config.figures_dir,
        "technologies": technology_results.to_dict(orient="records"),
        "htates_note": "HT-ATES sizing and dispatch are calculated for the selected area code.",
    }
    summary_path = config.results_dir / "run_summary.json"
    summary_path.write_text(json.dumps(_json_safe(run_summary), indent=2), encoding="utf-8")

    _print_base_summary(technology_results)
    print(f"Saved base-case outputs to: {config.results_dir}")
    report_base_progress(13, "Base-case outputs saved")
    return run_summary


def _print_base_summary(technology_results: pd.DataFrame) -> None:
    print("\nBase-case KPI summary")
    print("---------------------")
    for _, row in technology_results.sort_values("rank_by_lcer").iterrows():
        rank = (
            str(int(row["rank_by_lcer"]))
            if pd.notna(row["rank_by_lcer"])
            else "-"
        )
        lcer_text = (
            f"{row['lcer_eur_per_mwh']:,.0f} EUR/MWh"
            if pd.notna(row["lcer_eur_per_mwh"])
            else "not applicable"
        )
        print(
            f"{rank}. {row['technology']}: "
            f"LCER {lcer_text}, "
            f"cost {row['total_annualized_cost_eur_per_year'] / 1000:,.1f} kEUR/yr, "
            f"relief {row['total_exceedance_relief_mwh_per_year']:,.1f} MWh/yr"
        )


def _prepare_exceedance_profile(
    profile: pd.DataFrame,
    percentile: float,
    fixed_limits: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare a baseline exceedance profile, optionally using fixed limits."""
    net = calculate_net_load(profile)
    if fixed_limits is None:
        import_limit, export_limit = calculate_percentile_limits(
            net,
            percentile=percentile,
        )
    else:
        import_limit, export_limit = fixed_limits
    out = calculate_exceedance(net, import_limit, export_limit)
    summary = summarize_annual_exceedance(
        out,
        timestep_hours=TIMESTEP_HOURS,
        percentile=percentile,
    )
    return out, summary


def _base_case_outputs_exist(config: PipelineConfig) -> bool:
    required = [
        config.results_dir / "technology_results.csv",
        config.results_dir / "baseline_exceedance.csv",
        config.results_dir / "baseline_exceedance_profile.csv",
        config.results_dir / "run_summary.json",
    ]
    return all(path.exists() for path in required)


def _load_run_summary(config: PipelineConfig) -> dict[str, Any]:
    summary_path = config.results_dir / "run_summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _saved_profile_matches_pv_year(profile: pd.DataFrame, pv_profile_year: int | None) -> bool:
    if "pv_profile_year" not in profile.columns or profile.empty:
        return True
    value = profile["pv_profile_year"].dropna().iloc[0] if profile["pv_profile_year"].notna().any() else None
    expected = "average_2005_2020" if pv_profile_year is None else str(int(pv_profile_year))
    return str(value) == expected


def _load_saved_baseline_profile(
    config: PipelineConfig,
    pv_profile_year: int | None,
) -> pd.DataFrame | None:
    """Load the already saved base-case profile when it matches the selected PV profile."""
    profile_path = config.results_dir / "baseline_exceedance_profile.csv"
    if not profile_path.exists():
        return None
    profile = pd.read_csv(profile_path)
    required = {"timestamp", "demand_MW", "pv_generation_MW"}
    if profile.empty or not required.issubset(profile.columns):
        return None
    if not _saved_profile_matches_pv_year(profile, pv_profile_year):
        return None
    profile["timestamp"] = pd.to_datetime(profile["timestamp"], errors="coerce")
    print(f"  Reusing saved baseline profile: {profile_path}")
    return profile


def _critical_hours_reduced_from_summary(
    baseline_profile: pd.DataFrame,
    summary: dict[str, Any],
    tolerance_MW: float = 0.001,
) -> int:
    baseline_hours = int(
        (baseline_profile["import_exceedance_MW"] > tolerance_MW).sum()
        + (baseline_profile["export_exceedance_MW"] > tolerance_MW).sum()
    )
    residual_hours = int(
        summary.get("n_import_exceedance_hours_after", 0)
        + summary.get("n_export_exceedance_hours_after", 0)
    )
    return baseline_hours - residual_hours


def _evaluate_home_battery_for_profile(
    profile: pd.DataFrame,
    baseline_profile: pd.DataFrame,
    metadata: dict[str, Any],
    percentile: float,
    available_fraction: float,
    fixed_limits: tuple[float, float] | None = None,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    result = run_battery_sizing_for_scenario(
        profile,
        HOME_BATTERY_PARAMETERS_CSV,
        scenario_name="home_battery_5kwh",
        percentile=percentile,
        available_capacity_fraction=available_fraction,
        fixed_limits=fixed_limits,
        dispatch_result_cache=dispatch_result_cache,
    )
    summary = result["summary"].iloc[0].to_dict()
    summary["critical_hours_reduced"] = _critical_hours_reduced_from_summary(
        baseline_profile,
        summary,
    )
    dispatch = result["best_dispatch"]
    grid_charged = estimate_annual_grid_charged_electricity(dispatch)
    n_units = int(summary["required_units_both_targets"])
    cost = calculate_home_battery_costs(
        n_units=n_units,
        annual_grid_charged_electricity_MWh=grid_charged,
    )
    cost.update(metadata)
    return _kpi_row(
        "Aggregated home batteries",
        cost,
        summary,
        "required 5 kWh / 2.5 kW home battery units",
        required_units=n_units,
    )


def _evaluate_community_battery_for_profile(
    profile: pd.DataFrame,
    baseline_profile: pd.DataFrame,
    metadata: dict[str, Any],
    percentile: float,
    max_modules_per_base_unit: int,
    fixed_limits: tuple[float, float] | None = None,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    result = run_modular_community_battery_sizing(
        profile,
        COMMUNITY_BATTERY_PARAMETERS_CSV,
        max_modules_per_base_unit=max_modules_per_base_unit,
        percentile=percentile,
        fixed_limits=fixed_limits,
        dispatch_result_cache=dispatch_result_cache,
    )
    summary = result["summary"].iloc[0].to_dict()
    summary["critical_hours_reduced"] = int(
        summary.get("critical_total_hours_removed", 0)
    )
    summary.update(metadata)
    sizing_basis = f"{int(summary['Nbase'])} base units + {int(summary['Nmod'])} modules"
    return _kpi_row(
        "Community battery",
        summary,
        summary,
        sizing_basis,
        required_units=sizing_basis,
    )


def _evaluate_htates_for_profile(
    area_code: str,
    baseline_profile: pd.DataFrame,
    metadata: dict[str, Any],
    config: PipelineConfig,
    cop_ref: float = HTATES_COP_REF,
    cop_ch: float = HTATES_COP_CH,
) -> dict[str, Any]:
    _, dispatch_summary, cost_df = _run_htates_for_area(
        area_code,
        metadata,
        baseline_profile,
        config,
        cop_ref=cop_ref,
        cop_ch=cop_ch,
        write_outputs=False,
    )
    return _kpi_row(
        "HT-ATES",
        cost_df.iloc[0],
        dispatch_summary.iloc[0],
        "single demand-capped HT-ATES doublet",
        required_units=1,
    )


def _add_sensitivity_context(
    rows: list[dict[str, Any]],
    sensitivity: str,
    parameter: str,
    value: Any,
    area_code: str,
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        enriched = dict(row)
        enriched["sensitivity"] = sensitivity
        enriched["parameter"] = parameter
        enriched["parameter_value"] = value
        enriched["area_code"] = area_code
        out.append(enriched)
    return out


def _rank_sensitivity_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["rank_within_scenario"] = (
        out.groupby(["sensitivity", "parameter", "parameter_value"])[
            "lcer_eur_per_mwh"
        ]
        .rank(method="min", na_option="bottom")
        .astype("Int64")
    )
    return out.sort_values(
        ["sensitivity", "parameter", "parameter_value", "rank_within_scenario"]
    )


def _technical_sensitivity_output_stem(scenario_group: str) -> str:
    if scenario_group == "all":
        return "technical_sensitivity"
    if scenario_group == "general":
        return "technical_sensitivity_general"
    if scenario_group == "technology-specific":
        return "technical_sensitivity_technology_specific"
    raise ValueError(
        "scenario_group must be one of: all, general, technology-specific"
    )


def _load_base_case_outputs(config: PipelineConfig) -> dict[str, pd.DataFrame]:
    return {
        "technology": pd.read_csv(
            _require_file(config.results_dir / "technology_results.csv", "base-case KPI results")
        ),
        "htates_cost": pd.read_csv(
            _require_file(config.results_dir / "htates_cost_summary.csv", "HT-ATES cost summary")
        ),
        "home_cost": pd.read_csv(
            _require_file(config.results_dir / "home_battery_cost_summary.csv", "home battery cost summary")
        ),
        "community_cost": pd.read_csv(
            _require_file(config.results_dir / "community_battery_modular_cost_summary.csv", "community battery cost summary")
        ),
    }


def _htates_availability_from_outputs(config: PipelineConfig) -> tuple[bool, str]:
    """Read base-case HT-ATES feasibility from saved outputs."""
    path = config.results_dir / "htates_cost_summary.csv"
    if not path.exists():
        return True, ""
    try:
        htates_cost = pd.read_csv(path)
    except Exception:
        return True, ""
    if htates_cost.empty or "htates_feasible" not in htates_cost.columns:
        return True, ""
    feasible = _as_bool(htates_cost["htates_feasible"].iloc[0], default=True)
    reason = ""
    if not feasible and "htates_infeasible_reason" in htates_cost.columns:
        reason = str(htates_cost["htates_infeasible_reason"].iloc[0])
    return feasible, reason


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return default
    text = str(value).strip().casefold()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def _lcer_record_from_cost(
    technology: str,
    cost: dict[str, Any],
    relief_MWh: float,
    sensitivity: str,
    parameter: str,
    value: Any,
    area_code: str,
) -> dict[str, Any]:
    annualized_cost = float(cost["total_annualized_cost_eur_per_year"])
    annualized_capex = float(cost["annualized_capex_eur_per_year"])
    annual_opex = float(cost["annual_opex_eur_per_year"])
    n_dwellings = float(cost.get("n_dwellings", np.nan))
    cost_per_dwelling = (
        annualized_cost / n_dwellings
        if np.isfinite(n_dwellings) and n_dwellings > 0
        else float("nan")
    )
    return {
        "sensitivity": sensitivity,
        "parameter": parameter,
        "parameter_value": value,
        "area_code": area_code,
        "technology": technology,
        "total_annualized_cost_eur_per_year": annualized_cost,
        "annualized_total_cost_kEUR_per_year": annualized_cost / 1000.0,
        "annualized_capex_eur_per_year": annualized_capex,
        "annual_opex_eur_per_year": annual_opex,
        "total_exceedance_relief_mwh_per_year": relief_MWh,
        "n_dwellings": n_dwellings,
        "annualized_cost_per_dwelling_eur_per_year": cost_per_dwelling,
        "lcer_eur_per_mwh": annualized_cost / relief_MWh
        if relief_MWh > 0
        else float("nan"),
    }


def _scale_cost_summary(
    base_cost: pd.Series,
    capex_multiplier: float = 1.0,
    fixed_opex_multiplier: float = 1.0,
    electricity_price: float | None = None,
    annual_electricity_MWh: float | None = None,
    wacc: float | None = None,
    lifetime_years: int | None = None,
) -> dict[str, Any]:
    """Scale stored CAPEX/OPEX components without changing technical sizing."""
    total_capex = float(base_cost["total_capex_eur"]) * capex_multiplier
    existing_electricity_opex = float(base_cost.get("electricity_opex_eur_per_year", 0.0))
    base_non_electric_opex = float(
        base_cost.get(
            "annual_opex_eur_per_year",
            base_cost.get("annual_total_opex_eur_per_year", base_cost.get("fixed_opex_eur_per_year", 0.0)),
        )
    ) - existing_electricity_opex
    base_fixed_opex = float(base_cost.get("fixed_opex_eur_per_year", base_non_electric_opex))
    extra_non_electric_opex = base_non_electric_opex - base_fixed_opex
    fixed_opex = base_fixed_opex * fixed_opex_multiplier + extra_non_electric_opex
    if electricity_price is None:
        electricity_opex = existing_electricity_opex
    else:
        if annual_electricity_MWh is None:
            annual_electricity_MWh = float(
                base_cost.get("annual_grid_charged_electricity_MWh", 0.0)
                if "annual_grid_charged_electricity_MWh" in base_cost
                else base_cost.get("annual_pump_electricity_MWh", 0.0)
            )
        electricity_opex = float(electricity_price) * float(annual_electricity_MWh)

    crf = capital_recovery_factor(
        PROJECT_WACC if wacc is None else float(wacc),
        int(base_cost.get("lifetime_years", BATTERY_LIFETIME_YR))
        if lifetime_years is None
        else int(lifetime_years),
    )
    annualized_capex = total_capex * crf
    annual_opex = fixed_opex + electricity_opex
    return {
        **base_cost.to_dict(),
        "total_capex_eur": total_capex,
        "annualized_capex_eur_per_year": annualized_capex,
        "fixed_opex_eur_per_year": fixed_opex,
        "electricity_opex_eur_per_year": electricity_opex,
        "annual_opex_eur_per_year": annual_opex,
        "total_annualized_cost_eur_per_year": annualized_capex + annual_opex,
        "crf": crf,
        "wacc": PROJECT_WACC if wacc is None else float(wacc),
        "lifetime_years": int(base_cost.get("lifetime_years", BATTERY_LIFETIME_YR))
        if lifetime_years is None
        else int(lifetime_years),
    }


def run_economic_sensitivity(
    output_dir: str | Path = PROJECT_ROOT / "outputs",
    area_code: str | None = SELECTED_AREA_CODE,
    ensure_base_case: bool = True,
    pv_profile_year: int | None = PV_PROFILE_YEAR,
    progress_callback: ProgressCallback | None = None,
) -> list[Path]:
    """Run cost-only sensitivity for the currently selected buurt outputs."""
    selected_area_code = _normalize_area_code(area_code)
    config = PipelineConfig(output_dir=Path(output_dir), no_plots=True, area_code=selected_area_code)
    _ensure_dirs(config)
    (config.figures_dir / "economic_sensitivity").mkdir(parents=True, exist_ok=True)
    if ensure_base_case or not (config.results_dir / "technology_results.csv").exists():
        run_base_case(
            output_dir=output_dir,
            no_plots=True,
            area_code=selected_area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )

    base = _load_base_case_outputs(config)
    tech = base["technology"].set_index("technology")
    relief = {
        technology: float(row["total_exceedance_relief_mwh_per_year"])
        for technology, row in tech.iterrows()
    }
    ht = base["htates_cost"].iloc[0]
    hb = base["home_cost"].iloc[0]
    cb = base["community_cost"].iloc[0]
    htates_feasible = _as_bool(ht.get("htates_feasible", True), default=True) and float(
        ht.get("installed_capacity_MW", 0.0)
    ) > 0.0
    htates_reason = str(ht.get("htates_infeasible_reason", ""))
    n_dwellings = float(
        tech["n_dwellings"].dropna().iloc[0]
        if "n_dwellings" in tech.columns and tech["n_dwellings"].notna().any()
        else np.nan
    )

    records: list[dict[str, Any]] = []
    progress_total = 57 if htates_feasible else 36
    progress_count = 0

    def report_progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(progress_count, progress_total, message)

    def add_cost(technology: str, cost: dict[str, Any], parameter: str, value: Any) -> None:
        nonlocal progress_count
        cost = dict(cost)
        cost.setdefault("n_dwellings", n_dwellings)
        records.append(
            _lcer_record_from_cost(
                technology,
                cost,
                relief[technology],
                "economic",
                parameter,
                value,
                selected_area_code,
            )
        )
        progress_count += 1
        report_progress(f"{technology}: {parameter} = {value}")

    report_progress("Preparing economic sensitivity inputs")
    if not htates_feasible:
        print(
            "Skipping HT-ATES economic sensitivity because HT-ATES is infeasible "
            f"for this area. {htates_reason}"
        )

    if htates_feasible and float(ht.get("well_depth_m", 0.0)) > 0:
        ht_base_depth = float(ht["well_depth_m"])
        for value in [max(ht_base_depth - 100.0, 1.0), ht_base_depth, ht_base_depth + 100.0]:
            add_cost(
                "HT-ATES",
                calculate_htates_costs_thermogis(
                    well_depth_m=value,
                    installed_capacity_MW=float(ht["installed_capacity_MW"]),
                    annual_pump_electricity_MWh=float(
                        ht.get("annual_pump_electricity_MWh", 0.0)
                    ),
                    n_wells=int(ht.get("n_wells", HTATES_N_WELLS)),
                    base_capex_eur=float(ht.get("capex_base_eur", HTATES_BASE_CAPEX_EUR)),
                    variable_capex_eur_per_kW=(
                        float(ht.get("capex_variable_eur", 0.0))
                        / float(ht.get("installed_capacity_kW", 1.0))
                        if float(ht.get("installed_capacity_kW", 0.0)) > 0
                        else HTATES_VARIABLE_CAPEX_EUR_PER_KW
                    ),
                    contingency_fraction=(
                        float(ht.get("capex_contingency_eur", 0.0))
                        / float(ht.get("capex_raw_eur", 1.0))
                        if float(ht.get("capex_raw_eur", 0.0)) > 0
                        else HTATES_CONTINGENCY_FRACTION
                    ),
                    opex_base_eur_per_year=HTATES_OPEX_BASE_EUR_PER_YEAR,
                    opex_eur_per_kW_per_year=HTATES_OPEX_EUR_PER_KW_PER_YEAR,
                    electricity_price_eur_per_MWh=float(
                        ht.get("electricity_price_eur_per_MWh", ELECTRICITY_PRICE_EUR_PER_MWH)
                    ),
                    lifetime_years=int(ht.get("lifetime_years", HTATES_LIFETIME_YR)),
                    wacc=float(ht.get("wacc", PROJECT_WACC)),
                ),
                "average_well_depth_m",
                value,
            )

    for value in [0.70, 1.00, 1.30]:
        if htates_feasible:
            add_cost("HT-ATES", _scale_cost_summary(ht, capex_multiplier=value), "total_capex_multiplier", value)
        add_cost(
            "Community battery",
            calculate_modular_community_battery_costs(
                n_base_units=int(cb["n_base_units"]),
                n_modules=int(cb["n_modules"]),
                installed_power_MW=float(cb["installed_capacity_MW"]),
                annual_grid_charged_electricity_MWh=float(cb["annual_grid_charged_electricity_MWh"]),
                max_modules_per_base_unit=int(cb["max_modules_per_base_unit"]),
                base_capex_eur=350000.0 * value,
                modular_integration_premium=float(cb["modular_integration_premium"]),
            ),
            "battery_capex_multiplier",
            value,
        )

    for value in [3500.0, 5000.0, 6500.0]:
        add_cost(
            "Aggregated home batteries",
            calculate_home_battery_costs(
                n_units=int(hb["n_units"]),
                annual_grid_charged_electricity_MWh=float(hb["annual_grid_charged_electricity_MWh"]),
                battery_capex_per_unit_eur=value - 1000.0,
                installation_cost_per_unit_eur=1000.0,
            ),
            "unit_capex_eur",
            value,
        )

    for value in [0.07, 0.10, 0.13]:
        technology_rows = [("Aggregated home batteries", hb), ("Community battery", cb)]
        if htates_feasible:
            technology_rows.insert(0, ("HT-ATES", ht))
        for technology, row in technology_rows:
            add_cost(technology, _scale_cost_summary(row, wacc=value), "wacc", value)

    for value in [20, 30, 40]:
        if htates_feasible:
            add_cost("HT-ATES", _scale_cost_summary(ht, lifetime_years=value), "lifetime_years", value)
    for value in [10, 15, 20]:
        add_cost("Aggregated home batteries", _scale_cost_summary(hb, lifetime_years=value), "lifetime_years", value)
        add_cost("Community battery", _scale_cost_summary(cb, lifetime_years=value), "lifetime_years", value)

    for value in [0.70, 1.00, 1.30]:
        if htates_feasible:
            add_cost("HT-ATES", _scale_cost_summary(ht, fixed_opex_multiplier=value), "fixed_opex_multiplier", value)
    for value in [20.0, 40.0, 80.0]:
        add_cost(
            "Aggregated home batteries",
            calculate_home_battery_costs(
                n_units=int(hb["n_units"]),
                annual_grid_charged_electricity_MWh=float(hb["annual_grid_charged_electricity_MWh"]),
                fixed_opex_per_unit_eur_per_year=value,
            ),
            "fixed_opex_per_unit_eur_per_year",
            value,
        )
    for value in [0.50, 1.00, 1.50]:
        add_cost(
            "Community battery",
            calculate_modular_community_battery_costs(
                n_base_units=int(cb["n_base_units"]),
                n_modules=int(cb["n_modules"]),
                installed_power_MW=float(cb["installed_capacity_MW"]),
                annual_grid_charged_electricity_MWh=float(cb["annual_grid_charged_electricity_MWh"]),
                max_modules_per_base_unit=int(cb["max_modules_per_base_unit"]),
                annual_grid_tariff_per_base_eur_per_year=38275.0 * value,
                modular_integration_premium=float(cb["modular_integration_premium"]),
            ),
            "grid_tariff_multiplier",
            value,
        )

    for value in [0.0, 50.0, 100.0]:
        add_cost(
            "Aggregated home batteries",
            calculate_home_battery_costs(
                n_units=int(hb["n_units"]),
                annual_grid_charged_electricity_MWh=float(hb["annual_grid_charged_electricity_MWh"]),
                aggregator_control_cost_per_unit_eur_per_year=value,
            ),
            "aggregator_control_cost_eur_per_unit_year",
            value,
        )
    for value in [0.00, 0.10, 0.25]:
        add_cost(
            "Community battery",
            calculate_modular_community_battery_costs(
                n_base_units=int(cb["n_base_units"]),
                n_modules=int(cb["n_modules"]),
                installed_power_MW=float(cb["installed_capacity_MW"]),
                annual_grid_charged_electricity_MWh=float(cb["annual_grid_charged_electricity_MWh"]),
                max_modules_per_base_unit=int(cb["max_modules_per_base_unit"]),
                modular_integration_premium=value,
            ),
            "modular_integration_premium",
            value,
        )

    for value in [40.0, 80.0, 160.0]:
        if htates_feasible:
            add_cost("HT-ATES", _scale_cost_summary(ht, electricity_price=value), "electricity_price_eur_per_mwh", value)
        add_cost("Aggregated home batteries", _scale_cost_summary(hb, electricity_price=value), "electricity_price_eur_per_mwh", value)
        add_cost("Community battery", _scale_cost_summary(cb, electricity_price=value), "electricity_price_eur_per_mwh", value)

    if htates_feasible:
        for value in [30.0, 35.0, 40.0]:
            moved = float(ht.get("annual_thermal_energy_moved_MWh", 0.0))
            pump_MWh = moved / value if value > 0 else 0.0
            add_cost(
                "HT-ATES",
                _scale_cost_summary(
                    ht,
                    electricity_price=float(ht.get("electricity_price_eur_per_MWh", ELECTRICITY_PRICE_EUR_PER_MWH)),
                    annual_electricity_MWh=pump_MWh,
                ),
                "thermal_to_pump_electricity_ratio",
                value,
            )

    results = _rank_sensitivity_rows(pd.DataFrame(records))
    if progress_callback is not None:
        progress_callback(progress_total, progress_total, "Saving economic sensitivity outputs")
    summary = (
        results.groupby(["sensitivity", "parameter", "technology"], as_index=False)
        .agg(
            min_lcer_eur_per_mwh=("lcer_eur_per_mwh", "min"),
            max_lcer_eur_per_mwh=("lcer_eur_per_mwh", "max"),
            base_or_mid_lcer_eur_per_mwh=("lcer_eur_per_mwh", "median"),
        )
    )
    paths = [
        _save_csv(results, config.results_dir / "economic_sensitivity_results.csv"),
        _save_csv(summary, config.results_dir / "economic_sensitivity_summary.csv"),
    ]
    print(f"Saved selected-area economic sensitivity outputs to: {config.results_dir}")
    return paths


def _run_technical_rows_for_scenario(
    area_code: str,
    metadata: dict[str, Any],
    config: PipelineConfig,
    profile: pd.DataFrame,
    percentile: float,
    fixed_limits: tuple[float, float] | None,
    technologies: list[str],
    home_available_fraction: float = HOME_BATTERY_AGGREGATOR_AVAILABLE_FRACTION,
    community_max_modules: int = COMMUNITY_BATTERY_MAX_MODULES_PER_BASE_UNIT,
    cop_ref: float = HTATES_COP_REF,
    cop_ch: float = HTATES_COP_CH,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
    progress_step_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    baseline_profile, _ = _prepare_exceedance_profile(
        profile,
        percentile=percentile,
        fixed_limits=fixed_limits,
    )
    rows: list[dict[str, Any]] = []
    if "home" in technologies:
        row = _evaluate_home_battery_for_profile(
            profile,
            baseline_profile,
            metadata,
            percentile,
            available_fraction=home_available_fraction,
            fixed_limits=fixed_limits,
            dispatch_result_cache=dispatch_result_cache,
        )
        rows.append(row)
        if progress_step_callback is not None:
            progress_step_callback(str(row.get("technology", "Aggregated home batteries")))
    if "community" in technologies:
        row = _evaluate_community_battery_for_profile(
            profile,
            baseline_profile,
            metadata,
            percentile,
            max_modules_per_base_unit=community_max_modules,
            fixed_limits=fixed_limits,
            dispatch_result_cache=dispatch_result_cache,
        )
        rows.append(row)
        if progress_step_callback is not None:
            progress_step_callback(str(row.get("technology", "Community battery")))
    if "htates" in technologies:
        row = _evaluate_htates_for_profile(
            area_code,
            baseline_profile,
            metadata,
            config,
            cop_ref=cop_ref,
            cop_ch=cop_ch,
        )
        rows.append(row)
        if progress_step_callback is not None:
            progress_step_callback(str(row.get("technology", "HT-ATES")))
    return rows


def run_technical_sensitivity(
    output_dir: str | Path = PROJECT_ROOT / "outputs",
    area_code: str | None = SELECTED_AREA_CODE,
    ensure_base_case: bool = True,
    pv_profile_year: int | None = PV_PROFILE_YEAR,
    scenario_group: str = "all",
    progress_callback: ProgressCallback | None = None,
) -> list[Path]:
    """Run technical sensitivity for the selected buurt using current model logic."""
    scenario_group = str(scenario_group).lower()
    output_stem = _technical_sensitivity_output_stem(scenario_group)
    progress_total = 1
    progress_count = 0

    def report_progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(progress_count, progress_total, message)

    def advance_progress(message: str) -> None:
        nonlocal progress_count
        progress_count += 1
        report_progress(message)

    def advance_for_rows(rows: list[dict[str, Any]], label: str) -> None:
        for row in rows:
            technology = str(row.get("technology", "technology"))
            advance_progress(f"Completed {technology} for {label}")

    def make_step_callback(label: str) -> Callable[[str], None]:
        return lambda technology: advance_progress(f"Completed {technology} for {label}")

    selected_area_code = _normalize_area_code(area_code)
    config = PipelineConfig(output_dir=Path(output_dir), no_plots=True, area_code=selected_area_code)
    _ensure_dirs(config)
    (config.figures_dir / output_stem).mkdir(parents=True, exist_ok=True)
    report_progress("Preparing technical sensitivity inputs")
    if ensure_base_case or not (config.results_dir / "technology_results.csv").exists():
        report_progress("Preparing base-case outputs for technical sensitivity")
        run_base_case(
            output_dir=output_dir,
            no_plots=True,
            area_code=selected_area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )

    base_profile = _load_saved_baseline_profile(config, pv_profile_year)
    if base_profile is None:
        base_profile = _build_hourly_profile_for_area(
            selected_area_code,
            pv_profile_year=pv_profile_year,
        )
    metadata = _district_metadata(base_profile)
    base_baseline, _ = _prepare_exceedance_profile(
        base_profile,
        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
    )
    base_limits = (
        float(base_baseline["import_limit_MW"].iloc[0]),
        float(base_baseline["export_limit_MW"].iloc[0]),
    )
    htates_feasible, htates_reason = _htates_availability_from_outputs(config)
    if not htates_feasible:
        print(
            "Skipping HT-ATES technical sensitivity because HT-ATES is infeasible "
            f"for this area. {htates_reason}"
        )
        report_progress("HT-ATES unavailable; skipping HT-ATES sensitivity scenarios")
    general_technology_count = 3 if htates_feasible else 2
    progress_total = (
        (6 * general_technology_count if scenario_group in {"all", "general"} else 0)
        + ((12 if htates_feasible else 6) if scenario_group in {"all", "technology-specific"} else 0)
    )

    records: list[dict[str, Any]] = []
    all_techs = ["community", "home"]
    if htates_feasible:
        all_techs.insert(0, "htates")
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    report_progress("Preparing base-case technical scenario")
    base_rows = _run_technical_rows_for_scenario(
        selected_area_code,
        metadata,
        config,
        base_profile,
        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
        fixed_limits=base_limits,
        technologies=all_techs,
        dispatch_result_cache=dispatch_result_cache,
    )

    def rows_for_technologies(rows: list[dict[str, Any]], technologies: set[str]) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in rows
            if str(row.get("technology", "")).casefold() in technologies
        ]

    if scenario_group in {"all", "general"}:
        for value in [0.90, 0.95, 0.975]:
            label = f"Reference percentile P{value * 100:g}"
            report_progress(f"Running {label}")
            if np.isclose(value, EXCEEDANCE_REFERENCE_PERCENTILE):
                rows = [dict(row) for row in base_rows]
                advance_for_rows(rows, label)
            else:
                rows = _run_technical_rows_for_scenario(
                    selected_area_code,
                    metadata,
                    config,
                    base_profile,
                    percentile=value,
                    fixed_limits=None,
                    technologies=all_techs,
                    dispatch_result_cache=dispatch_result_cache,
                    progress_step_callback=make_step_callback(label),
                )
            records.extend(
                _add_sensitivity_context(
                    rows,
                    "technical",
                    "exceedance_reference_percentile",
                    value,
                    selected_area_code,
                )
            )

        for value in [0.90, 1.00, 1.20]:
            label = f"PV multiplier x {value:.2f}"
            report_progress(f"Running {label}")
            if np.isclose(value, 1.0):
                rows = [dict(row) for row in base_rows]
                advance_for_rows(rows, label)
            else:
                profile = base_profile.copy()
                profile["pv_generation_MW"] = profile["pv_generation_MW"] * value
                rows = _run_technical_rows_for_scenario(
                    selected_area_code,
                    metadata,
                    config,
                    profile,
                    percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
                    fixed_limits=base_limits,
                    technologies=all_techs,
                    dispatch_result_cache=dispatch_result_cache,
                    progress_step_callback=make_step_callback(label),
                )
            records.extend(
                _add_sensitivity_context(
                    rows,
                    "technical",
                    "pv_generation_multiplier",
                    value,
                    selected_area_code,
                )
            )

    if scenario_group in {"all", "technology-specific"}:
        for value in [0.50, 0.65, 0.80]:
            label = f"Home-battery available share {value * 100:.0f}%"
            report_progress(f"Running {label}")
            if np.isclose(value, HOME_BATTERY_AGGREGATOR_AVAILABLE_FRACTION):
                rows = rows_for_technologies(base_rows, {"aggregated home batteries"})
                advance_for_rows(rows, label)
            else:
                rows = _run_technical_rows_for_scenario(
                    selected_area_code,
                    metadata,
                    config,
                    base_profile,
                    percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
                    fixed_limits=base_limits,
                    technologies=["home"],
                    home_available_fraction=value,
                    dispatch_result_cache=dispatch_result_cache,
                    progress_step_callback=make_step_callback(label),
                )
            records.extend(
                _add_sensitivity_context(
                    rows,
                    "technical",
                    "home_battery_aggregator_available_fraction",
                    value,
                    selected_area_code,
                )
            )

        for value in [0, 2, 4]:
            label = f"Community-battery Mmax {value}"
            report_progress(f"Running {label}")
            if int(value) == int(COMMUNITY_BATTERY_MAX_MODULES_PER_BASE_UNIT):
                rows = rows_for_technologies(base_rows, {"community battery"})
                advance_for_rows(rows, label)
            else:
                rows = _run_technical_rows_for_scenario(
                    selected_area_code,
                    metadata,
                    config,
                    base_profile,
                    percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
                    fixed_limits=base_limits,
                    technologies=["community"],
                    community_max_modules=value,
                    dispatch_result_cache=dispatch_result_cache,
                    progress_step_callback=make_step_callback(label),
                )
            records.extend(
                _add_sensitivity_context(
                    rows,
                    "technical",
                    "community_battery_max_modules_per_base_unit",
                    value,
                    selected_area_code,
                )
            )

        if htates_feasible:
            for value in [2.5, 3.0, 3.5]:
                label = f"HT-ATES COP_ref {value:g}"
                report_progress(f"Running {label}")
                if np.isclose(value, HTATES_COP_REF):
                    rows = rows_for_technologies(base_rows, {"ht-ates"})
                    advance_for_rows(rows, label)
                else:
                    rows = _run_technical_rows_for_scenario(
                        selected_area_code,
                        metadata,
                        config,
                        base_profile,
                        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
                        fixed_limits=base_limits,
                        technologies=["htates"],
                        cop_ref=value,
                        cop_ch=HTATES_COP_CH,
                        dispatch_result_cache=dispatch_result_cache,
                        progress_step_callback=make_step_callback(label),
                    )
                records.extend(
                    _add_sensitivity_context(
                        rows,
                        "technical",
                        "reference_heat_pump_cop",
                        value,
                        selected_area_code,
                    )
                )

            for value in [2.5, 2.75, 3.0]:
                label = f"HT-ATES COP_ch {value:g}"
                report_progress(f"Running {label}")
                if np.isclose(value, HTATES_COP_CH):
                    rows = rows_for_technologies(base_rows, {"ht-ates"})
                    advance_for_rows(rows, label)
                else:
                    rows = _run_technical_rows_for_scenario(
                        selected_area_code,
                        metadata,
                        config,
                        base_profile,
                        percentile=EXCEEDANCE_REFERENCE_PERCENTILE,
                        fixed_limits=base_limits,
                        technologies=["htates"],
                        cop_ref=HTATES_COP_REF,
                        cop_ch=value,
                        dispatch_result_cache=dispatch_result_cache,
                        progress_step_callback=make_step_callback(label),
                    )
                records.extend(
                    _add_sensitivity_context(
                        rows,
                        "technical",
                        "charging_heat_pump_cop",
                        value,
                        selected_area_code,
                    )
                )

    results = _rank_sensitivity_rows(pd.DataFrame(records))
    if progress_callback is not None:
        progress_callback(progress_total, progress_total, "Saving technical sensitivity outputs")
    summary = (
        results.groupby(["sensitivity", "parameter", "technology"], as_index=False)
        .agg(
            min_lcer_eur_per_mwh=("lcer_eur_per_mwh", "min"),
            max_lcer_eur_per_mwh=("lcer_eur_per_mwh", "max"),
            min_annualized_cost_kEUR_per_year=(
                "total_annualized_cost_eur_per_year",
                lambda x: float(x.min()) / 1000.0,
            ),
            max_annualized_cost_kEUR_per_year=(
                "total_annualized_cost_eur_per_year",
                lambda x: float(x.max()) / 1000.0,
            ),
        )
    )
    paths = [
        _save_csv(results, config.results_dir / f"{output_stem}_results.csv"),
        _save_csv(summary, config.results_dir / f"{output_stem}_summary.csv"),
    ]
    print(
        "Saved selected-area technical sensitivity outputs "
        f"({scenario_group}) to: {config.results_dir}"
    )
    return paths


def run_mode(
    mode: str,
    output_dir: str | Path = PROJECT_ROOT / "outputs",
    no_plots: bool = False,
    area_code: str | None = SELECTED_AREA_CODE,
    pv_profile_year: int | None = PV_PROFILE_YEAR,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Dispatch a command-line mode."""
    mode = mode.lower()
    if mode == "base":
        return run_base_case(
            output_dir=output_dir,
            no_plots=no_plots,
            area_code=area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )
    if mode == "economic-sensitivity":
        summary = run_base_case(
            output_dir=output_dir,
            no_plots=True,
            area_code=area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )
        paths = run_economic_sensitivity(
            output_dir=output_dir,
            area_code=area_code,
            ensure_base_case=False,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )
        summary["mode"] = mode
        summary["economic_sensitivity_outputs"] = [str(path) for path in paths]
        return summary
    technical_modes = {
        "technical-sensitivity": "all",
        "technical-sensitivity-general": "general",
        "technical-sensitivity-technology-specific": "technology-specific",
    }
    if mode in technical_modes:
        technical_config = PipelineConfig(
            output_dir=Path(output_dir),
            no_plots=True,
            area_code=_normalize_area_code(area_code),
        )
        if _base_case_outputs_exist(technical_config):
            print(f"Reusing existing base-case outputs from: {technical_config.results_dir}")
            summary = _load_run_summary(technical_config)
        else:
            summary = run_base_case(
                output_dir=output_dir,
                no_plots=True,
                area_code=area_code,
                pv_profile_year=pv_profile_year,
                progress_callback=progress_callback,
            )
        paths = run_technical_sensitivity(
            output_dir=output_dir,
            area_code=area_code,
            ensure_base_case=False,
            pv_profile_year=pv_profile_year,
            scenario_group=technical_modes[mode],
            progress_callback=progress_callback,
        )
        summary["mode"] = mode
        summary["technical_sensitivity_outputs"] = [str(path) for path in paths]
        return summary
    if mode == "all":
        summary = run_base_case(
            output_dir=output_dir,
            no_plots=no_plots,
            area_code=area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )
        def economic_progress(done: int, total: int, message: str) -> None:
            if progress_callback is None:
                return
            scaled_done = int((float(done) / float(total or 1)) * 500)
            progress_callback(scaled_done, 1000, f"Economic sensitivity: {message}")

        def technical_progress(done: int, total: int, message: str) -> None:
            if progress_callback is None:
                return
            scaled_done = 500 + int((float(done) / float(total or 1)) * 500)
            progress_callback(scaled_done, 1000, f"Technical sensitivity: {message}")

        economic_paths = run_economic_sensitivity(
            output_dir=output_dir,
            area_code=area_code,
            ensure_base_case=False,
            pv_profile_year=pv_profile_year,
            progress_callback=economic_progress,
        )
        technical_paths = run_technical_sensitivity(
            output_dir=output_dir,
            area_code=area_code,
            ensure_base_case=False,
            pv_profile_year=pv_profile_year,
            scenario_group="all",
            progress_callback=technical_progress,
        )
        summary["mode"] = "all"
        summary["economic_sensitivity_outputs"] = [str(path) for path in economic_paths]
        summary["technical_sensitivity_outputs"] = [str(path) for path in technical_paths]
        return summary
    raise ValueError(
        "mode must be one of: base, economic-sensitivity, technical-sensitivity, "
        "technical-sensitivity-general, technical-sensitivity-technology-specific, all"
    )
