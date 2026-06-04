"""
src/pipeline.py
===============
One callable function that reproduces notebook 05
(``05_integrate_demand_pv_profiles.ipynb``) for a single neighbourhood and
returns the resulting dataframes, headline metrics, and a figure.

This is the "engine" that the Streamlit webapp (``app.py``) calls. It
deliberately mirrors the notebook step-for-step so results stay identical
between the notebook and the app — the only difference is that the buurt code
and percentile come in as function arguments instead of from ``config.py``.

Example
-------
    from src.pipeline import run_peak_analysis
    result = run_peak_analysis("BU19631000", percentile=0.95)
    print(result.metrics["import_limit_MW"])
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src import config
from src.cbs_stats_loader import (
    clean_column_names,
    convert_kwb_numeric_columns,
    create_archetype_counts,
    load_cbs_kwb_csv,
    select_relevant_kwb_columns,
    standardize_missing_values,
)
from src.demand_profile_loader import (
    build_hourly_demand_profile_from_nedu,
    estimate_annual_demand_kwh,
    load_dwelling_energy_table,
    load_kwb_model_inputs,
    load_nedu_profiles,
    select_region_from_kwb,
)
from src.exceedance_model import (
    plot_net_load_with_limits,
    run_baseline_exceedance_analysis,
)
from src.pv_model import (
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


@dataclass
class AnalysisResult:
    """Everything the webapp needs to render one neighbourhood's results."""

    area_code: str
    area_name: str
    municipality: str
    percentile: float
    demand_df: pd.DataFrame
    pv_df: pd.DataFrame
    exceedance_df: pd.DataFrame
    summary_df: pd.DataFrame
    metrics: dict
    demand_breakdown: pd.DataFrame
    pv_info: dict
    pv_profile_source: str
    figure: Any = None


def _resolve_pv_capacity_factor(district_code: str, district_name: str):
    """
    Reproduce notebook 05's PV-profile selection:
      1. a PVGIS profile cached by this project (preferred),
      2. otherwise fetch fresh PVGIS data for the area's coordinates,
      3. otherwise None  → build_hourly_pv_profile falls back to a bell curve.

    Honours ``config.PV_PROFILE_YEAR``: None = multi-year average, an int = that
    single year. The chosen mode is encoded in the cache filename so the average
    and a specific year never overwrite each other.

    Returns (capacity_factor_df_or_None, source_label).
    """
    project_pv_cache_dir = config.PROCESSED_DATA_DIR / "pv_cache"

    pv_year = getattr(config, "PV_PROFILE_YEAR", None)
    year_suffix = "" if pv_year is None else f"_{int(pv_year)}"
    mode_label = "average" if pv_year is None else f"year_{int(pv_year)}"

    cache_names = [
        f"{str(district_name).replace(' ', '_')}{year_suffix}",
        f"{district_code}{year_suffix}",
    ]

    # 1. project PVGIS cache (average mode keeps the original, suffix-free name)
    for cache_name in cache_names:
        cache_path = project_pv_cache_dir / f"pvgis_cache_{cache_name}.csv"
        try:
            return load_pvgis_cache_file(cache_path), f"project_pvgis_cache:{cache_name}"
        except FileNotFoundError:
            continue

    # 2. live PVGIS fetch (single year or multi-year average, per pv_year)
    try:
        coordinates_df = load_buurt_coordinates(config.BUURT_COORDINATES_CSV)
        lat, lon = resolve_area_coordinates(district_code, coordinates_df)
        cf_df = fetch_pvgis_hourly_profile(
            lat, lon, target_year=config.MODEL_YEAR, profile_year=pv_year
        )
        try:
            save_pvgis_cache_file(
                cf_df,
                project_pv_cache_dir / f"pvgis_cache_{district_code}{year_suffix}.csv",
            )
        except Exception:
            pass  # caching is best-effort; never block the analysis on it
        return cf_df, f"pvgis_api:{mode_label}"
    except Exception as exc:  # noqa: BLE001 — any failure → bell-curve placeholder
        return None, f"bell_curve_fallback ({exc})"


def _build_kwb_model_inputs() -> pd.DataFrame:
    """
    Build the KWB model-input table **in memory** from the raw cleaned KWB CSV,
    reproducing exactly what notebook 02 writes to ``KWB_MODEL_INPUTS_CSV``.

    Why in memory: it removes the dependency on the precomputed CSV (one fewer
    file to host, and no risk of a stale intermediate file drifting from the raw
    data). The whole chain is plain pandas — no geometry, no GeoPackage — so it
    is cheap and cloud-safe.

    Robust fallback: if the raw CSV is unavailable but the processed CSV exists,
    read that instead, so the app keeps working with whichever file is present.
    """
    try:
        raw = load_cbs_kwb_csv(config.KWB_CLEANED_CSV)
        df = clean_column_names(raw)
        df = standardize_missing_values(df)
        df = select_relevant_kwb_columns(df)
        df = convert_kwb_numeric_columns(df)
        df = create_archetype_counts(df)
        return df
    except Exception:  # noqa: BLE001 — fall back to the precomputed file
        return load_kwb_model_inputs(config.KWB_MODEL_INPUTS_CSV)


def run_peak_analysis(
    area_code: str,
    percentile: float | None = None,
    region_level: str = "Buurt",
    make_figure: bool = True,
) -> AnalysisResult:
    """
    Run the full demand → PV → baseline-exceedance pipeline for one area.

    Parameters
    ----------
    area_code:
        CBS buurt code, e.g. ``"BU19631000"``.
    percentile:
        Reference percentile for the import/export grid limits. Defaults to
        ``config.EXCEEDANCE_REFERENCE_PERCENTILE`` (0.95).
    region_level:
        KWB region level to match the code against (default ``"Buurt"``).
    make_figure:
        When True, build the net-load-with-limits matplotlib figure.
    """
    if percentile is None:
        percentile = config.EXCEEDANCE_REFERENCE_PERCENTILE

    # 1. reference tables ─────────────────────────────────────────────────────
    #    KWB is regenerated in memory from the raw CSV (no precomputed file
    #    needed); energy + NEDU are read from their raw CSVs as in notebook 05.
    kwb_df = _build_kwb_model_inputs()
    energy_df = load_dwelling_energy_table(config.DWELLING_ENERGY_BY_TYPE_CSV)
    nedu_df = load_nedu_profiles(config.NEDU_LOADPROFILES_CSV)

    # 2. select the district ──────────────────────────────────────────────────
    district = select_region_from_kwb(
        kwb_df, district_code=area_code, region_level=region_level
    )
    district_code = district["gwb_code"]
    district_name = district["regio"]
    municipality = district.get("gm_naam", "")

    # 3. demand ───────────────────────────────────────────────────────────────
    total_kwh, avg_kwh_per_dwelling, demand_breakdown = estimate_annual_demand_kwh(
        district, energy_df=energy_df
    )
    demand_df = build_hourly_demand_profile_from_nedu(
        nedu_df,
        annual_demand_kWh=total_kwh,
        district_code=district_code,
        district_name=district_name,
    )

    # 4. PV ───────────────────────────────────────────────────────────────────
    pv_installed_2022 = load_pv_installed_table(config.PV_INSTALLED_2022_CSV)
    pv_municipal_2024 = load_pv_municipal_2024_table(config.PV_MUNICIPAL_2024_CSV)
    pv_municipal_2024 = add_municipality_codes_to_pv_2024(
        pv_municipal_2024, pv_installed_2022
    )
    pv_info = estimate_pv_capacity_for_district(
        district,
        pv_installed_2022=pv_installed_2022,
        pv_municipal_2024=pv_municipal_2024,
        kwb_df=kwb_df,
    )
    capacity_factor_df, pv_profile_source = _resolve_pv_capacity_factor(
        district_code, district_name
    )
    pv_df = build_hourly_pv_profile(
        demand_df["timestamp"],
        pv_capacity_MWp=float(pv_info["pv_capacity_MWp"]),
        capacity_factor_df=capacity_factor_df,
        district_code=district_code,
        district_name=district_name,
    )

    # 5. combine + baseline exceedance ────────────────────────────────────────
    hourly_profile = demand_df.merge(
        pv_df[["timestamp", "pv_generation_MW"]], on="timestamp", how="inner"
    )
    for column in ["district_code", "district_name"]:
        if column in demand_df.columns and column not in hourly_profile.columns:
            hourly_profile[column] = demand_df[column]

    exceedance_df, summary_df = run_baseline_exceedance_analysis(
        hourly_profile, percentile=percentile, timestep_hours=1.0
    )

    # 6. assemble headline metrics ────────────────────────────────────────────
    metrics = summary_df.iloc[0].to_dict()
    metrics["annual_demand_GWh"] = total_kwh / 1e6
    metrics["avg_kwh_per_dwelling"] = avg_kwh_per_dwelling
    metrics["pv_capacity_MWp"] = float(pv_info.get("pv_capacity_MWp", float("nan")))

    figure = None
    if make_figure:
        figure, _ = plot_net_load_with_limits(exceedance_df)

    return AnalysisResult(
        area_code=district_code,
        area_name=district_name,
        municipality=municipality,
        percentile=percentile,
        demand_df=demand_df,
        pv_df=pv_df,
        exceedance_df=exceedance_df,
        summary_df=summary_df,
        metrics=metrics,
        demand_breakdown=demand_breakdown,
        pv_info=dict(pv_info),
        pv_profile_source=pv_profile_source,
        figure=figure,
    )
