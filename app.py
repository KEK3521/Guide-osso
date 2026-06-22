from __future__ import annotations

import contextlib
import base64
import html
import importlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
os.environ.setdefault("MPLBACKEND", "Agg")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import battery_sizing_model as battery_sizing_module  # noqa: E402
import pipeline as pipeline_module  # noqa: E402
from config import (  # noqa: E402
    HTATES_BUFFER_M,
    KWB_MODEL_INPUTS_CSV,
    KWB_MODEL_INPUTS_GPKG,
    MAP_CONTEXT_BUFFER_METERS,
)

battery_sizing_module = importlib.reload(battery_sizing_module)
pipeline_module = importlib.reload(pipeline_module)
run_mode = pipeline_module.run_mode


OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_RESULTS_DIR = OUTPUT_DIR / "results"
DEFAULT_FIGURES_DIR = OUTPUT_DIR / "figures"
SCENARIOS_DIR = OUTPUT_DIR / "scenarios"
MAP_CACHE_DIR = OUTPUT_DIR / "map_cache"
THERMOGIS_MAP_STYLE_VERSION = "geological-power-ramp-v2"

MODE_LABELS = {
    "Base case only": "base",
    "Full analysis": "all",
}

BASE_RESULT_FILES = [
    "base_case_summary.csv",
    "technology_results.csv",
    "baseline_exceedance.csv",
    "run_summary.json",
]

FULL_ANALYSIS_RESULT_FILES = [
    "economic_sensitivity_results.csv",
    "economic_sensitivity_summary.csv",
    "technical_sensitivity_results.csv",
    "technical_sensitivity_summary.csv",
    "technical_sensitivity_general_results.csv",
    "technical_sensitivity_general_summary.csv",
    "technical_sensitivity_technology_specific_results.csv",
    "technical_sensitivity_technology_specific_summary.csv",
]

SENSITIVITY_RESULT_FILES = {
    "economic": [
        "economic_sensitivity_results.csv",
        "economic_sensitivity_summary.csv",
    ],
    "technical": [
        "technical_sensitivity_results.csv",
        "technical_sensitivity_summary.csv",
    ],
    "technical_general": [
        "technical_sensitivity_general_results.csv",
        "technical_sensitivity_general_summary.csv",
    ],
    "technical_specific": [
        "technical_sensitivity_technology_specific_results.csv",
        "technical_sensitivity_technology_specific_summary.csv",
    ],
}


def safe_folder_name(value: str) -> str:
    """Return a Windows-safe, readable folder name."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    safe = re.sub(r"_+", "_", safe).strip("._-")
    return safe or "selected_area"


def pv_profile_option_label(pv_profile_year: int | None) -> str:
    return "PVGIS average 2005-2020" if pv_profile_year is None else f"PVGIS year {int(pv_profile_year)}"


def pv_profile_year_from_label(label: str) -> int | None:
    if "average" in str(label).casefold():
        return None
    match = re.search(r"(\d{4})", str(label))
    return int(match.group(1)) if match else None


def pv_profile_folder_suffix(pv_profile_year: int | None) -> str:
    return "" if pv_profile_year is None else f"_PVGIS_{int(pv_profile_year)}"


def scenario_folder_name(area_code: str, pv_profile_year: int | None = None) -> str:
    """Return the preferred readable cache folder name for an area."""
    code = str(area_code or "").upper()
    if not code:
        return "selected_area"
    name = area_display_name(code)
    label = f"{name}_{code}" if name and name != code else code
    label = f"{label}{pv_profile_folder_suffix(pv_profile_year)}"
    return safe_folder_name(label)


def scenario_output_dir(area_code: str, pv_profile_year: int | None = None) -> Path:
    """Return the cache folder for one selected BU/WK scenario."""
    return SCENARIOS_DIR / scenario_folder_name(area_code, pv_profile_year)


def legacy_scenario_output_dir(area_code: str) -> Path:
    """Return the original code-only cache folder used by older app versions."""
    return SCENARIOS_DIR / str(area_code or "").upper()


def scenario_output_dirs(area_code: str, pv_profile_year: int | None = None) -> list[Path]:
    """Return preferred and legacy cache folders, without duplicates."""
    preferred = scenario_output_dir(area_code, pv_profile_year)
    if pv_profile_year is not None:
        return [preferred]
    legacy = legacy_scenario_output_dir(area_code)
    return [preferred] if preferred == legacy else [preferred, legacy]


def scenario_results_dir(area_code: str, pv_profile_year: int | None = None) -> Path:
    return scenario_output_dir(area_code, pv_profile_year) / "results"


def scenario_figures_dir(area_code: str, pv_profile_year: int | None = None) -> Path:
    return scenario_output_dir(area_code, pv_profile_year) / "figures"


def cached_result_files(
    area_code: str,
    mode: str,
    output_dir: Path | None = None,
    pv_profile_year: int | None = None,
) -> list[Path]:
    results_dir = (output_dir or scenario_output_dir(area_code, pv_profile_year)) / "results"
    names = list(BASE_RESULT_FILES)
    if mode == "all":
        names.extend(FULL_ANALYSIS_RESULT_FILES)
    return [results_dir / name for name in names]


def has_cached_results(area_code: str, mode: str, pv_profile_year: int | None = None) -> bool:
    """Check whether the selected area already has saved outputs for this mode."""
    return any(
        all(path.exists() for path in cached_result_files(area_code, mode, output_dir))
        for output_dir in scenario_output_dirs(area_code, pv_profile_year)
    )


def cached_scenario_output_dir(
    area_code: str,
    mode: str,
    pv_profile_year: int | None = None,
) -> Path:
    """Return the folder to display: cached preferred/legacy folder, else preferred."""
    for output_dir in scenario_output_dirs(area_code, pv_profile_year):
        if all(path.exists() for path in cached_result_files(area_code, mode, output_dir)):
            return output_dir
    for output_dir in scenario_output_dirs(area_code, pv_profile_year):
        if (output_dir / "results" / "technology_results.csv").exists():
            return output_dir
    return scenario_output_dir(area_code, pv_profile_year)


def infer_area_type(area_code: str | None) -> str:
    code = str(area_code or "").upper()
    if code.startswith("BU"):
        return "Buurt"
    if code.startswith("WK"):
        return "Wijk"
    return "n/a"


def validate_area_code(raw_code: str) -> tuple[str | None, str | None, str | None]:
    """Validate BU/WK input and return normalized code, area type, and error."""
    code = raw_code.strip().upper()
    if not code:
        return None, None, "Enter a CBS buurt or wijk code."
    if re.fullmatch(r"BU\d{8}", code):
        return code, "Buurt", None
    if re.fullmatch(r"WK\d{6}", code):
        return code, "Wijk", None
    return (
        None,
        None,
        "Use a CBS buurt code like BU19631000 or a wijk code like WK044800.",
    )


def buurt_prefix_for_area(area_code: str) -> str:
    code = area_code.upper()
    if code.startswith("BU"):
        return code
    if code.startswith("WK"):
        return "BU" + code[2:]
    raise ValueError(f"Unsupported area code for map/stat lookup: {area_code}")


def _clean_area_name(value: Any, fallback: str) -> str:
    name = str(value or "").strip()
    return name if name and name.lower() != "nan" else fallback


def _derive_wijk_name(names: pd.Series, wijk_code: str) -> str:
    clean_names = [
        str(name).strip()
        for name in names.dropna().astype(str)
        if str(name).strip()
    ]
    if not clean_names:
        return wijk_code

    prefix = os.path.commonprefix(clean_names).strip(" -_/")
    if len(prefix) >= 3:
        return prefix

    first_words = [name.split()[0] for name in clean_names if name.split()]
    if first_words and len(set(first_words)) == 1:
        return first_words[0]
    return clean_names[0]


@st.cache_data(show_spinner=False)
def area_selection_options() -> pd.DataFrame:
    """Build searchable buurt and wijk options from the processed CBS/KWB table."""
    kwb = pd.read_csv(KWB_MODEL_INPUTS_CSV, dtype={"gwb_code": str}, low_memory=False)
    kwb = kwb.dropna(subset=["gwb_code"]).copy()
    kwb["gwb_code"] = kwb["gwb_code"].astype(str).str.upper()
    kwb = kwb[kwb["gwb_code"].str.match(r"BU\d{8}", na=False)]

    buurt_rows = []
    for _, row in kwb.iterrows():
        code = str(row["gwb_code"])
        name = _clean_area_name(row.get("regio"), code)
        buurt_rows.append(
            {
                "label": f"{name} ({code})",
                "code": code,
                "area_type": "Buurt",
                "name": name,
                "sort_name": name.casefold(),
            }
        )

    wijk_rows = []
    kwb["wijk_code"] = "WK" + kwb["gwb_code"].str[2:8]
    for wijk_code, group in kwb.groupby("wijk_code", sort=False):
        wijk_name = _derive_wijk_name(group["regio"], wijk_code)
        label_name = wijk_name if wijk_name.lower().startswith("wijk ") else f"Wijk {wijk_name}"
        wijk_rows.append(
            {
                "label": f"{label_name} ({wijk_code})",
                "code": wijk_code,
                "area_type": "Wijk",
                "name": label_name,
                "sort_name": label_name.casefold(),
            }
        )

    options = pd.DataFrame(buurt_rows + wijk_rows)
    return options.sort_values(["sort_name", "area_type", "code"]).reset_index(drop=True)


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return {}


def htates_availability_from_results(results_dir: Path) -> tuple[bool | None, str]:
    cost = read_csv_if_exists(results_dir / "htates_cost_summary.csv")
    if cost is None or cost.empty or "htates_feasible" not in cost.columns:
        return None, ""
    feasible = parse_bool(cost["htates_feasible"].iloc[0])
    reason = ""
    if not feasible and "htates_infeasible_reason" in cost.columns:
        reason = str(cost["htates_infeasible_reason"].iloc[0])
    return feasible, reason


@st.cache_data(show_spinner=False)
def htates_area_thermogis_precheck(area_code: str) -> dict[str, Any]:
    """Count ThermoGIS-HTO cells around the selected CBS area for feasibility context."""
    import geopandas as gpd

    from htates_sizing import compute_geological_power
    from thermogis_ates_loader import load_ates_cells
    from thermogis_processor import cells_to_geodataframe

    code = str(area_code or "").upper()
    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf = gdf[gdf.geometry.notna()].copy()
    selected = _select_geometry_for_area(gdf, code)
    if selected.crs is None:
        selected = selected.set_crs("EPSG:28992")
    elif selected.crs.to_epsg() != 28992:
        selected = selected.to_crs("EPSG:28992")

    df_ates = load_ates_cells()
    df_ates["P_geology_MW"] = compute_geological_power(df_ates)
    cells = cells_to_geodataframe(df_ates)
    selected_buffer = selected.copy()
    selected_buffer["geometry"] = selected.geometry.buffer(HTATES_BUFFER_M)
    clipped = gpd.sjoin(cells, selected_buffer[["geometry"]], how="inner", predicate="within")
    clipped["P_geology_MW"] = pd.to_numeric(clipped["P_geology_MW"], errors="coerce")
    positive = clipped[clipped["P_geology_MW"].fillna(0.0) > 0.0]

    return {
        "calculated_cells_in_buffer": int(len(clipped)),
        "positive_power_cells_in_buffer": int(len(positive)),
        "max_geological_power_MW": float(positive["P_geology_MW"].max()) if not positive.empty else 0.0,
        "mean_geological_power_MW": float(positive["P_geology_MW"].mean()) if not positive.empty else 0.0,
        "buffer_m": float(HTATES_BUFFER_M),
    }


def htates_feasibility_status(area_code: str, results_dir: Path) -> dict[str, Any]:
    """Return a human-readable HT-ATES feasibility diagnosis for the selected area."""
    cost = read_csv_if_exists(results_dir / "htates_cost_summary.csv")
    sizing = read_csv_if_exists(results_dir / "htates_sizing_summary.csv")
    if cost is None or cost.empty:
        return {
            "status": "Not evaluated yet",
            "category": "unknown",
            "message": "Run the base case to evaluate HT-ATES feasibility for this area.",
            "severity": "info",
            "metrics": {},
        }

    cost_row = cost.iloc[0]
    sizing_row = sizing.iloc[0] if sizing is not None and not sizing.empty else pd.Series(dtype="object")
    feasible = parse_bool(cost_row.get("htates_feasible", True), default=True)
    reason = str(cost_row.get("htates_infeasible_reason", "") or "").strip()

    precheck: dict[str, Any] = {}
    try:
        precheck = htates_area_thermogis_precheck(area_code)
    except Exception as exc:
        precheck = {"precheck_error": str(exc)}

    metrics = {
        "ThermoGIS cells in buffer": precheck.get("calculated_cells_in_buffer"),
        "Usable cells with >0 MW": precheck.get("positive_power_cells_in_buffer"),
        "Mean geological power": sizing_row.get("P_geology_single_MW", precheck.get("mean_geological_power_MW")),
        "Installed HT-ATES power": sizing_row.get("P_th_max_MW", cost_row.get("installed_capacity_MW")),
        "Seasonal thermal energy": sizing_row.get("E_season_MWh"),
        "Well depth": cost_row.get("well_depth_m", sizing_row.get("well_depth_m")),
    }

    if not feasible:
        calculated_cells = int(precheck.get("calculated_cells_in_buffer", 0) or 0)
        positive_cells = int(precheck.get("positive_power_cells_in_buffer", 0) or 0)
        if calculated_cells <= 0:
            status = "No ThermoGIS-HTO data in buffer"
            message = (
                f"No calculated ThermoGIS-HTO cells were found within the {HTATES_BUFFER_M:g} m "
                "buffer around this area. HT-ATES is therefore excluded from the app result."
            )
        elif positive_cells <= 0:
            status = "ThermoGIS data available, but no positive geological power"
            message = (
                f"ThermoGIS-HTO cells exist within the {HTATES_BUFFER_M:g} m buffer, but none "
                "has positive geological power in the simplified model. HT-ATES is excluded."
            )
        else:
            status = "HT-ATES infeasible after sizing check"
            message = reason or "The saved HT-ATES result reports infeasible sizing for this area."
        return {
            "status": status,
            "category": "infeasible",
            "message": message,
            "reason": reason,
            "severity": "warning",
            "metrics": metrics,
            "precheck": precheck,
        }

    p_geo = pd.to_numeric(pd.Series([sizing_row.get("P_geology_single_MW")]), errors="coerce").iloc[0]
    p_inst = pd.to_numeric(pd.Series([sizing_row.get("P_th_max_MW", cost_row.get("installed_capacity_MW"))]), errors="coerce").iloc[0]
    e_geo = pd.to_numeric(pd.Series([sizing_row.get("E_geology_single_MWh_per_year")]), errors="coerce").iloc[0]
    e_inst = pd.to_numeric(pd.Series([sizing_row.get("E_season_MWh")]), errors="coerce").iloc[0]

    power_geology_bound = pd.notna(p_geo) and pd.notna(p_inst) and p_geo > 0 and p_inst >= 0.98 * p_geo
    energy_geology_bound = pd.notna(e_geo) and pd.notna(e_inst) and e_geo > 0 and e_inst >= 0.98 * e_geo
    if power_geology_bound or energy_geology_bound:
        status = "HT-ATES feasible: geology-bound"
        message = (
            "HT-ATES is feasible, but the installed size is limited by the available "
            "ThermoGIS-derived geological capacity rather than by the local exceedance target."
        )
        category = "geology-bound"
    else:
        status = "HT-ATES feasible: demand-bound"
        message = (
            "HT-ATES is feasible, and the current case is demand-bound: the selected area's "
            "grid exceedance relief requirement is smaller than the available geological capacity."
        )
        category = "demand-bound"

    return {
        "status": status,
        "category": category,
        "message": message,
        "severity": "success",
        "metrics": metrics,
        "precheck": precheck,
    }


def parse_bool(value: Any, default: bool = True) -> bool:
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


def render_htates_thermogis_context_expander() -> None:
    with st.expander("What does HT-ATES availability mean?"):
        st.markdown(
            """
            The HT-ATES assessment in this app uses the calculated
            **ThermoGIS-HTO Zand van Brussel Laagpakket (NLDOBR)** aquifer layer.
            At the time of this model setup, this was the calculated HTO layer
            available in the ThermoGIS-HTO mapviewer for HT-ATES potential.

            If no valid cells are found for the selected area, the model treats
            HT-ATES as unavailable for this app run. This should be interpreted
            as a **ThermoGIS-HTO data/model limitation**, not as proof that
            underground thermal storage is physically impossible. Other aquifers
            or formations may be relevant, but they are not included in the
            current calculated ThermoGIS-HTO layer used by this model.

            The “year 15” power values represent ThermoGIS steady-state-style
            HT-ATES performance after repeated seasonal operation, rather than
            first-year performance.

            Source: [ThermoGIS](https://www.thermogis.nl/en?trk=public_post_main-feed-card_reshare-text)
            """
        )


def _format_feasibility_value(label: str, value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "n/a"
    except (TypeError, ValueError):
        pass
    if "cells" in label.casefold():
        return f"{float(value):,.0f}"
    if "power" in label.casefold():
        return f"{float(value):,.2f} MW"
    if "energy" in label.casefold():
        return f"{float(value):,.0f} MWhth"
    if "depth" in label.casefold():
        return f"{float(value):,.0f} m"
    return str(value)


def render_htates_feasibility_card(area_code: str, results_dir: Path) -> None:
    """Show HT-ATES feasibility logic as a compact decision-support card."""
    status = htates_feasibility_status(area_code, results_dir)
    with st.container(border=True):
        st.subheader("HT-ATES feasibility")
        severity = status.get("severity")
        message = f"**{status.get('status', 'HT-ATES status unknown')}**  \n{status.get('message', '')}"
        if severity == "success":
            st.success(message)
        elif severity == "warning":
            st.warning(message)
        else:
            st.info(message)

        metrics = status.get("metrics", {}) or {}
        cols = st.columns(3)
        for idx, (label, value) in enumerate(metrics.items()):
            cols[idx % 3].metric(label, _format_feasibility_value(label, value))

        precheck_error = (status.get("precheck") or {}).get("precheck_error")
        if precheck_error:
            st.caption(f"ThermoGIS pre-check could not be calculated: {precheck_error}")
        if status.get("category") in {"infeasible", "unknown"}:
            render_htates_thermogis_context_expander()


def format_number(value: Any, digits: int = 1, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if pd.isna(number):
        return "n/a"
    return f"{number:,.{digits}f}{suffix}"


def format_compact_number(value: Any, digits: int = 0, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if pd.isna(number):
        return "n/a"
    return f"{number:,.{digits}f}{suffix}"


def render_landing_header() -> None:
    st.markdown(
        """
        <div class="app-hero">
            <div class="app-eyebrow">Guidehouse MSc Energy Science decision-support model</div>
            <h1>Grid Exceedance Relief Decision Tool</h1>
            <p>
                Compare HT-ATES, modular community batteries and aggregated home batteries
                for import- and export-side grid exceedance relief in Dutch residential areas.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    cols[0].caption("Positive net load = electricity import")
    cols[1].caption("Negative net load = electricity export")
    cols[2].caption("Main KPI = LCER [EUR/MWh]")
    cols[3].caption("Dispatch and costs reuse the saved model outputs")


def section_container():
    """Return a bordered Streamlit container when available."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def _best_lcer_row(technology_df: pd.DataFrame | None) -> pd.Series | None:
    if technology_df is None or technology_df.empty or "lcer_eur_per_mwh" not in technology_df.columns:
        return None
    ranked = technology_df.copy()
    ranked["lcer_eur_per_mwh"] = pd.to_numeric(ranked["lcer_eur_per_mwh"], errors="coerce")
    ranked = ranked.dropna(subset=["lcer_eur_per_mwh"])
    if ranked.empty:
        return None
    return ranked.sort_values("lcer_eur_per_mwh").iloc[0]


def render_run_summary_card(
    run_summary: dict[str, Any],
    baseline_df: pd.DataFrame | None,
    technology_df: pd.DataFrame | None,
    area_code: str,
    pv_profile_label: str,
) -> None:
    """Show a compact dashboard card for the active scenario."""
    district = run_summary.get("district", {}) if isinstance(run_summary, dict) else {}
    area_name = district.get("district_name") if isinstance(district, dict) else None
    area_label = area_name or area_display_name(area_code) or str(area_code)
    percentile = run_summary.get("percentile") if isinstance(run_summary, dict) else None
    baseline = baseline_df.iloc[0] if baseline_df is not None and not baseline_df.empty else pd.Series(dtype="object")
    best = _best_lcer_row(technology_df)
    best_technology = str(best["technology"]) if best is not None else "n/a"
    best_lcer = best.get("lcer_eur_per_mwh") if best is not None else None
    try:
        card = st.container(border=True)
    except TypeError:
        card = st.container()
    with card:
        st.markdown("#### Scenario run summary")
        top = st.columns([1.4, 1.0, 1.0])
        top[0].metric("Selected area", area_label)
        top[1].metric("PV profile", pv_profile_label.replace("PVGIS ", ""))
        top[2].metric(
            "Reference percentile",
            f"P{float(percentile) * 100:g}" if percentile is not None else "n/a",
        )

        bottom = st.columns(4)
        bottom[0].metric(
            "Total baseline exceedance",
            format_number(baseline.get("annual_total_exceedance_MWh"), 1, " MWh/year"),
        )
        bottom[1].metric(
            "Import / export limits",
            (
                f"{format_number(baseline.get('import_limit_MW'), 3, ' MW')} / "
                f"{format_number(baseline.get('export_limit_MW'), 3, ' MW')}"
            ),
        )
        bottom[2].metric("Best technology", best_technology)
        bottom[3].metric("Best LCER", format_compact_number(best_lcer, 0, " EUR/MWh"))


def display_metric_row(baseline: pd.Series) -> None:
    cols = st.columns(3)
    cols[0].metric(
        "Import exceedance",
        format_number(baseline.get("annual_import_exceedance_MWh"), 1, " MWh/year"),
    )
    cols[1].metric(
        "Export exceedance",
        format_number(baseline.get("annual_export_exceedance_MWh"), 1, " MWh/year"),
    )
    cols[2].metric(
        "Total exceedance",
        format_number(baseline.get("annual_total_exceedance_MWh"), 1, " MWh/year"),
    )

    cols = st.columns(2)
    cols[0].metric(
        "Import reference limit",
        format_number(baseline.get("import_limit_MW"), 3, " MW"),
        help=(
            "Fixed baseline import threshold used to measure grid exceedance relief. "
            "Positive net load above this value is counted as import-side exceedance. "
            "In the base case this is calculated from the selected reference percentile."
        ),
    )
    cols[1].metric(
        "Export reference limit",
        format_number(baseline.get("export_limit_MW"), 3, " MW"),
        help=(
            "Fixed baseline export threshold used to measure grid exceedance relief. "
            "Negative net load below this value, shown as export magnitude, is counted "
            "as export-side exceedance. In the base case this is calculated from the "
            "selected reference percentile."
        ),
    )


def _baseline_net_load_chart(profile: pd.DataFrame):
    import plotly.graph_objects as go

    data = profile.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    import_limit = float(data["import_limit_MW"].iloc[0])
    export_limit = float(data["export_limit_MW"].iloc[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["net_load_MW"],
            mode="lines",
            name="Net load",
            line={"color": "#2B8CBE", "width": 1},
        )
    )
    fig.add_hline(
        y=import_limit,
        line_dash="dash",
        line_color="#2b6cb0",
        annotation_text="Import limit",
        annotation_position="top right",
    )
    fig.add_hline(
        y=-export_limit,
        line_dash="dash",
        line_color="#dd6b20",
        annotation_text="Export limit",
        annotation_position="bottom right",
    )
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.45)", line_width=1)
    fig.update_layout(
        title="Net load with import/export reference limits",
        height=390,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        xaxis_title="Timestamp",
        yaxis_title="MW",
        showlegend=True,
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def _baseline_exceedance_chart(profile: pd.DataFrame):
    import plotly.graph_objects as go

    data = profile.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=data["timestamp"],
            y=data["import_exceedance_MW"],
            name="Import exceedance",
            marker_color="#2B8CBE",
        )
    )
    fig.add_trace(
        go.Bar(
            x=data["timestamp"],
            y=data["export_exceedance_MW"],
            name="Export exceedance",
            marker_color="#F28E2B",
        )
    )
    fig.update_layout(
        title="Hourly baseline exceedance",
        height=390,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        xaxis_title="Timestamp",
        yaxis_title="MW above reference limit",
        barmode="overlay",
        bargap=0,
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def render_baseline_exceedance_summary(
    baseline: pd.Series,
    baseline_profile: pd.DataFrame | None,
    area_code: str,
) -> None:
    """Render interactive baseline charts plus exceedance metrics."""
    st.subheader("Baseline exceedance summary")
    if baseline_profile is not None and not baseline_profile.empty:
        view = st.radio(
            "Baseline chart view",
            ["Net load", "Hourly exceedance"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"baseline-chart-view-{area_code}",
        )
        if view == "Net load":
            st.plotly_chart(
                _baseline_net_load_chart(baseline_profile),
                use_container_width=True,
                theme="streamlit",
            )
        else:
            st.plotly_chart(
                _baseline_exceedance_chart(baseline_profile),
                use_container_width=True,
                theme="streamlit",
            )
        st.caption(
            "Interactive baseline profile for the selected CBS area. Positive net load is import; negative net load is export."
        )
    else:
        st.warning("Baseline time-series profile is missing, so the interactive baseline charts cannot be shown.")

    display_metric_row(baseline)
    with st.expander("Baseline table"):
        show_dataframe(pd.DataFrame([baseline]))


def get_dwelling_count(
    run_summary: dict[str, Any],
    technology_results: pd.DataFrame | None,
) -> float | None:
    district = run_summary.get("district", {})
    for value in [
        district.get("n_dwellings") if isinstance(district, dict) else None,
        None
        if technology_results is None or "n_dwellings" not in technology_results.columns
        else technology_results["n_dwellings"].dropna().iloc[0]
        if technology_results["n_dwellings"].notna().any()
        else None,
    ]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if pd.notna(number) and number > 0:
            return number

    profile_path = PROJECT_ROOT / "data" / "processed" / "hourly_demand_pv_profile.csv"
    profile = read_csv_if_exists(profile_path)
    if profile is not None and "n_dwellings" in profile.columns and not profile.empty:
        number = pd.to_numeric(profile["n_dwellings"], errors="coerce").dropna()
        if not number.empty and float(number.iloc[0]) > 0:
            return float(number.iloc[0])
    return None


def get_household_count(
    run_summary: dict[str, Any],
    technology_results: pd.DataFrame | None,
) -> float | None:
    """Return the active household count from summary/results if available."""
    district = run_summary.get("district", {}) if isinstance(run_summary, dict) else {}
    for value in [
        district.get("n_households") if isinstance(district, dict) else None,
        None
        if technology_results is None or "n_households" not in technology_results.columns
        else technology_results["n_households"].dropna().iloc[0]
        if technology_results["n_households"].notna().any()
        else None,
    ]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if pd.notna(number) and number > 0:
            return number
    return None


def ensure_selected_area_map(area_code: str, figures_dir: Path) -> Path | None:
    """Return the selected-area map path, creating it if needed."""
    code = str(area_code or "").upper()
    if not code:
        return None
    area_map_file = figures_dir / f"selected_area_context_map_{code}.png"
    if area_map_file.exists():
        return area_map_file
    try:
        return Path(build_selected_area_map(code, str(figures_dir)))
    except Exception as exc:
        st.warning(f"Could not create selected-area map: {exc}")
        return None


def _select_geometry_for_area(gdf, area_code: str):
    """Select BU geometry or dissolve BU geometries for a WK area."""
    code = str(area_code or "").upper()
    gdf = gdf.copy()
    gdf["buurtcode_upper"] = gdf["buurtcode"].astype(str).str.upper()
    gdf["wijkcode_upper"] = gdf["wijkcode"].astype(str).str.upper()
    if code.startswith("BU"):
        selected = gdf[gdf["buurtcode_upper"] == code].copy()
    elif code.startswith("WK"):
        selected = gdf[gdf["wijkcode_upper"] == code].copy()
    else:
        selected = gdf[gdf["buurtcode_upper"].str.startswith("BU" + code[2:])].copy()
    if selected.empty:
        raise ValueError(f"No geometry found for {area_code}.")
    return selected


@st.cache_data(show_spinner=False)
def thermogis_availability_overlay(max_points_per_layer: int = 2_000) -> dict[str, Any]:
    """Return lightweight ThermoGIS-HTO point and coverage overlays."""
    from htates_sizing import compute_geological_power
    from thermogis_ates_loader import load_ates_cells
    from thermogis_processor import cells_to_geodataframe

    df_ates = load_ates_cells(variables=["power", "flow_rate"])
    df_ates["power"] = pd.to_numeric(df_ates["power"], errors="coerce")
    df_ates["P_geology_MW"] = compute_geological_power(df_ates)
    cells = cells_to_geodataframe(df_ates)
    cells["thermogis_power_MW"] = pd.to_numeric(cells["power"], errors="coerce")
    cells["P_geology_MW"] = pd.to_numeric(cells["P_geology_MW"], errors="coerce")
    cells["availability"] = cells["P_geology_MW"].fillna(0).gt(0).map(
        {True: "Usable HT-ATES cell", False: "Calculated ThermoGIS-HTO cell"}
    )
    visual_cells = cells.to_crs("EPSG:4326")
    visual_points = pd.DataFrame(
        {
            "lon": visual_cells.geometry.x,
            "lat": visual_cells.geometry.y,
            "availability": visual_cells["availability"],
        }
    )

    sampled = []
    for availability, subset in cells.groupby("availability", sort=False):
        if len(subset) > max_points_per_layer:
            subset = subset.sample(n=max_points_per_layer, random_state=42)
        sampled.append(subset)
    sampled_cells = pd.concat(sampled, ignore_index=True)
    point_overlay = sampled_cells.to_crs("EPSG:4326")
    points = pd.DataFrame(
        {
            "rd_x": sampled_cells.geometry.x,
            "rd_y": sampled_cells.geometry.y,
            "lon": point_overlay.geometry.x,
            "lat": point_overlay.geometry.y,
            "thermogis_power_MW": point_overlay["thermogis_power_MW"],
            "P_geology_MW": point_overlay["P_geology_MW"],
            "availability": point_overlay["availability"],
        }
    )
    return {"visual_points": visual_points, "hover_points": points}


def _image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@st.cache_data(show_spinner=False)
def ensure_thermogis_background_map() -> dict[str, Any]:
    """Create or reuse a static ThermoGIS suitability background map."""
    import geopandas as gpd
    import numpy as np
    from PIL import Image, ImageDraw

    from src.config import CP_WATER, HTATES_DELTA_T, RHO_WATER
    from thermogis_ates_loader import load_ates_grid

    MAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = MAP_CACHE_DIR / "thermogis_hto_netherlands_geological_power_background.png"
    meta_path = MAP_CACHE_DIR / "thermogis_hto_netherlands_geological_power_background.json"
    if png_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"path": str(png_path), **meta}

    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf["gemeentenaam"].astype(str).str.lower() != "buitenland"].copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:28992")
    elif gdf.crs.to_epsg() != 28992:
        gdf = gdf.to_crs("EPSG:28992")

    water_mask = gdf["water"].astype(str).str.upper().eq("JA")
    water = gdf.loc[water_mask].copy()
    land = gdf.loc[~water_mask].copy()
    land_context = land.dissolve(by="gemeentenaam", as_index=False)

    minx, miny, maxx, maxy = gdf.total_bounds
    pad_x = (maxx - minx) * 0.025
    pad_y = (maxy - miny) * 0.025
    bounds = {
        "minx": float(minx - pad_x),
        "miny": float(miny - pad_y),
        "maxx": float(maxx + pad_x),
        "maxy": float(maxy + pad_y),
    }

    width_px = 1200
    height_px = int(width_px * (bounds["maxy"] - bounds["miny"]) / (bounds["maxx"] - bounds["minx"]))

    def to_pixel(x: float, y: float) -> tuple[int, int]:
        px = int(round((x - bounds["minx"]) / (bounds["maxx"] - bounds["minx"]) * width_px))
        py = int(round((bounds["maxy"] - y) / (bounds["maxy"] - bounds["miny"]) * height_px))
        return px, py

    def draw_geometry(
        draw: ImageDraw.ImageDraw,
        geometry,
        fill: tuple[int, int, int, int] | None = None,
        outline: tuple[int, int, int, int] | None = None,
        width: int = 1,
    ) -> None:
        if geometry is None or geometry.is_empty:
            return
        geom_type = geometry.geom_type
        if geom_type == "Polygon":
            rings = [geometry.exterior]
        elif geom_type == "MultiPolygon":
            rings = [polygon.exterior for polygon in geometry.geoms]
        else:
            return
        for ring in rings:
            coords = [to_pixel(float(x), float(y)) for x, y in ring.coords]
            if len(coords) < 3:
                continue
            if fill is not None:
                draw.polygon(coords, fill=fill)
            if outline is not None:
                draw.line(coords + [coords[0]], fill=outline, width=width)

    def power_to_rgba(power_mw: float) -> tuple[int, int, int, int]:
        """Map geological power to a blue-green-yellow-orange suitability ramp."""
        stops = [
            (0.0, (43, 91, 145, 100)),
            (0.1, (42, 157, 113, 128)),
            (0.75, (64, 176, 113, 138)),
            (1.5, (238, 210, 83, 152)),
            (2.5, (232, 126, 46, 176)),
            (3.5, (190, 73, 37, 190)),
        ]
        value = float(power_mw)
        if value <= 0.0:
            return stops[0][1]
        for (left_value, left_color), (right_value, right_color) in zip(stops, stops[1:]):
            if value <= right_value:
                fraction = (value - left_value) / (right_value - left_value)
                return tuple(
                    int(round(left_color[channel] + fraction * (right_color[channel] - left_color[channel])))
                    for channel in range(4)
                )
        return stops[-1][1]

    flow_grid = load_ates_grid("flow_rate")
    xs = flow_grid.x.values
    ys = flow_grid.y.values
    dx = float(abs(xs[1] - xs[0]))
    dy = float(abs(ys[1] - ys[0]))

    flow_values = np.asarray(flow_grid.values, dtype="float64")
    geological_power_values = flow_values * CP_WATER * RHO_WATER * HTATES_DELTA_T / (3600.0 * 1e6)
    calculated = np.isfinite(geological_power_values)

    image = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    base_draw = ImageDraw.Draw(image, "RGBA")
    for geometry in land_context.geometry:
        draw_geometry(base_draw, geometry, fill=(217, 225, 231, 185))
    for geometry in water.geometry:
        draw_geometry(base_draw, geometry, fill=(68, 103, 122, 130))

    thermogis_layer = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    thermogis_draw = ImageDraw.Draw(thermogis_layer, "RGBA")
    for y_idx, y in enumerate(ys):
        for x_idx, x in enumerate(xs):
            if not calculated[y_idx, x_idx]:
                continue
            x0, y0 = to_pixel(float(x - dx / 2.0), float(y - dy / 2.0))
            x1, y1 = to_pixel(float(x + dx / 2.0), float(y + dy / 2.0))
            rect = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            thermogis_draw.rectangle(rect, fill=power_to_rgba(geological_power_values[y_idx, x_idx]))
    image = Image.alpha_composite(image, thermogis_layer)

    line_draw = ImageDraw.Draw(image, "RGBA")
    for geometry in land_context.geometry:
        draw_geometry(line_draw, geometry, outline=(95, 118, 134, 105), width=1)
    for geometry in water.geometry:
        draw_geometry(line_draw, geometry, outline=(51, 91, 111, 95), width=1)

    image.save(png_path)

    meta = {
        "bounds": bounds,
        "power_scale": {
            "unit": "MW",
            "label": "Estimated geological power",
            "stops": [
                {"value": 0.0, "color": "blue: no geological power"},
                {"value": 0.1, "color": "green: first positive potential"},
                {"value": 0.75, "color": "green"},
                {"value": 1.5, "color": "yellow"},
                {"value": 2.5, "color": "orange"},
                {"value": 3.5, "color": "dark orange"},
            ],
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"path": str(png_path), **meta}


def _add_selected_area_cartesian_traces(fig, selected_geom, area_label: str) -> None:
    import plotly.graph_objects as go

    first = True
    for _, row in selected_geom.iterrows():
        for xs, ys in _geometry_line_coords(row.geometry):
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(220,38,38,0.28)",
                    line={"color": "#EF4444", "width": 3.0},
                    name="Selected area" if first else None,
                    showlegend=first,
                    hovertemplate=f"{area_label}<extra></extra>",
                )
            )
            first = False


@st.cache_data(show_spinner=False)
def make_interactive_thermogis_background_map(
    area_code: str,
    area_name: str,
    map_style_version: str = THERMOGIS_MAP_STYLE_VERSION,
):
    """Create a fast map with static ThermoGIS background and interactive selected area."""
    import geopandas as gpd
    import plotly.graph_objects as go

    _ = map_style_version

    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf["gemeentenaam"].astype(str).str.lower() != "buitenland"].copy()
    selected = _select_geometry_for_area(gdf, area_code)
    if selected.crs is None:
        selected = selected.set_crs("EPSG:28992")
    elif selected.crs.to_epsg() != 28992:
        selected = selected.to_crs("EPSG:28992")
    selected_geom = selected.dissolve()
    selected_geom["geometry"] = selected_geom.geometry.simplify(25, preserve_topology=True)

    background = ensure_thermogis_background_map()
    bounds = background["bounds"]
    fig = go.Figure()
    fig.add_layout_image(
        {
            "source": _image_data_uri(Path(background["path"])),
            "xref": "x",
            "yref": "y",
            "x": bounds["minx"],
            "y": bounds["maxy"],
            "sizex": bounds["maxx"] - bounds["minx"],
            "sizey": bounds["maxy"] - bounds["miny"],
            "sizing": "stretch",
            "opacity": 1.0,
            "layer": "below",
        }
    )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(43,91,145,0.86)"},
            name="0.00 MW geological power",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(42,157,113,0.86)"},
            name=">0.10 MW",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(64,176,113,0.88)"},
            name="~0.75 MW",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(238,210,83,0.92)"},
            name="~1.50 MW",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(232,126,46,0.94)"},
            name="~2.50 MW",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 11, "color": "rgba(190,73,37,0.96)"},
            name="Highest geological power",
            hoverinfo="skip",
        )
    )

    _add_selected_area_cartesian_traces(
        fig,
        selected_geom,
        f"{area_name} ({str(area_code).upper()})",
    )

    overlay = thermogis_availability_overlay()
    for availability in ["Calculated ThermoGIS-HTO cell", "Usable HT-ATES cell"]:
        subset = overlay["hover_points"][overlay["hover_points"]["availability"] == availability]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["rd_x"],
                y=subset["rd_y"],
                mode="markers",
                marker={"size": 6, "color": "rgba(255,255,255,0.01)", "line": {"width": 0}},
                name=availability,
                showlegend=False,
                customdata=subset[["thermogis_power_MW", "P_geology_MW"]],
                hovertemplate=(
                    f"{availability}<br>"
                    "ThermoGIS year-15 HTO power: %{customdata[0]:.2f} MW<br>"
                    "Estimated geological power: %{customdata[1]:.2f} MW<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(
        range=[bounds["minx"], bounds["maxx"]],
        visible=False,
        constrain="domain",
    )
    fig.update_yaxes(
        range=[bounds["miny"], bounds["maxy"]],
        visible=False,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        title="Selected CBS area and ThermoGIS-HTO geological-power suitability",
        height=560,
        margin={"l": 0, "r": 165, "t": 45, "b": 0},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend={
            "title": {"text": "Estimated geological power"},
            "orientation": "v",
            "y": 0.5,
            "x": 1.01,
            "xanchor": "left",
            "yanchor": "middle",
        },
        dragmode="pan",
    )
    return fig


@st.cache_data(show_spinner=False)
def make_interactive_area_map(
    area_code: str,
    area_name: str,
    show_thermogis_overlay: bool = False,
    map_style_version: str = THERMOGIS_MAP_STYLE_VERSION,
):
    """Create a zoomable Netherlands map with the selected CBS area highlighted."""
    import plotly.graph_objects as go
    import geopandas as gpd

    if show_thermogis_overlay:
        return make_interactive_thermogis_background_map(
            area_code,
            area_name,
            map_style_version,
        )

    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf["gemeentenaam"].astype(str).str.lower() != "buitenland"].copy()
    selected = _select_geometry_for_area(gdf, area_code)

    water_mask = gdf["water"].astype(str).str.upper().eq("JA")
    water = gdf.loc[water_mask, ["buurtcode", "buurtnaam", "geometry"]].copy()
    land = gdf.loc[~water_mask, ["gemeentenaam", "geometry"]].copy()

    land_context = land.dissolve(by="gemeentenaam", as_index=False)
    land_context = land_context.to_crs("EPSG:28992")
    land_context["geometry"] = land_context.geometry.simplify(325, preserve_topology=True)
    land_context = land_context.to_crs("EPSG:4326")
    land_context["map_id"] = "land-" + land_context.index.astype(str)

    water_context = water.to_crs("EPSG:28992")
    water_context["geometry"] = water_context.geometry.simplify(450, preserve_topology=True)
    water_context = water_context.to_crs("EPSG:4326")
    water_context["map_id"] = "water-" + water_context.index.astype(str)

    selected_geom = selected.dissolve()
    selected_geom = selected_geom.to_crs("EPSG:28992")
    selected_geom["geometry"] = selected_geom.geometry.simplify(25, preserve_topology=True)
    selected_geom = selected_geom.to_crs("EPSG:4326")
    selected_geom["map_id"] = ["selected"]
    selected_geom["area_label"] = [f"{area_name} ({str(area_code).upper()})"]

    fig = go.Figure()
    if not water_context.empty:
        fig.add_trace(
            go.Choropleth(
                geojson=json.loads(water_context.to_json()),
                locations=water_context["map_id"],
                z=[0] * len(water_context),
                featureidkey="properties.map_id",
                colorscale=[[0, "rgba(125,190,220,0.36)"], [1, "rgba(125,190,220,0.36)"]],
                marker_line_color="rgba(90,145,175,0.42)",
                marker_line_width=0.35,
                showscale=False,
                customdata=water_context["buurtnaam"].fillna("Water"),
                hovertemplate="Water area: %{customdata}<extra></extra>",
                name="Water",
            )
        )
    fig.add_trace(
        go.Choropleth(
            geojson=json.loads(land_context.to_json()),
            locations=land_context["map_id"],
            z=[0] * len(land_context),
            featureidkey="properties.map_id",
            colorscale=[[0, "rgba(232,237,241,0.72)"], [1, "rgba(232,237,241,0.72)"]],
            marker_line_color="rgba(115,135,150,0.42)",
            marker_line_width=0.38,
            showscale=False,
            customdata=land_context["gemeentenaam"],
            hovertemplate="Municipality: %{customdata}<extra></extra>",
            name="Municipalities",
        )
    )
    if show_thermogis_overlay:
        overlay = thermogis_availability_overlay()
        visual_points = overlay["visual_points"]
        for availability, color, size in [
            ("Calculated ThermoGIS-HTO cell", "rgba(96,165,250,0.44)", 3.8),
            ("Usable HT-ATES cell", "rgba(34,197,94,0.58)", 4.1),
        ]:
            subset = visual_points[visual_points["availability"] == availability]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scattergeo(
                    lon=subset["lon"],
                    lat=subset["lat"],
                    mode="markers",
                    marker={
                        "size": size,
                        "color": color,
                        "symbol": "square",
                        "line": {"width": 0},
                    },
                    hoverinfo="skip",
                    name=availability.replace(" cell", " coverage"),
                    showlegend=True,
                )
            )
        points = overlay["hover_points"]
        for availability, color, size in [
            ("Calculated ThermoGIS-HTO cell", "rgba(96,165,250,0.05)", 4.0),
            ("Usable HT-ATES cell", "rgba(34,197,94,0.06)", 4.0),
        ]:
            subset = points[points["availability"] == availability]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scattergeo(
                    lon=subset["lon"],
                    lat=subset["lat"],
                    mode="markers",
                    marker={
                        "size": size,
                        "color": color,
                        "line": {"width": 0},
                    },
                    name=availability,
                    showlegend=False,
                    customdata=subset[["P_geology_MW"]],
                    hovertemplate=(
                        f"{availability}<br>"
                        "Geological power: %{customdata[0]:.2f} MW<extra></extra>"
                    ),
                )
            )
    fig.add_trace(
        go.Choropleth(
            geojson=json.loads(selected_geom.to_json()),
            locations=selected_geom["map_id"],
            z=[1],
            featureidkey="properties.map_id",
            colorscale=[[0, "rgba(220,38,38,0.32)"], [1, "rgba(220,38,38,0.32)"]],
            marker_line_color="#EF4444",
            marker_line_width=3.0,
            showscale=False,
            customdata=selected_geom["area_label"],
            hovertemplate="%{customdata}<extra></extra>",
            name="Selected area",
        )
    )
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        projection_type="mercator",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        title="Selected CBS area in the Netherlands",
        height=560,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        showlegend=show_thermogis_overlay,
        legend={
            "orientation": "h",
            "y": -0.02,
            "x": 0.5,
            "xanchor": "center",
        },
    )
    return fig


def show_area_overview_card(
    area_code: str,
    area_type: str,
    area_name: str,
    dwelling_count: float | None,
    household_count: float | None,
    figures_dir: Path,
) -> None:
    """Show selected-area metadata next to a compact map."""
    st.markdown('<div class="area-overview">', unsafe_allow_html=True)
    left, right = st.columns([1.0, 1.05], gap="large", vertical_alignment="center")
    with left:
        st.subheader("Selected area")
        top_cols = st.columns(2)
        top_cols[0].metric("CBS code", area_code or "n/a")
        top_cols[1].metric("Area type", area_type or "n/a")
        st.metric("Area name", area_name or "selected area")
        bottom_cols = st.columns(2)
        bottom_cols[0].metric(
            "Dwellings",
            f"{dwelling_count:,.0f}" if dwelling_count is not None else "n/a",
        )
        bottom_cols[1].metric(
            "Active households",
            f"{household_count:,.0f}" if household_count is not None else "n/a",
        )
        try:
            stats = load_dwelling_stats(area_code)
        except Exception as exc:
            st.warning(f"Could not load housing data for {area_code}: {exc}")
        else:
            view = st.radio(
                "Housing detail view",
                ["Table", "Bar chart"],
                horizontal=True,
                label_visibility="collapsed",
                key=f"housing-view-{area_code}",
            )
            if view == "Table":
                table_df = stats.copy()
                table_df["Value"] = pd.to_numeric(table_df["Value"], errors="coerce")
                st.dataframe(
                    table_df.style.format({"Value": "{:,.0f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.plotly_chart(
                    make_dwelling_archetype_chart(stats, area_name),
                    use_container_width=True,
                    theme="streamlit",
                )
            st.caption("Housing data is calculated from the selected CBS/KWB area data.")
    with right:
        map_view = st.radio(
            "Map view",
            ["Area map", "HT-ATES depth map"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"map-view-{area_code}",
        )
        if map_view == "Area map":
            show_thermogis_overlay = st.checkbox(
                "Show ThermoGIS-HTO data overlay",
                value=False,
                help=(
                    "Adds the national ThermoGIS-HTO grid used by the HT-ATES model. "
                    "The pre-rendered background colours estimated geological power: "
                    "blue means 0.00 MW, green starts above roughly 0.10 MW, and "
                    "yellow/orange marks higher suitability."
                ),
                key=f"thermogis-overlay-{area_code}",
            )
            try:
                st.plotly_chart(
                    make_interactive_area_map(
                        area_code,
                        area_name,
                        show_thermogis_overlay,
                        THERMOGIS_MAP_STYLE_VERSION,
                    ),
                    use_container_width=True,
                    theme="streamlit",
                    config={"scrollZoom": True},
                )
                if show_thermogis_overlay:
                    st.caption(
                        "Zoomable CBS area map. The selected area is red; the ThermoGIS-HTO "
                        "background colours estimated geological power from 0.00 MW in blue "
                        "towards higher yellow/orange values. Sparse invisible points provide "
                        "hover details."
                    )
                else:
                    st.caption("Zoomable CBS area map. The selected area is highlighted in red.")
            except Exception as exc:
                st.warning(f"Could not create interactive area map: {exc}")
                area_map_file = ensure_selected_area_map(area_code, figures_dir)
                if area_map_file is not None and area_map_file.exists():
                    st.image(
                        str(area_map_file),
                        caption=f"Selected area map - {area_name}",
                        use_container_width=True,
                    )
                else:
                    st.info("Selected-area map is not available yet.")
        else:
            try:
                depth_fig = make_interactive_htates_depth_map(area_code)
            except Exception as exc:
                st.warning(f"Could not create interactive HT-ATES depth map: {exc}")
                depth_fig = None

            if depth_fig is not None:
                st.plotly_chart(
                    depth_fig,
                    use_container_width=True,
                    theme="streamlit",
                    config={"scrollZoom": True},
                )
                st.caption("Smooth interpolated well-depth surface from viable ThermoGIS cells.")
                render_htates_thermogis_context_expander()
            else:
                depth_map_file = ensure_htates_depth_map(area_code, figures_dir)
                if depth_map_file is not None and depth_map_file.exists():
                    st.image(
                        str(depth_map_file),
                        caption="HT-ATES viable cells and depth",
                        use_container_width=True,
                    )
                    render_htates_thermogis_context_expander()
                else:
                    st.info(
                        "No HT-ATES depth map is available for this area. "
                        "This can happen when no viable ThermoGIS cells are found nearby."
                    )
                    render_htates_thermogis_context_expander()
    st.markdown("</div>", unsafe_allow_html=True)


def ensure_htates_depth_map(area_code: str, figures_dir: Path) -> Path | None:
    """Return the HT-ATES depth map path, creating it if needed."""
    code = str(area_code or "").upper()
    if not code:
        return None
    depth_map_file = figures_dir / f"selected_area_htates_depth_map_{code}.png"
    if depth_map_file.exists():
        return depth_map_file
    try:
        depth_map_path = build_htates_depth_map(code, str(figures_dir))
        return Path(depth_map_path) if depth_map_path is not None else None
    except Exception as exc:
        st.warning(f"Could not create HT-ATES depth map: {exc}")
        return None


def _geometry_line_coords(geometry):
    """Yield x/y coordinate lists for polygon or multipolygon boundaries."""
    if geometry is None or geometry.is_empty:
        return
    geom_type = geometry.geom_type
    if geom_type == "Polygon":
        x, y = geometry.exterior.xy
        yield list(x), list(y)
    elif geom_type == "MultiPolygon":
        for polygon in geometry.geoms:
            x, y = polygon.exterior.xy
            yield list(x), list(y)
    elif geom_type in {"LineString", "LinearRing"}:
        x, y = geometry.xy
        yield list(x), list(y)
    elif geom_type == "MultiLineString":
        for line in geometry.geoms:
            x, y = line.xy
            yield list(x), list(y)


def make_interactive_htates_depth_map(area_code: str):
    """Create a smooth interactive HT-ATES depth map from ThermoGIS cells."""
    import geopandas as gpd
    import numpy as np
    import plotly.graph_objects as go

    from htates_sizing import compute_geological_power
    from thermogis_ates_loader import load_ates_cells
    from thermogis_processor import cells_to_geodataframe

    code = str(area_code or "").upper()
    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf["gwb_code_upper"] = gdf["gwb_code"].astype(str).str.upper()
    if code.startswith("BU"):
        selected = gdf[gdf["gwb_code_upper"] == code].copy()
    else:
        prefix = buurt_prefix_for_area(code)
        selected = gdf[gdf["gwb_code_upper"].str.startswith(prefix)].copy()
    if selected.empty:
        raise ValueError(f"No geometry found for {area_code}.")
    if selected.crs is None:
        selected = selected.set_crs("EPSG:28992")
    elif selected.crs.to_epsg() != 28992:
        selected = selected.to_crs("EPSG:28992")

    df_ates = load_ates_cells()
    df_ates["P_geology_MW"] = compute_geological_power(df_ates)
    cells = cells_to_geodataframe(df_ates)
    buffered = selected.dissolve()
    buffered["geometry"] = buffered.geometry.buffer(HTATES_BUFFER_M)
    clipped = gpd.sjoin(cells, buffered[["geometry"]], how="inner", predicate="within")
    viable = clipped[clipped["P_geology_MW"] > 0].copy()
    if viable.empty:
        return None

    x = viable.geometry.x.to_numpy()
    y = viable.geometry.y.to_numpy()
    z = viable["depth"].astype(float).to_numpy()
    minx, miny, maxx, maxy = buffered.total_bounds
    pad_x = max((maxx - minx) * 0.08, 500)
    pad_y = max((maxy - miny) * 0.08, 500)
    xi = np.linspace(minx - pad_x, maxx + pad_x, 95)
    yi = np.linspace(miny - pad_y, maxy + pad_y, 95)
    grid_x, grid_y = np.meshgrid(xi, yi)
    distances = np.sqrt((grid_x[..., None] - x) ** 2 + (grid_y[..., None] - y) ** 2)
    weights = 1.0 / np.maximum(distances, 1.0) ** 2
    grid_z = (weights * z).sum(axis=2) / weights.sum(axis=2)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=xi,
            y=yi,
            z=grid_z,
            colorscale="Viridis",
            reversescale=True,
            contours={
                "coloring": "heatmap",
                "showlines": True,
                "start": float(np.nanmin(z)),
                "end": float(np.nanmax(z)),
                "size": max((float(np.nanmax(z)) - float(np.nanmin(z))) / 12, 1),
            },
            line={"color": "rgba(255,255,255,0.28)", "width": 0.5},
            colorbar={"title": "Well depth [m]"},
            opacity=0.82,
            hovertemplate="RD X: %{x:.0f} m<br>RD Y: %{y:.0f} m<br>Depth: %{z:.1f} m<extra></extra>",
            name="Interpolated depth",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "size": 8,
                "color": z,
                "colorscale": "Viridis",
                "reversescale": True,
                "line": {"color": "white", "width": 0.8},
                "showscale": False,
            },
            text=[f"{depth:.1f} m" for depth in z],
            hovertemplate="Cell depth: %{text}<extra></extra>",
            name="Viable ThermoGIS cells",
        )
    )
    for x_line, y_line in _geometry_line_coords(buffered.geometry.iloc[0].boundary):
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line={"color": "rgba(80,88,96,0.75)", "width": 1.4, "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    selected_boundary = selected.dissolve().geometry.iloc[0].boundary
    for x_line, y_line in _geometry_line_coords(selected_boundary):
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line={"color": "#0B1F33", "width": 3.0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(
        title=f"HT-ATES viable cells and interpolated well depth - {code}",
        height=560,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        xaxis_title="RD X [m]",
        yaxis_title="RD Y [m]",
        legend={"orientation": "h", "y": -0.16},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(150,160,170,0.22)", zeroline=False)
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(150,160,170,0.22)",
        zeroline=False,
        scaleanchor="x",
        scaleratio=1,
    )
    return fig


def dwelling_archetype_dataframe(stats: pd.DataFrame) -> pd.DataFrame:
    """Return only dwelling-archetype rows for charting."""
    archetypes = [
        "Apartments",
        "Terraced houses",
        "Corner houses",
        "Semi-detached houses",
        "Detached houses",
    ]
    out = stats[stats["Statistic"].isin(archetypes)].copy()
    out["Value"] = pd.to_numeric(out["Value"], errors="coerce").fillna(0.0)
    out = out.rename(
        columns={
            "Statistic": "Dwelling archetype",
            "Value": "Number of dwellings",
        }
    )
    return out


def make_dwelling_archetype_chart(stats: pd.DataFrame, area_name: str):
    """Create a responsive Plotly chart for dwelling archetypes."""
    import plotly.express as px

    chart_df = dwelling_archetype_dataframe(stats)
    fig = px.bar(
        chart_df,
        x="Dwelling archetype",
        y="Number of dwellings",
        text="Number of dwellings",
        title="Dwelling archetypes in selected area",
    )
    fig.update_traces(
        marker_color="#2F6EA6",
        texttemplate="%{text:,.0f}",
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Number of dwellings: %{y:,.0f}<extra></extra>",
    )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title="Dwelling archetype",
        yaxis_title="Number of dwellings",
        showlegend=False,
    )
    fig.update_yaxes(tickformat=",")
    return fig


@st.cache_data(show_spinner=False)
def load_dwelling_stats(area_code: str) -> pd.DataFrame:
    """Load dwelling totals and dwelling-archetype counts for the selected BU/WK."""
    kwb = pd.read_csv(KWB_MODEL_INPUTS_CSV, dtype={"gwb_code": str}, low_memory=False)
    code = area_code.upper()
    if code.startswith("BU"):
        selected = kwb[kwb["gwb_code"].astype(str).str.upper() == code].copy()
    else:
        prefix = buurt_prefix_for_area(code)
        selected = kwb[
            kwb["gwb_code"].astype(str).str.upper().str.startswith(prefix)
        ].copy()
    if selected.empty:
        raise ValueError(f"No CBS/KWB rows found for {area_code}.")

    count_columns = {
        "Total dwellings": "a_woning",
        "Active households": "a_hh",
        "Apartments": "n_apartment",
        "Terraced houses": "n_terraced",
        "Corner houses": "n_corner",
        "Semi-detached houses": "n_semi_detached",
        "Detached houses": "n_detached",
    }
    rows = []
    for label, column in count_columns.items():
        if column in selected.columns:
            rows.append(
                {
                    "Statistic": label,
                    "Value": float(pd.to_numeric(selected[column], errors="coerce").fillna(0).sum()),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def area_display_name(area_code: str) -> str:
    """Return the readable CBS buurt/wijk name for a selected area code."""
    code = str(area_code or "").upper()
    if not code:
        return ""

    kwb = pd.read_csv(KWB_MODEL_INPUTS_CSV, dtype={"gwb_code": str}, low_memory=False)
    if code.startswith("BU"):
        selected = kwb[kwb["gwb_code"].astype(str).str.upper() == code]
        if not selected.empty:
            return str(selected.iloc[0].get("regio", code)).strip()

    if code.startswith("WK"):
        prefix = buurt_prefix_for_area(code)
        selected = kwb[kwb["gwb_code"].astype(str).str.upper().str.startswith(prefix)]
        if not selected.empty:
            if "wijknaam" in selected.columns:
                names = selected["wijknaam"].dropna().astype(str).str.strip()
                if not names.empty:
                    return str(names.mode().iloc[0])
            wijk_name = _derive_wijk_name(selected["regio"], code)
            return wijk_name if wijk_name.lower().startswith("wijk ") else f"Wijk {wijk_name}"

    return code


@st.cache_data(show_spinner=False)
def build_selected_area_map(area_code: str, figures_dir: str) -> str:
    """Create a local overview map for the selected BU/WK and return the PNG path."""
    import geopandas as gpd
    import matplotlib.pyplot as plt

    code = area_code.upper()
    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf["gwb_code_upper"] = gdf["gwb_code"].astype(str).str.upper()
    if code.startswith("BU"):
        selected = gdf[gdf["gwb_code_upper"] == code].copy()
    else:
        prefix = buurt_prefix_for_area(code)
        selected = gdf[gdf["gwb_code_upper"].str.startswith(prefix)].copy()
    if selected.empty:
        raise ValueError(f"No geometry found for {area_code}.")

    selected_geom = selected.dissolve()
    context_buffer_m = max(float(MAP_CONTEXT_BUFFER_METERS) * 3.0, 25_000.0)
    context = gdf[gdf.intersects(selected_geom.unary_union.buffer(context_buffer_m))].copy()
    if context.empty:
        context = gdf.copy()

    district_name = (
        selected["regio"].iloc[0]
        if code.startswith("BU") and "regio" in selected.columns
        else f"Wijk {code}"
    )

    output_figures_dir = Path(figures_dir)
    output_figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_figures_dir / f"selected_area_context_map_{code}.png"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    context.plot(ax=ax, color="#EEF1F4", edgecolor="#C7D0D8", linewidth=0.7)
    selected.plot(ax=ax, color="#2F6EA6", edgecolor="#102A43", linewidth=1.1)
    selected_geom.boundary.plot(ax=ax, color="#102A43", linewidth=2.0)
    ax.set_title(f"Selected area: {district_name} ({code})", fontsize=14, fontweight="bold")
    ax.set_axis_off()
    minx, miny, maxx, maxy = context.total_bounds
    pad_x = max((maxx - minx) * 0.12, 2_500)
    pad_y = max((maxy - miny) * 0.12, 2_500)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(fig_path)


@st.cache_data(show_spinner=False)
def build_htates_depth_map(area_code: str, figures_dir: str) -> str | None:
    """Create an HT-ATES depth map for viable ThermoGIS cells near the selected area."""
    import geopandas as gpd
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    from htates_sizing import compute_geological_power
    from thermogis_ates_loader import load_ates_cells
    from thermogis_processor import cells_to_geodataframe

    code = area_code.upper()
    gdf = gpd.read_file(KWB_MODEL_INPUTS_GPKG)
    gdf["gwb_code_upper"] = gdf["gwb_code"].astype(str).str.upper()
    if code.startswith("BU"):
        selected = gdf[gdf["gwb_code_upper"] == code].copy()
    else:
        prefix = buurt_prefix_for_area(code)
        selected = gdf[gdf["gwb_code_upper"].str.startswith(prefix)].copy()
    if selected.empty:
        raise ValueError(f"No geometry found for {area_code}.")
    if selected.crs is None:
        selected = selected.set_crs("EPSG:28992")
    elif selected.crs.to_epsg() != 28992:
        selected = selected.to_crs("EPSG:28992")

    df_ates = load_ates_cells()
    df_ates["P_geology_MW"] = compute_geological_power(df_ates)
    cells = cells_to_geodataframe(df_ates)
    buffered = selected.dissolve()
    buffered["geometry"] = buffered.geometry.buffer(HTATES_BUFFER_M)
    clipped = gpd.sjoin(cells, buffered[["geometry"]], how="inner", predicate="within")
    viable = clipped[clipped["P_geology_MW"] > 0].copy()
    if viable.empty:
        return None

    output_figures_dir = Path(figures_dir)
    output_figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_figures_dir / f"selected_area_htates_depth_map_{code}.png"
    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    x = viable.geometry.x.to_numpy()
    y = viable.geometry.y.to_numpy()
    z = viable["depth"].astype(float).to_numpy()
    minx, miny, maxx, maxy = buffered.total_bounds
    pad_x = max((maxx - minx) * 0.08, 500)
    pad_y = max((maxy - miny) * 0.08, 500)
    grid_x, grid_y = np.mgrid[
        (minx - pad_x):(maxx + pad_x):220j,
        (miny - pad_y):(maxy + pad_y):220j,
    ]
    distances = np.sqrt((grid_x[..., None] - x) ** 2 + (grid_y[..., None] - y) ** 2)
    weights = 1.0 / np.maximum(distances, 1.0) ** 2
    grid_z = (weights * z).sum(axis=2) / weights.sum(axis=2)

    norm = Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))
    contour = ax.contourf(
        grid_x,
        grid_y,
        grid_z,
        levels=18,
        cmap="viridis_r",
        norm=norm,
        alpha=0.78,
    )
    ax.contour(
        grid_x,
        grid_y,
        grid_z,
        levels=8,
        colors="white",
        linewidths=0.45,
        alpha=0.35,
    )
    viable.plot(
        ax=ax,
        column="depth",
        cmap="viridis_r",
        norm=norm,
        legend=False,
        markersize=34,
        alpha=0.95,
        edgecolor="white",
        linewidth=0.45,
    )
    buffered.boundary.plot(ax=ax, color="#5F6B76", linestyle="--", linewidth=1.1, alpha=0.8)
    selected.dissolve().boundary.plot(ax=ax, color="#0B1F33", linewidth=2.4)
    cbar = fig.colorbar(contour, ax=ax, fraction=0.042, pad=0.035)
    cbar.set_label("Well depth [m]")
    ax.set_title(f"HT-ATES viable cells and interpolated well depth - {code}", fontsize=13, fontweight="bold")
    ax.set_xlabel("RD X [m]")
    ax.set_ylabel("RD Y [m]")
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.grid(color="#D9DEE3", linewidth=0.7, alpha=0.45)
    ax.set_facecolor("#F8FAFC")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(fig_path)


def tidy_technology_results(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "rank_by_lcer",
        "technology",
        "required_units",
        "total_annualized_cost_eur_per_year",
        "annualized_capex_eur_per_year",
        "annual_opex_eur_per_year",
        "total_exceedance_relief_mwh_per_year",
        "lcer_eur_per_mwh",
        "annualized_cost_per_dwelling_eur_per_year",
        "capex_share_percent",
        "opex_share_percent",
        "both_targets_met",
    ]
    existing = [col for col in columns if col in df.columns]
    out = df[existing].copy()
    rename = {
        "rank_by_lcer": "Rank",
        "technology": "Technology",
        "required_units": "Required size",
        "total_annualized_cost_eur_per_year": "Annualized cost [EUR/year]",
        "annualized_capex_eur_per_year": "Annualized CAPEX [EUR/year]",
        "annual_opex_eur_per_year": "OPEX [EUR/year]",
        "total_exceedance_relief_mwh_per_year": "Grid exceedance relief [MWh/year]",
        "lcer_eur_per_mwh": "LCER [EUR/MWh]",
        "annualized_cost_per_dwelling_eur_per_year": "Cost per dwelling [EUR/year]",
        "capex_share_percent": "CAPEX share [%]",
        "opex_share_percent": "OPEX share [%]",
        "both_targets_met": "Both targets met",
    }
    return out.rename(columns=rename)


def _format_cost_value(value: Any, digits: int = 0, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        if value is None:
            return "n/a"
        return str(value)
    if pd.isna(number):
        return "n/a"
    return f"{number:,.{digits}f}{suffix}"


def _symbol_html_legacy_encoding_artifact(symbol: Any) -> str:
    """Render compact model symbols with HTML subscripts for Streamlit tables."""
    if symbol is None or pd.isna(symbol):
        return ""
    text = str(symbol).replace(" Â· ", " · ").replace("Â·", "·").strip()
    if not text or text == "-":
        return text

    def render_token(token: str) -> str:
        token = token.strip()
        if not token:
            return ""
        if "_" not in token:
            return token
        base, subscript = token.split("_", 1)
        if base == "lambda":
            base = "&lambda;"
        subscript = subscript.replace("_", ",")
        return f"{base}<sub>{subscript}</sub>"

    pieces: list[str] = []
    for idx, part in enumerate(text.split("·")):
        rendered = render_token(part)
        if rendered:
            if idx > 0:
                pieces.append("<span class=\"math-dot\">·</span>")
            pieces.append(rendered)
    return f"<span class=\"math-symbol\">{''.join(pieces)}</span>"


def _symbol_html(symbol: Any) -> str:
    """Render compact model symbols with encoding-safe HTML subscripts."""
    if symbol is None or pd.isna(symbol):
        return ""
    dot = chr(183)
    mojibake_dot = chr(194) + chr(183)
    text = str(symbol).replace(mojibake_dot, dot).strip()
    if not text or text == "-":
        return text

    def render_token(token: str) -> str:
        token = token.strip()
        if not token:
            return ""
        if "_" not in token:
            return token
        base, subscript = token.split("_", 1)
        if base == "lambda":
            base = "&lambda;"
        subscript = subscript.replace("_", ",")
        return f"{base}<sub>{subscript}</sub>"

    pieces: list[str] = []
    for idx, part in enumerate(text.split(dot)):
        rendered = render_token(part)
        if rendered:
            if idx > 0:
                pieces.append('<span class="math-dot">&middot;</span>')
            pieces.append(rendered)
    return f'<span class="math-symbol">{"".join(pieces)}</span>'


def _cost_breakdown_row_class(row: pd.Series) -> str:
    """Classify calculated cost rows for report-style visual grouping."""
    component = str(row.get("Cost component", "")).strip().casefold()
    if component == "fixed/power opex" or component in {
        "battery fixed opex",
        "fixed opex",
    }:
        return "cost-section-start"
    if component == "total annual opex":
        return "cost-opex-total"
    if component == "total annualized cost":
        return "cost-section-start cost-grand-total"
    if component == "annualized capex":
        return "cost-annualized"
    return ""


def _dataframe_to_html_with_row_classes(
    df: pd.DataFrame,
    classes: str,
    row_class_fn: Callable[[pd.Series], str] | None = None,
) -> str:
    """Convert a DataFrame to HTML while allowing semantic row classes."""
    header = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        row_class = row_class_fn(row) if row_class_fn else ""
        class_attr = f' class="{row_class}"' if row_class else ""
        cells = "".join(f"<td>{value}</td>" for value in row)
        body_rows.append(f"<tr{class_attr}>{cells}</tr>")
    return f'<table class="{classes}"><thead><tr>{header}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'


def _render_cost_table(
    df: pd.DataFrame,
    symbol_col: str = "Symbol",
    table_kind: str = "default",
) -> None:
    """Render a compact HTML table so mathematical symbols can use real subscripts."""
    if df is None or df.empty:
        st.warning("No table data available.")
        return
    display = df.copy()
    if symbol_col in display.columns:
        display[symbol_col] = display[symbol_col].map(_symbol_html)
    table_classes = "cost-analysis-table"
    row_class_fn = None
    if table_kind == "breakdown":
        table_classes += " calculated-cost-breakdown"
        row_class_fn = _cost_breakdown_row_class
    html = _dataframe_to_html_with_row_classes(display, table_classes, row_class_fn)
    st.markdown(f'<div class="cost-analysis-table-wrap">{html}</div>', unsafe_allow_html=True)


def _render_formula_chain(formula_steps: list[tuple[str, str]]) -> None:
    """Render a chronological formula chain in a Streamlit expander."""
    for step_number, (label, formula) in enumerate(formula_steps, start=1):
        st.markdown(f"**{step_number}. {label}**")
        st.latex(formula)


def _cost_row(label: str, symbol: str, value: Any, unit: str, digits: int = 0) -> dict[str, str]:
    return {
        "Parameter": label,
        "Symbol": symbol,
        "Value": _format_cost_value(value, digits),
        "Unit": unit,
    }


def _component_row(label: str, symbol: str, value: Any, unit: str, digits: int = 0) -> dict[str, str]:
    return {
        "Cost component": label,
        "Symbol": symbol,
        "Value": _format_cost_value(value, digits),
        "Unit": unit,
    }


def _technology_kpi_row(technology: str, technology_results: pd.DataFrame | None) -> pd.Series | None:
    if technology_results is None or technology_results.empty:
        return None
    matches = technology_results[
        technology_results["technology"].astype(str).str.casefold() == technology.casefold()
    ]
    if matches.empty:
        return None
    return matches.iloc[0]


def technology_cost_sections(
    technology: str,
    results_dir: Path,
    technology_results: pd.DataFrame | None,
) -> dict[str, Any] | None:
    """Return structured cost-analysis sections for a technology."""
    kpi = _technology_kpi_row(technology, technology_results)
    if technology == "HT-ATES":
        df = read_csv_if_exists(results_dir / "htates_cost_summary.csv")
        if df is None or df.empty:
            return None
        row = df.iloc[0]
        formula = r"C_{\mathrm{ann}}=CAPEX_{\mathrm{HT}}\cdot CRF + OPEX_{\mathrm{fix}}+OPEX_{\mathrm{pump}}"
        terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_HT": "Total HT-ATES capital expenditure [EUR]",
            "CRF": "Capital recovery factor [-]",
            "OPEX_fix": "Fixed and power-related annual operating expenditure [EUR/year]",
            "OPEX_pump": "Auxiliary groundwater pumping electricity cost [EUR/year]",
        }
        all_terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_HT": "Total HT-ATES capital expenditure [EUR]",
            "CRF": "Capital recovery factor [-]",
            "r": "Weighted average cost of capital [-]",
            "n": "Technical/economic lifetime [years]",
            "P_HT,MW": "Installed HT-ATES thermal power [MWth]",
            "P_HT,kW": "Installed HT-ATES thermal power [kWth]",
            "d": "Average well depth [m]",
            "C_well": "Cost per HT-ATES well [EUR/well]",
            "N_wells": "Number of HT-ATES wells [-]",
            "CAPEX_wells": "Total well CAPEX [EUR]",
            "CAPEX_base": "Fixed/base HT-ATES CAPEX [EUR]",
            "c_var": "Variable CAPEX per installed thermal kW [EUR/kWth]",
            "CAPEX_var": "Variable HT-ATES CAPEX [EUR]",
            "CAPEX_raw": "CAPEX before contingency [EUR]",
            "f_cont": "Contingency fraction [-]",
            "CAPEX_cont": "Contingency CAPEX [EUR]",
            "OPEX_base": "Fixed base OPEX [EUR/year]",
            "c_OPEX,kW": "Power-related OPEX per installed thermal kW [EUR/kWth/year]",
            "OPEX_fix": "Fixed and power-related annual OPEX [EUR/year]",
            "E_ch,th,ann": "Annual thermal energy charged/injected [MWhth/year]",
            "E_dis,th,ann": "Annual thermal energy discharged/recovered [MWhth/year]",
            "R_pump": "Thermal-to-pump-electricity ratio [MWhth/MWhe]",
            "E_pump,ann": "Annual auxiliary pump electricity [MWhe/year]",
            "p_el": "Electricity price [EUR/MWh]",
            "OPEX_pump": "Auxiliary pump electricity OPEX [EUR/year]",
            "OPEX_ann": "Total annual OPEX [EUR/year]",
        }
        formula_steps = [
            ("Convert installed thermal power", r"P_{\mathrm{HT,kW}}=1000\cdot P_{\mathrm{HT,MW}}"),
            ("Calculate capital recovery factor", r"CRF=\frac{r(1+r)^n}{(1+r)^n-1}"),
            ("Calculate well cost per well", r"C_{\mathrm{well}}=100000+1000d+0.3d^2"),
            ("Calculate total well CAPEX", r"CAPEX_{\mathrm{wells}}=N_{\mathrm{wells}}\cdot C_{\mathrm{well}}"),
            ("Calculate variable CAPEX", r"CAPEX_{\mathrm{var}}=c_{\mathrm{var}}\cdot P_{\mathrm{HT,kW}}"),
            ("Calculate raw CAPEX", r"CAPEX_{\mathrm{raw}}=CAPEX_{\mathrm{wells}}+CAPEX_{\mathrm{base}}+CAPEX_{\mathrm{var}}"),
            ("Add contingency", r"CAPEX_{\mathrm{cont}}=f_{\mathrm{cont}}\cdot CAPEX_{\mathrm{raw}}"),
            ("Calculate total CAPEX", r"CAPEX_{\mathrm{HT}}=CAPEX_{\mathrm{raw}}+CAPEX_{\mathrm{cont}}"),
            ("Calculate fixed and power-related OPEX", r"OPEX_{\mathrm{fix}}=OPEX_{\mathrm{base}}+c_{\mathrm{OPEX,kW}}\cdot P_{\mathrm{HT,kW}}"),
            ("Calculate annual pump electricity", r"E_{\mathrm{pump,ann}}=\frac{E_{\mathrm{ch,th,ann}}+E_{\mathrm{dis,th,ann}}}{R_{\mathrm{pump}}}"),
            ("Calculate pump electricity OPEX", r"OPEX_{\mathrm{pump}}=p_{\mathrm{el}}\cdot E_{\mathrm{pump,ann}}"),
            ("Calculate annual OPEX", r"OPEX_{\mathrm{ann}}=OPEX_{\mathrm{fix}}+OPEX_{\mathrm{pump}}"),
            ("Calculate annualized cost", r"C_{\mathrm{ann}}=CAPEX_{\mathrm{HT}}\cdot CRF+OPEX_{\mathrm{ann}}"),
        ]
        size_rows = [
            _cost_row("HT-ATES doublets", "N_d", row.get("required_units"), "doublets", 0),
            _cost_row("Well depth", "d", row.get("well_depth_m"), "m", 1),
            _cost_row("Installed thermal power", "P_th", row.get("installed_capacity_MW"), "MWth", 2),
            _cost_row("Annual thermal energy moved", "E_moved,th", row.get("annual_thermal_energy_moved_MWh"), "MWhth/year", 1),
            _cost_row("Annual pump electricity", "E_pump,ann", row.get("annual_pump_electricity_MWh"), "MWhe/year", 1),
        ]
        assumption_rows = [
            _cost_row("Economic lifetime", "n_HT", row.get("lifetime_years"), "years", 0),
            _cost_row("Number of wells", "N_w", row.get("n_wells"), "wells", 0),
            _cost_row("Well CAPEX", "C_well", "100,000 + 1000d + 0.3d^2", "EUR/well", 0),
            _cost_row("CAPEX base costs excluding wells", "C_base", row.get("capex_base_eur"), "EUR", 0),
            _cost_row("CAPEX variable costs excluding wells", "c_var", 25.0, "EUR/kW", 0),
            _cost_row("CAPEX contingency", "f_cont", float(row.get("capex_contingency_eur", 0.0)) / float(row.get("capex_raw_eur", 1.0)) * 100.0, "%", 0),
            _cost_row("Annual OPEX base costs", "OPEX_base", 70_000.0, "EUR/year", 0),
            _cost_row("Annual OPEX per unit power", "c_OPEX,P", 6.8, "EUR/kW/year", 1),
            _cost_row("Pump thermal-to-electric ratio", "R_pump", row.get("thermal_to_pump_electricity_ratio_MWhth_per_MWhe"), "MWhth/MWhe", 0),
            _cost_row("Electricity price for operations", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
            _cost_row("Weighted average cost of capital", "r_HT", float(row.get("wacc", 0.0)) * 100.0, "%", 0),
        ]
        cost_rows = [
            _component_row("Total CAPEX", "CAPEX_HT", row.get("total_capex_eur"), "EUR", 0),
            _component_row("Annualized CAPEX", "CAPEX_HT·CRF", row.get("annualized_capex_eur_per_year"), "EUR/year", 0),
            _component_row("Fixed/power OPEX", "OPEX_fix", row.get("fixed_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Pump electricity OPEX", "OPEX_pump", row.get("electricity_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annual OPEX", "OPEX_ann", row.get("annual_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annualized cost", "C_ann", row.get("total_annualized_cost_eur_per_year"), "EUR/year", 0),
        ]
    elif technology == "Community battery":
        df = read_csv_if_exists(results_dir / "community_battery_modular_cost_summary.csv")
        if df is None or df.empty:
            return None
        row = df.iloc[0]
        formula = r"C_{\mathrm{ann}}=CAPEX_{\mathrm{CB}}\cdot CRF + OPEX_{\mathrm{fix}}+OPEX_{\mathrm{grid}}+p_{\mathrm{el}}\cdot E_{\mathrm{grid,ch}}"
        terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_CB": "Total community battery capital expenditure [EUR]",
            "CRF": "Capital recovery factor [-]",
            "OPEX_fix": "Battery fixed OPEX [EUR/year]",
            "OPEX_grid": "Annual grid tariff [EUR/year]",
            "p_el · E_grid,ch": "Purchased charging electricity cost [EUR/year]",
        }
        all_terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_CB": "Total community battery CAPEX [EUR]",
            "CRF": "Capital recovery factor [-]",
            "r": "Weighted average cost of capital [-]",
            "n": "Technical/economic lifetime [years]",
            "E_bat": "Installed community-battery energy capacity [MWh]",
            "P_bat": "Installed community-battery power capacity [MW]",
            "N_base": "Number of 0.8 MWh / 0.2 MW base units [-]",
            "N_mod": "Number of 0.1 MWh / 0.025 MW modules [-]",
            "E_base": "Energy capacity per base unit [MWh]",
            "P_base": "Power capacity per base unit [MW]",
            "E_mod": "Energy capacity per module [MWh]",
            "P_mod": "Power capacity per module [MW]",
            "f_prem": "Modular integration premium [-]",
            "CAPEX_base": "CAPEX per base unit [EUR/base unit]",
            "CAPEX_grid": "Grid connection CAPEX per base unit [EUR/base unit]",
            "CAPEX_mod": "CAPEX per add-on module [EUR/module]",
            "OPEX_base": "Fixed OPEX per base unit [EUR/base unit/year]",
            "OPEX_mod": "Fixed OPEX per add-on module [EUR/module/year]",
            "OPEX_fix": "Battery fixed OPEX [EUR/year]",
            "T_grid,base": "Annual grid tariff for one base-unit power block [EUR/year]",
            "OPEX_grid": "Annual grid tariff [EUR/year]",
            "E_grid,ch": "Annual grid electricity purchased for charging [MWh/year]",
            "p_el": "Electricity price [EUR/MWh]",
            "OPEX_el": "Charging electricity OPEX [EUR/year]",
            "OPEX_ann": "Total annual OPEX [EUR/year]",
        }
        formula_steps = [
            ("Calculate installed energy capacity", r"E_{\mathrm{bat}}=N_{\mathrm{base}}\cdot E_{\mathrm{base}}+N_{\mathrm{mod}}\cdot E_{\mathrm{mod}}"),
            ("Calculate installed power capacity", r"P_{\mathrm{bat}}=N_{\mathrm{base}}\cdot P_{\mathrm{base}}+N_{\mathrm{mod}}\cdot P_{\mathrm{mod}}"),
            ("Calculate capital recovery factor", r"CRF=\frac{r(1+r)^n}{(1+r)^n-1}"),
            ("Calculate module CAPEX", r"CAPEX_{\mathrm{mod}}=(1+f_{\mathrm{prem}})\cdot CAPEX_{\mathrm{base}}\cdot \frac{E_{\mathrm{mod}}}{E_{\mathrm{base}}}"),
            ("Calculate module fixed OPEX", r"OPEX_{\mathrm{mod}}=(1+f_{\mathrm{prem}})\cdot OPEX_{\mathrm{base}}\cdot \frac{E_{\mathrm{mod}}}{E_{\mathrm{base}}}"),
            ("Calculate total CAPEX", r"CAPEX_{\mathrm{CB}}=N_{\mathrm{base}}(CAPEX_{\mathrm{base}}+CAPEX_{\mathrm{grid}})+N_{\mathrm{mod}}\cdot CAPEX_{\mathrm{mod}}"),
            ("Calculate fixed OPEX", r"OPEX_{\mathrm{fix}}=N_{\mathrm{base}}\cdot OPEX_{\mathrm{base}}+N_{\mathrm{mod}}\cdot OPEX_{\mathrm{mod}}"),
            ("Calculate grid tariff", r"OPEX_{\mathrm{grid}}=T_{\mathrm{grid,base}}\cdot \frac{P_{\mathrm{bat}}}{P_{\mathrm{base}}}"),
            ("Calculate charging electricity OPEX", r"OPEX_{\mathrm{el}}=p_{\mathrm{el}}\cdot E_{\mathrm{grid,ch}}"),
            ("Calculate annual OPEX", r"OPEX_{\mathrm{ann}}=OPEX_{\mathrm{fix}}+OPEX_{\mathrm{grid}}+OPEX_{\mathrm{el}}"),
            ("Calculate annualized cost", r"C_{\mathrm{ann}}=CAPEX_{\mathrm{CB}}\cdot CRF+OPEX_{\mathrm{ann}}"),
        ]
        size_rows = [
            _cost_row("Base units", "N_base", row.get("n_base_units"), "units", 0),
            _cost_row("Modules", "N_mod", row.get("n_modules"), "modules", 0),
            _cost_row("Installed power", "P_bat", row.get("installed_capacity_MW"), "MW", 3),
            _cost_row("Base energy capacity", "E_base", row.get("base_energy_MWh"), "MWh/unit", 1),
            _cost_row("Module energy capacity", "E_mod", row.get("module_energy_MWh"), "MWh/module", 1),
        ]
        assumption_rows = [
            _cost_row("Base unit energy capacity", "E_base", row.get("base_energy_MWh"), "MWh", 1),
            _cost_row("Base unit power capacity", "P_base", row.get("base_power_MW"), "MW", 1),
            _cost_row("Modular increment energy capacity", "E_mod", row.get("module_energy_MWh"), "MWh", 1),
            _cost_row("Modular increment power capacity", "P_mod", row.get("module_power_MW"), "MW", 3),
            _cost_row("CAPEX per base unit", "C_base", 350_000.0, "EUR", 0),
            _cost_row("Modular integration premium", "lambda_mod", row.get("modular_integration_premium"), "-", 2),
            _cost_row("Annual OPEX per base unit", "OPEX_base", 8_600.0, "EUR/year", 0),
            _cost_row("Economic lifetime", "n_CB", row.get("lifetime_years"), "years", 0),
            _cost_row("One-time grid connection cost per base unit", "C_grid,base", row.get("grid_connection_cost_per_base_eur"), "EUR", 0),
            _cost_row("Annual grid tariff per base unit", "OPEX_grid,base", 38_275.0, "EUR/year", 0),
            _cost_row("Electricity price for grid charging", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
            _cost_row("Weighted average cost of capital", "r_CB", float(row.get("wacc", 0.0)) * 100.0, "%", 0),
        ]
        cost_rows = [
            _component_row("Total CAPEX", "CAPEX_CB", row.get("total_capex_eur"), "EUR", 0),
            _component_row("Annualized CAPEX", "CAPEX_CB·CRF", row.get("annualized_capex_eur_per_year"), "EUR/year", 0),
            _component_row("Battery fixed OPEX", "OPEX_fix", row.get("annual_battery_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Grid tariff", "OPEX_grid", row.get("annual_grid_tariff_eur_per_year"), "EUR/year", 0),
            _component_row("Charging electricity OPEX", "p_el·E_grid,ch", row.get("electricity_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annual OPEX", "OPEX_ann", row.get("annual_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annualized cost", "C_ann", row.get("total_annualized_cost_eur_per_year"), "EUR/year", 0),
        ]
    else:
        df = read_csv_if_exists(results_dir / "home_battery_cost_summary.csv")
        if df is None or df.empty:
            return None
        row = df.iloc[0]
        dispatch_df = read_csv_if_exists(results_dir / "home_battery_5kwh_dispatch_profile.csv")
        aggregator_share = (
            dispatch_df["aggregator_available_fraction"].dropna().iloc[0]
            if dispatch_df is not None
            and "aggregator_available_fraction" in dispatch_df.columns
            and dispatch_df["aggregator_available_fraction"].notna().any()
            else None
        )
        formula = r"C_{\mathrm{ann}}=CAPEX_{\mathrm{HB}}\cdot CRF + OPEX_{\mathrm{fix}}+OPEX_{\mathrm{agg}}+p_{\mathrm{el}}\cdot E_{\mathrm{grid,ch}}"
        terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_HB": "Total installed home-battery capital expenditure [EUR]",
            "CRF": "Capital recovery factor [-]",
            "OPEX_fix": "Fixed annual battery OPEX [EUR/year]",
            "OPEX_agg": "Aggregator control OPEX [EUR/year]",
            "p_el · E_grid,ch": "Purchased charging electricity cost [EUR/year]",
        }
        all_terms = {
            "C_ann": "Total annualized cost [EUR/year]",
            "CAPEX_HB": "Total installed home-battery CAPEX [EUR]",
            "CRF": "Capital recovery factor [-]",
            "r": "Weighted average cost of capital [-]",
            "n": "Technical/economic lifetime [years]",
            "N_bat": "Number of installed home batteries [-]",
            "f_avail": "Aggregator-available capacity share [-]",
            "E_unit": "Installed energy capacity per home battery [MWh]",
            "P_unit": "Installed power capacity per home battery [MW]",
            "E_avail": "Aggregator-available fleet energy capacity [MWh]",
            "P_avail": "Aggregator-available fleet power capacity [MW]",
            "CAPEX_unit": "Battery unit CAPEX [EUR/battery]",
            "CAPEX_inst": "Installation cost [EUR/battery]",
            "OPEX_fix,unit": "Fixed OPEX per installed battery [EUR/battery/year]",
            "OPEX_agg,unit": "Aggregator control cost per installed battery [EUR/battery/year]",
            "OPEX_fix": "Fixed annual battery OPEX [EUR/year]",
            "OPEX_agg": "Aggregator control OPEX [EUR/year]",
            "E_grid,ch": "Annual grid electricity purchased for charging [MWh/year]",
            "p_el": "Electricity price [EUR/MWh]",
            "OPEX_el": "Charging electricity OPEX [EUR/year]",
            "OPEX_ann": "Total annual OPEX [EUR/year]",
        }
        formula_steps = [
            ("Calculate aggregator-available energy capacity", r"E_{\mathrm{avail}}=f_{\mathrm{avail}}\cdot N_{\mathrm{bat}}\cdot E_{\mathrm{unit}}"),
            ("Calculate aggregator-available power capacity", r"P_{\mathrm{avail}}=f_{\mathrm{avail}}\cdot N_{\mathrm{bat}}\cdot P_{\mathrm{unit}}"),
            ("Calculate capital recovery factor", r"CRF=\frac{r(1+r)^n}{(1+r)^n-1}"),
            ("Calculate total installed CAPEX", r"CAPEX_{\mathrm{HB}}=N_{\mathrm{bat}}\cdot (CAPEX_{\mathrm{unit}}+CAPEX_{\mathrm{inst}})"),
            ("Calculate fixed OPEX", r"OPEX_{\mathrm{fix}}=N_{\mathrm{bat}}\cdot OPEX_{\mathrm{fix,unit}}"),
            ("Calculate aggregator control OPEX", r"OPEX_{\mathrm{agg}}=N_{\mathrm{bat}}\cdot OPEX_{\mathrm{agg,unit}}"),
            ("Calculate charging electricity OPEX", r"OPEX_{\mathrm{el}}=p_{\mathrm{el}}\cdot E_{\mathrm{grid,ch}}"),
            ("Calculate annual OPEX", r"OPEX_{\mathrm{ann}}=OPEX_{\mathrm{fix}}+OPEX_{\mathrm{agg}}+OPEX_{\mathrm{el}}"),
            ("Calculate annualized cost", r"C_{\mathrm{ann}}=CAPEX_{\mathrm{HB}}\cdot CRF+OPEX_{\mathrm{ann}}"),
        ]
        size_rows = [
            _cost_row("Number of batteries", "N_bat", row.get("n_units"), "batteries", 0),
            _cost_row("Aggregator-available share", "f_avail", aggregator_share, "-", 2),
            _cost_row("Required size basis", "basis", row.get("sizing_basis"), "-", 0),
        ]
        assumption_rows = [
            _cost_row("Energy capacity per unit", "E_hh", 5.0, "kWh", 0),
            _cost_row("Power capacity per unit", "P_hh", 2.5, "kW", 1),
            _cost_row("Economic lifetime", "n", row.get("lifetime_years"), "years", 0),
            _cost_row("Battery investment cost per unit", "C_bat,hh", row.get("battery_capex_per_unit_eur"), "EUR", 0),
            _cost_row("Installation and supporting hardware cost per unit", "C_inst,hh", row.get("installation_cost_per_unit_eur"), "EUR", 0),
            _cost_row("Annual OPEX per unit", "OPEX_hh", row.get("fixed_opex_per_unit_eur_per_year"), "EUR/year", 0),
            _cost_row("Investment cost per kWh", "c_hh", row.get("battery_capex_per_unit_eur") / 5.0, "EUR/kWh", 0),
            _cost_row("Aggregator/control cost per unit", "C_agg,h", row.get("aggregator_control_cost_per_unit_eur_per_year"), "EUR/battery/year", 0),
            _cost_row("Electricity price for operations", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
            _cost_row("Weighted average cost of capital", "r", float(row.get("wacc", 0.0)) * 100.0, "%", 0),
        ]
        cost_rows = [
            _component_row("Total CAPEX", "CAPEX_HB", row.get("total_capex_eur"), "EUR", 0),
            _component_row("Annualized CAPEX", "CAPEX_HB·CRF", row.get("annualized_capex_eur_per_year"), "EUR/year", 0),
            _component_row("Fixed OPEX", "OPEX_fix", row.get("fixed_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Aggregator control OPEX", "OPEX_agg", row.get("aggregator_control_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Charging electricity OPEX", "p_el·E_grid,ch", row.get("electricity_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annual OPEX", "OPEX_ann", row.get("annual_opex_eur_per_year"), "EUR/year", 0),
            _component_row("Total annualized cost", "C_ann", row.get("total_annualized_cost_eur_per_year"), "EUR/year", 0),
        ]
    metrics = {
        "total_annualized_cost": row.get("total_annualized_cost_eur_per_year"),
        "lcer": None if kpi is None else kpi.get("lcer_eur_per_mwh"),
        "cost_per_dwelling": None if kpi is None else kpi.get("annualized_cost_per_dwelling_eur_per_year"),
        "annual_relief": None if kpi is None else kpi.get("total_exceedance_relief_mwh_per_year"),
    }
    return {
        "formula": formula,
        "formula_steps": formula_steps,
        "terms": terms,
        "all_terms": all_terms,
        "metrics": metrics,
        "size": pd.DataFrame(size_rows),
        "assumptions": pd.DataFrame(assumption_rows),
        "costs": pd.DataFrame(cost_rows),
    }


def economic_ranking_table(technology_results: pd.DataFrame) -> pd.DataFrame:
    """Return report-style economic KPI ranking table."""
    columns = {
        "rank_by_lcer": "Rank",
        "technology": "Technology",
        "lcer_eur_per_mwh": "LCER [EUR/MWh]",
        "total_annualized_cost_eur_per_year": "Total annualized cost [EUR/year]",
        "total_exceedance_relief_mwh_per_year": "Annual exceedance relieved [MWh/year]",
        "annualized_cost_per_dwelling_eur_per_year": "Cost per dwelling [EUR/dwelling/year]",
        "capex_share_percent": "CAPEX share [%]",
        "opex_share_percent": "OPEX share [%]",
    }
    existing = [col for col in columns if col in technology_results.columns]
    out = technology_results[existing].copy().rename(columns=columns)
    return out.sort_values("Rank").reset_index(drop=True)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if pd.notna(number) else default


def annualized_cost_breakdown(results_dir: Path) -> pd.DataFrame:
    """Return annualized cost components for the three technology comparison."""
    records = []

    ht = read_csv_if_exists(results_dir / "htates_cost_summary.csv")
    if ht is not None and not ht.empty:
        row = ht.iloc[0]
        electricity = _as_float(row.get("electricity_opex_eur_per_year"))
        fixed = _as_float(row.get("annual_opex_eur_per_year")) - electricity
        records.append(
            {
                "Technology": "HT-ATES",
                "Annualized CAPEX": _as_float(row.get("annualized_capex_eur_per_year")),
                "Fixed OPEX": fixed,
                "Electricity OPEX": electricity,
                "Total annualized cost": _as_float(row.get("total_annualized_cost_eur_per_year")),
            }
        )

    home = read_csv_if_exists(results_dir / "home_battery_cost_summary.csv")
    if home is not None and not home.empty:
        row = home.iloc[0]
        electricity = _as_float(row.get("electricity_opex_eur_per_year"))
        fixed = _as_float(row.get("annual_opex_eur_per_year")) - electricity
        records.append(
            {
                "Technology": "Aggregated home batteries",
                "Annualized CAPEX": _as_float(row.get("annualized_capex_eur_per_year")),
                "Fixed OPEX": fixed,
                "Electricity OPEX": electricity,
                "Total annualized cost": _as_float(row.get("total_annualized_cost_eur_per_year")),
            }
        )

    community = read_csv_if_exists(results_dir / "community_battery_modular_cost_summary.csv")
    if community is not None and not community.empty:
        row = community.iloc[0]
        electricity = _as_float(row.get("electricity_opex_eur_per_year"))
        fixed = _as_float(row.get("annual_opex_eur_per_year")) - electricity
        records.append(
            {
                "Technology": "Community battery",
                "Annualized CAPEX": _as_float(row.get("annualized_capex_eur_per_year")),
                "Fixed OPEX": fixed,
                "Electricity OPEX": electricity,
                "Total annualized cost": _as_float(row.get("total_annualized_cost_eur_per_year")),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df
    order = ["HT-ATES", "Aggregated home batteries", "Community battery"]
    df["Technology"] = pd.Categorical(df["Technology"], categories=order, ordered=True)
    return df.sort_values("Technology").reset_index(drop=True)


def make_annualized_cost_chart(cost_df: pd.DataFrame):
    """Create an interactive stacked annualized-cost chart."""
    import plotly.graph_objects as go

    plot_df = cost_df.copy()
    components = [
        ("Annualized CAPEX", "#4A4A4A", ""),
        ("Fixed OPEX", "#B8B8B8", "/"),
        ("Electricity OPEX", "#F2F2F2", "."),
    ]
    fig = go.Figure()
    for component, color, pattern in components:
        values = plot_df[component] / 1000.0
        fig.add_trace(
            go.Bar(
                x=plot_df["Technology"],
                y=values,
                name=component,
                marker={
                    "color": color,
                    "line": {"color": "#555555", "width": 0.7},
                    "pattern": {"shape": pattern},
                },
                text=[f"{value:.0f}" if value >= 8 else "" for value in values],
                textposition="inside",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{component}: %{{y:,.1f}} kEUR/year"
                    "<extra></extra>"
                ),
            )
        )

    totals = plot_df["Total annualized cost"] / 1000.0
    fig.add_trace(
        go.Scatter(
            x=plot_df["Technology"],
            y=totals * 1.025,
            mode="text",
            text=[f"{value:,.1f} kEUR/y" for value in totals],
            textposition="top center",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title="Annualized cost by technology",
        barmode="stack",
        height=430,
        margin={"l": 10, "r": 10, "t": 65, "b": 20},
        yaxis_title="Annualized cost [kEUR/year]",
        xaxis_title="",
        legend={"orientation": "h", "y": 1.08, "x": 0.5, "xanchor": "center"},
    )
    fig.update_yaxes(range=[0, max(totals.max() * 1.18, 1)])
    return fig


def make_lcer_bar_chart(technology_results: pd.DataFrame):
    """Create an interactive LCER ranking bar chart."""
    import plotly.graph_objects as go

    df = technology_results.copy()
    df = df.sort_values(
        "rank_by_lcer" if "rank_by_lcer" in df.columns else "lcer_eur_per_mwh"
    )
    fig = go.Figure(
        go.Bar(
            x=df["technology"],
            y=df["lcer_eur_per_mwh"],
            marker={"color": "#4A4A4A", "line": {"color": "#222222", "width": 0.7}},
            text=[f"{value:,.0f} EUR/MWh" for value in df["lcer_eur_per_mwh"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>LCER: %{y:,.0f} EUR/MWh<extra></extra>",
        )
    )
    fig.update_layout(
        title="LCER by technology",
        height=430,
        margin={"l": 10, "r": 10, "t": 65, "b": 20},
        yaxis_title="LCER [EUR/MWh]",
        xaxis_title="",
        showlegend=False,
    )
    fig.update_yaxes(range=[0, max(float(df["lcer_eur_per_mwh"].max()) * 1.18, 1)])
    return fig


def render_cost_analysis(results_dir: Path, technology_results: pd.DataFrame | None) -> None:
    """Render cost-breakdown and economic ranking tables."""
    st.header("4. Cost analysis")
    ranking_tab, breakdown_tab = st.tabs(["Economic ranking KPIs", "Technology cost breakdown"])
    with breakdown_tab:
        technology = st.selectbox(
            "Technology",
            ["HT-ATES", "Community battery", "Aggregated home batteries"],
        )
        sections = technology_cost_sections(technology, results_dir, technology_results)
        if sections is None:
            st.warning(f"No cost summary found for {technology}.")
            return

        metrics = sections["metrics"]
        metric_cols = st.columns(4)
        metric_cols[0].metric(
            "Total annualized cost",
            _format_cost_value(metrics.get("total_annualized_cost"), 0, " EUR/year"),
        )
        metric_cols[1].metric(
            "LCER",
            _format_cost_value(metrics.get("lcer"), 0, " EUR/MWh"),
        )
        metric_cols[2].metric(
            "Cost per dwelling",
            _format_cost_value(metrics.get("cost_per_dwelling"), 0, " EUR/year"),
        )
        metric_cols[3].metric(
            "Annual exceedance relieved",
            _format_cost_value(metrics.get("annual_relief"), 1, " MWh/year"),
        )

        st.markdown("**Annualized cost formula**")
        st.latex(sections["formula"])
        with st.expander("Formula terms"):
            term_view = st.radio(
                "Term scope",
                ["Annualized cost only", "All formula terms"],
                horizontal=True,
                label_visibility="collapsed",
                key=f"formula-term-scope-{technology}",
            )
            selected_terms = (
                sections["terms"]
                if term_view == "Annualized cost only"
                else sections["all_terms"]
            )
            terms_df = pd.DataFrame(
                [{"Symbol": symbol, "Meaning": meaning} for symbol, meaning in selected_terms.items()]
            )
            _render_cost_table(terms_df)
        with st.expander("Calculation steps to annualized cost"):
            st.caption(
                "Chronological formula chain used to move from sizing and cost inputs to total annualized cost."
            )
            _render_formula_chain(sections["formula_steps"])

        st.markdown("**Technology size**")
        _render_cost_table(sections["size"])

        table_cols = st.columns(2, gap="large")
        with table_cols[0]:
            st.markdown("**Cost assumptions**")
            _render_cost_table(sections["assumptions"])
        with table_cols[1]:
            st.markdown("**Calculated cost breakdown**")
            _render_cost_table(sections["costs"], table_kind="breakdown")

    with ranking_tab:
        if technology_results is None or technology_results.empty:
            st.warning("Technology KPI results are missing.")
            return
        ranking = economic_ranking_table(technology_results)
        numeric_formats = {
            "Total annualized cost [EUR/year]": "{:,.0f}",
            "LCER [EUR/MWh]": "{:,.0f}",
            "Annual exceedance relieved [MWh/year]": "{:,.1f}",
            "Cost per dwelling [EUR/dwelling/year]": "{:,.0f}",
            "CAPEX share [%]": "{:,.1f}",
            "OPEX share [%]": "{:,.1f}",
        }
        st.dataframe(
            ranking.style.format(numeric_formats),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("**Interactive KPI visualisation**")
        chart_view = st.radio(
            "KPI visualisation",
            ["Annualized cost breakdown", "LCER bar chart"],
            horizontal=True,
            label_visibility="collapsed",
            key="economic-ranking-kpi-chart-view",
        )
        if chart_view == "Annualized cost breakdown":
            cost_breakdown = annualized_cost_breakdown(results_dir)
            if cost_breakdown.empty:
                st.warning("Cost breakdown files are missing, so the annualized-cost chart cannot be shown.")
            else:
                st.plotly_chart(
                    make_annualized_cost_chart(cost_breakdown),
                    use_container_width=True,
                    theme="streamlit",
                )
                st.caption(
                    "Component values are shown inside bars where space permits; totals are shown above bars."
                )
        else:
            st.plotly_chart(
                make_lcer_bar_chart(technology_results),
                use_container_width=True,
                theme="streamlit",
            )


def show_dataframe(df: pd.DataFrame, use_container_width: bool = True) -> None:
    numeric_formats: dict[str, str] = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        col_key = str(col).casefold()
        if "percentile" in col_key:
            numeric_formats[col] = "{:,.2f}"
        elif "share" in col_key:
            numeric_formats[col] = "{:,.3f}"
        elif col_key.endswith("_mw") or "limit_mw" in col_key:
            numeric_formats[col] = "{:,.3f}"
        elif "hours" in col_key:
            numeric_formats[col] = "{:,.0f}"
        else:
            numeric_formats[col] = "{:,.1f}"
    st.dataframe(
        df.style.format(numeric_formats),
        use_container_width=use_container_width,
        hide_index=True,
    )


def figure_groups(area_code: str, figures_dir: Path) -> dict[str, list[Path]]:
    files = sorted(figures_dir.glob("*.png"), key=lambda path: path.name)
    selected = []
    hidden_figure_patterns = (
        "annual_net_load_after_only",
    )
    generic_prefixes = (
        "home_battery_5kwh",
        "community_battery_modular",
        "community_battery_800kwh",
        "htates_dispatch",
    )
    for path in files:
        name = path.name
        if any(pattern in name for pattern in hidden_figure_patterns):
            continue
        if area_code in name or name.startswith(generic_prefixes):
            selected.append(path)

    return {
        "Baseline": [p for p in selected if p.name.startswith("baseline")],
        "HT-ATES": [p for p in selected if p.name.startswith("htates")],
        "Community battery": [
            p
            for p in selected
            if p.name.startswith("community_battery_modular")
            or p.name.startswith("community_battery_800kwh")
        ],
        "Aggregated home batteries": [
            p for p in selected if p.name.startswith("home_battery_5kwh")
        ],
    }


def figure_caption(path: Path, area_code: str = "", area_name: str = "") -> str:
    """Convert a figure filename into a readable caption."""
    stem = path.stem
    for prefix in [
        "community_battery_modular_",
        "community_battery_800kwh_",
        "home_battery_5kwh_",
        "htates_dispatch_",
        "baseline_exceedance_",
    ]:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    code = str(area_code or "").upper()
    if code and code in stem.upper():
        stem = re.sub(re.escape(code), area_name or code, stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").strip().title()


def figure_display_width(path: Path) -> int:
    """Fallback width for figures outside the responsive two-column gallery."""
    name = path.name
    if "duration_curve" in name:
        return 760
    if "month" in name or "week" in name:
        return 720
    return 740


def _peak_month_window(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Return the calendar month with the strongest import/export exceedance."""
    df = data.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    month_key = df["timestamp"].dt.to_period("M")
    if mode == "export":
        mask = df["export_MW"] > df["export_limit_MW"]
        fallback_col = "export_MW"
    else:
        mask = df["import_MW"] > df["import_limit_MW"]
        fallback_col = "import_MW"

    monthly_exceedance_hours = mask.groupby(month_key).sum()
    if monthly_exceedance_hours.max() > 0:
        selected_month = monthly_exceedance_hours.idxmax()
    else:
        selected_month = df[fallback_col].groupby(month_key).max().idxmax()
    return df[month_key == selected_month]


def _plotly_net_load_chart(
    data: pd.DataFrame,
    title: str,
    after_col: str = "net_load_after_ates_MW",
    after_label: str = "After HT-ATES",
):
    import plotly.graph_objects as go

    import_limit = float(data["import_limit_MW"].iloc[0])
    export_limit = float(data["export_limit_MW"].iloc[0])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["net_load_MW"],
            mode="lines",
            name="Baseline net load",
            line={"color": "rgba(130,130,130,0.55)", "width": 1},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data[after_col],
            mode="lines",
            name=after_label,
            line={"color": "#2ca25f", "width": 1.2},
        )
    )
    fig.add_hline(y=import_limit, line_dash="dash", line_color="#2b6cb0", annotation_text="Import limit")
    fig.add_hline(y=-export_limit, line_dash="dash", line_color="#dd6b20", annotation_text="Export limit")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(
        title=title,
        height=360,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        yaxis_title="MW",
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def _plotly_soc_chart(
    data: pd.DataFrame,
    soc_col: str = "soc_MWh",
    title: str = "HT-ATES: seasonal state of charge",
    yaxis_title: str = "MWhth",
):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data[soc_col],
            mode="lines",
            name="Stored recoverable heat",
            line={"color": "#4a5568", "width": 1.4},
        )
    )
    fig.update_layout(
        title=title,
        height=320,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        yaxis_title=yaxis_title,
        showlegend=False,
    )
    return fig


def _plotly_residual_duration_chart(
    data: pd.DataFrame,
    title: str = "HT-ATES: residual exceedance duration curve",
    after_label: str = "Residual after HT-ATES",
):
    import plotly.graph_objects as go

    before = data["total_exceedance_MW"].sort_values(ascending=False).reset_index(drop=True)
    after = data["total_exceedance_after_MW"].sort_values(ascending=False).reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=before, mode="lines", name="Baseline exceedance", line={"color": "#718096"}))
    fig.add_trace(go.Scatter(y=after, mode="lines", name=after_label, line={"color": "#2ca25f"}))
    fig.update_layout(
        title=title,
        height=320,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title="Hours sorted from highest to lowest",
        yaxis_title="MW above fixed limits",
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def show_dispatch_charts_from_csv(
    results_dir: Path,
    dispatch_filename: str,
    technology_label: str,
    after_col: str,
    soc_col: str,
    after_label: str,
) -> bool:
    """Show interactive dispatch charts directly from a cached dispatch CSV."""
    dispatch_path = results_dir / dispatch_filename
    if not dispatch_path.exists():
        return False

    data = pd.read_csv(dispatch_path)
    required = {
        "timestamp",
        "net_load_MW",
        after_col,
        "import_limit_MW",
        "export_limit_MW",
        "import_MW",
        "export_MW",
        "total_exceedance_MW",
        "total_exceedance_after_MW",
        soc_col,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        st.warning(f"{technology_label} dispatch CSV exists, but is missing columns: {', '.join(missing)}")
        return True

    data["timestamp"] = pd.to_datetime(data["timestamp"])
    st.caption(f"Interactive charts rendered directly from `{dispatch_filename}`.")
    st.plotly_chart(
        _plotly_net_load_chart(
            data,
            f"{technology_label}: annual net load before and after grid exceedance relief",
            after_col=after_col,
            after_label=after_label,
        ),
        use_container_width=True,
        theme="streamlit",
    )
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.plotly_chart(
            _plotly_net_load_chart(
                _peak_month_window(data, "import"),
                f"{technology_label}: month with most import exceedance hours",
                after_col=after_col,
                after_label=after_label,
            ),
            use_container_width=True,
            theme="streamlit",
        )
        st.plotly_chart(
            _plotly_soc_chart(
                data,
                soc_col=soc_col,
                title=f"{technology_label}: state of charge",
                yaxis_title="MWh",
            ),
            use_container_width=True,
            theme="streamlit",
        )
    with col_right:
        st.plotly_chart(
            _plotly_net_load_chart(
                _peak_month_window(data, "export"),
                f"{technology_label}: month with most export exceedance hours",
                after_col=after_col,
                after_label=after_label,
            ),
            use_container_width=True,
            theme="streamlit",
        )
        st.plotly_chart(
            _plotly_residual_duration_chart(
                data,
                title=f"{technology_label}: residual exceedance duration curve",
                after_label=f"Residual after {technology_label}",
            ),
            use_container_width=True,
            theme="streamlit",
        )
    return True


def show_htates_cached_charts(results_dir: Path) -> bool:
    """Show HT-ATES charts directly from cached CSV results."""
    return show_dispatch_charts_from_csv(
        results_dir,
        "htates_dispatch_profile.csv",
        "HT-ATES",
        "net_load_after_ates_MW",
        "soc_MWh",
        "After HT-ATES",
    )


def show_community_battery_cached_charts(results_dir: Path) -> bool:
    """Show modular community battery charts directly from cached CSV results."""
    return show_dispatch_charts_from_csv(
        results_dir,
        "community_battery_modular_dispatch_profile.csv",
        "Community battery",
        "net_load_after_battery_MW",
        "battery_SOC_MWh",
        "After battery",
    )


def show_home_battery_cached_charts(results_dir: Path) -> bool:
    """Show aggregated home battery charts directly from cached CSV results."""
    return show_dispatch_charts_from_csv(
        results_dir,
        "home_battery_5kwh_dispatch_profile.csv",
        "Aggregated home batteries",
        "net_load_after_battery_MW",
        "battery_SOC_MWh",
        "After home batteries",
    )


def show_figures(area_code: str, figures_dir: Path, results_dir: Path | None = None) -> None:
    groups = figure_groups(area_code, figures_dir)
    cached_chart_renderers = {}
    if results_dir is not None:
        cached_chart_renderers = {
            "HT-ATES": (
                results_dir / "htates_dispatch_profile.csv",
                show_htates_cached_charts,
            ),
            "Community battery": (
                results_dir / "community_battery_modular_dispatch_profile.csv",
                show_community_battery_cached_charts,
            ),
            "Aggregated home batteries": (
                results_dir / "home_battery_5kwh_dispatch_profile.csv",
                show_home_battery_cached_charts,
            ),
        }
    available_cached_tabs = [
        name for name, (path, _) in cached_chart_renderers.items() if path.exists()
    ]
    if not any(groups.values()) and not available_cached_tabs:
        st.info("No figures found yet. Run the model with plots enabled to generate figures.")
        return
    display_name = area_display_name(area_code)

    tab_items = [(name, paths) for name, paths in groups.items() if paths]
    for cached_name in available_cached_tabs:
        if not any(name == cached_name for name, _ in tab_items):
            insert_at = 0 if cached_name == "HT-ATES" else len(tab_items)
            tab_items.insert(insert_at, (cached_name, []))

    tabs = st.tabs([name for name, _ in tab_items])
    for tab, (name, paths) in zip(tabs, tab_items):
        with tab:
            if name in cached_chart_renderers:
                dispatch_path, renderer = cached_chart_renderers[name]
                if dispatch_path.exists():
                    renderer(results_dir)
                    continue
            st.caption("Figures are shown in a two-column layout for scanning. Open an image in a new tab for full resolution.")
            for row_start in range(0, len(paths), 2):
                cols = st.columns(2, gap="large")
                for col, path in zip(cols, paths[row_start:row_start + 2]):
                    with col:
                        st.image(
                            str(path),
                            caption=figure_caption(path, area_code, display_name),
                            use_container_width=True,
                        )


def download_button_for_file(path: Path, key_prefix: str = "download") -> None:
    if not path.exists() or path.is_dir():
        return
    st.download_button(
        label=f"Download {path.name}",
        data=path.read_bytes(),
        file_name=path.name,
        mime="text/csv" if path.suffix.lower() == ".csv" else "application/octet-stream",
        key=f"{key_prefix}-{path.name}",
    )


def sensitivity_result_paths(results_dir: Path, kind: str) -> list[Path]:
    return [results_dir / name for name in SENSITIVITY_RESULT_FILES[kind]]


def has_sensitivity_outputs(results_dir: Path, kind: str) -> bool:
    return all(path.exists() for path in sensitivity_result_paths(results_dir, kind))


def sensitivity_figures_dir(figures_dir: Path, kind: str) -> Path:
    return figures_dir / f"{kind}_sensitivity"


def show_sensitivity_downloads(results_dir: Path, kind: str) -> None:
    existing = [path for path in sensitivity_result_paths(results_dir, kind) if path.exists()]
    if not existing:
        st.info("No downloadable files for this sensitivity analysis yet.")
        return
    for path in existing:
        download_button_for_file(path, key_prefix=f"download-{kind}")


def show_downloads(results_dir: Path) -> None:
    wanted = [
        results_dir / "base_case_summary.csv",
        results_dir / "technology_results.csv",
        results_dir / "baseline_exceedance.csv",
        results_dir / "run_summary.json",
    ]
    for filenames in SENSITIVITY_RESULT_FILES.values():
        wanted.extend(results_dir / name for name in filenames)
    existing = [path for path in wanted if path.exists()]
    if not existing:
        st.info("No downloadable outputs found yet.")
        return
    for path in existing:
        download_button_for_file(path, key_prefix="download-all")


def run_pipeline_from_app(
    area_code: str,
    mode: str,
    with_plots: bool,
    pv_profile_year: int | None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, Any], str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        summary = run_mode(
            mode=mode,
            output_dir=scenario_output_dir(area_code, pv_profile_year),
            no_plots=not with_plots,
            area_code=area_code,
            pv_profile_year=pv_profile_year,
            progress_callback=progress_callback,
        )
    return summary, buffer.getvalue()


def run_sensitivity_from_app(
    area_code: str,
    area_type: str | None,
    mode: str,
    mode_label: str,
    pv_profile_year: int | None,
    pv_profile_label: str,
) -> bool:
    """Run one sensitivity mode from Streamlit and update session state."""
    status = st.status(f"Running {mode_label}...", expanded=True)
    progress_bar = st.progress(0)
    progress_text = st.empty()

    def update_progress(completed: int, total: int, message: str) -> None:
        if total <= 0:
            fraction = 0.0
        else:
            fraction = max(0.0, min(1.0, float(completed) / float(total)))
        progress_bar.progress(fraction)
        progress_text.caption(f"{fraction * 100:,.0f}% - {message}")

    update_progress(0, 1, f"Starting {mode_label}")
    try:
        with st.spinner("This may take several minutes. Existing base-case outputs are reused where possible."):
            summary, log = run_pipeline_from_app(
                area_code,
                mode,
                with_plots=False,
                pv_profile_year=pv_profile_year,
                progress_callback=update_progress,
            )
        st.session_state["last_area_code"] = area_code
        st.session_state["last_area_type"] = area_type
        st.session_state["last_pv_profile_year"] = pv_profile_year
        st.session_state["last_mode"] = mode
        st.session_state["last_run_summary"] = summary
        st.session_state["last_log"] = log
        status.update(label=f"{mode_label.capitalize()} completed", state="complete", expanded=False)
        progress_bar.progress(1.0)
        progress_text.caption(f"100% - Finished {mode_label}")
        st.success(
            f"Finished {mode_label} for {area_code} using {pv_profile_label}. "
            f"Outputs saved to {scenario_output_dir(area_code, pv_profile_year)}."
        )
        return True
    except Exception as exc:
        status.update(label=f"{mode_label.capitalize()} failed", state="error", expanded=True)
        progress_text.caption(f"Stopped while running {mode_label}.")
        st.error(str(exc))
        return False


def show_sensitivity_figures(figures_dir: Path, kind: str) -> None:
    fig_dir = sensitivity_figures_dir(figures_dir, kind)
    figures = sorted(
        [
            path
            for pattern in ("*.png", "*.jpg", "*.jpeg")
            for path in fig_dir.glob(pattern)
        ],
        key=lambda path: path.name,
    )
    if not figures:
        st.info(
            f"No separate {kind} sensitivity figures found yet. "
            "The numerical tables below can still be used for interpretation."
        )
        return
    st.markdown("**Figures**")
    for left, right in zip(figures[0::2], figures[1::2] + [None]):
        cols = st.columns(2)
        cols[0].image(left, caption=left.stem.replace("_", " ").title(), use_container_width=True)
        if right is not None:
            cols[1].image(right, caption=right.stem.replace("_", " ").title(), use_container_width=True)


ECONOMIC_SENSITIVITY_LABELS = {
    "aggregator_control_cost_eur_per_unit_year": "Aggregator/control cost",
    "average_well_depth_m": "Average well depth",
    "battery_capex_multiplier": "Battery CAPEX multiplier",
    "electricity_price_eur_per_mwh": "Electricity price",
    "fixed_opex_multiplier": "Fixed OPEX multiplier",
    "fixed_opex_per_unit_eur_per_year": "Fixed OPEX per battery",
    "grid_tariff_multiplier": "Grid tariff multiplier",
    "lifetime_years": "Lifetime",
    "modular_integration_premium": "Modular integration premium",
    "thermal_to_pump_electricity_ratio": "Pump electricity ratio",
    "total_capex_multiplier": "Total CAPEX multiplier",
    "unit_capex_eur": "Unit CAPEX",
    "wacc": "WACC",
}


ECONOMIC_SENSITIVITY_STYLE = {
    "Total CAPEX multiplier": {"color": "#222222", "dash": "solid", "symbol": "circle"},
    "Battery CAPEX multiplier": {"color": "#222222", "dash": "solid", "symbol": "circle"},
    "Unit CAPEX": {"color": "#222222", "dash": "solid", "symbol": "circle"},
    "WACC": {"color": "#555555", "dash": "dash", "symbol": "square"},
    "Lifetime": {"color": "#888888", "dash": "dashdot", "symbol": "triangle-up"},
    "Fixed OPEX multiplier": {"color": "#2F5F64", "dash": "solid", "symbol": "triangle-down"},
    "Fixed OPEX per battery": {"color": "#2F5F64", "dash": "solid", "symbol": "triangle-down"},
    "Electricity price": {"color": "#6D8299", "dash": "dash", "symbol": "cross"},
    "Average well depth": {"color": "#8B6F47", "dash": "dot", "symbol": "diamond"},
    "Pump electricity ratio": {"color": "#9A8C7A", "dash": "dashdot", "symbol": "star"},
    "Grid tariff multiplier": {"color": "#9A8C7A", "dash": "dot", "symbol": "diamond"},
    "Modular integration premium": {"color": "#9A8C7A", "dash": "dot", "symbol": "star"},
    "Aggregator/control cost": {"color": "#9A8C7A", "dash": "dot", "symbol": "diamond"},
}


def _economic_base_parameter_value(group: pd.DataFrame) -> float:
    """Find the parameter value closest to the base-case LCER in a sensitivity group."""
    ordered = group.dropna(subset=["parameter_value", "lcer_eur_per_mwh"]).copy()
    if ordered.empty:
        return float("nan")
    tech_median = ordered["lcer_eur_per_mwh"].median()
    idx = (ordered["lcer_eur_per_mwh"] - tech_median).abs().idxmin()
    return float(ordered.loc[idx, "parameter_value"])


def prepare_economic_spider_data(results_df: pd.DataFrame, technology: str) -> pd.DataFrame:
    """Prepare relative x-values and readable labels for one technology."""
    df = results_df[results_df["technology"].astype(str) == technology].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "technology",
                "parameter",
                "parameter_value",
                "lcer_eur_per_mwh",
                "base_parameter_value",
                "relative_value",
                "parameter_label",
            ]
        )
    df["parameter_value"] = pd.to_numeric(df["parameter_value"], errors="coerce")
    df["lcer_eur_per_mwh"] = pd.to_numeric(df["lcer_eur_per_mwh"], errors="coerce")
    df = df.dropna(subset=["parameter_value", "lcer_eur_per_mwh"])
    base_values = {
        parameter: _economic_base_parameter_value(group)
        for parameter, group in df.groupby("parameter")
    }
    df["base_parameter_value"] = df["parameter"].map(base_values)
    df["relative_value"] = df["parameter_value"] / df["base_parameter_value"]
    df = df[df["relative_value"].replace([float("inf"), -float("inf")], pd.NA).notna()]
    df["parameter_label"] = df["parameter"].map(ECONOMIC_SENSITIVITY_LABELS).fillna(
        df["parameter"].astype(str).str.replace("_", " ").str.title()
    )
    return df.sort_values(["parameter_label", "relative_value"])


def make_economic_spider_chart(results_df: pd.DataFrame, technology: str):
    """Create an interactive LCER spider chart for one technology."""
    import plotly.graph_objects as go

    df = prepare_economic_spider_data(results_df, technology)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title=f"Economic sensitivity of LCER - {technology}")
        return fig

    base_lcer = float(df.loc[(df["relative_value"] - 1.0).abs().idxmin(), "lcer_eur_per_mwh"])
    for parameter_label, group in df.groupby("parameter_label", sort=True):
        style = ECONOMIC_SENSITIVITY_STYLE.get(
            parameter_label,
            {"color": "#666666", "dash": "solid", "symbol": "circle"},
        )
        fig.add_trace(
            go.Scatter(
                x=group["relative_value"],
                y=group["lcer_eur_per_mwh"],
                mode="lines+markers",
                name=parameter_label,
                line={"color": style["color"], "dash": style["dash"], "width": 2},
                marker={"symbol": style["symbol"], "size": 7},
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Relative value: %{x:.2f}<br>"
                    "LCER: %{y:,.0f} EUR/MWh<extra></extra>"
                ),
            )
        )

    fig.add_vline(x=1.0, line_width=1, line_dash="dot", line_color="rgba(160,160,160,0.75)")
    fig.add_hline(y=base_lcer, line_width=1, line_dash="dot", line_color="rgba(160,160,160,0.45)")
    fig.add_annotation(
        x=0.02,
        y=base_lcer,
        xref="paper",
        yref="y",
        text=f"Base LCER: {base_lcer:,.0f} EUR/MWh",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font={"size": 10},
    )
    fig.update_layout(
        title=f"Economic sensitivity of LCER - {technology}",
        height=430,
        margin={"l": 10, "r": 10, "t": 55, "b": 20},
        xaxis_title="Parameter value relative to base case",
        yaxis_title="LCER [EUR/MWh]",
        legend={"orientation": "h", "y": -0.28, "x": 0.5, "xanchor": "center", "font": {"size": 10}},
    )
    fig.update_xaxes(range=[0, max(2.55, float(df["relative_value"].max()) * 1.08)])
    return fig


def _ranking_stability_stats(results_df: pd.DataFrame) -> dict[str, Any] | None:
    if results_df is None or results_df.empty:
        return None
    required = {"parameter", "parameter_value", "technology", "lcer_eur_per_mwh"}
    if not required.issubset(results_df.columns):
        return None
    df = results_df.copy()
    df["lcer_eur_per_mwh"] = pd.to_numeric(df["lcer_eur_per_mwh"], errors="coerce")
    df = df.dropna(subset=["lcer_eur_per_mwh"])
    if df.empty:
        return None
    winners = (
        df.sort_values("lcer_eur_per_mwh")
        .groupby(["parameter", "parameter_value"], as_index=False)
        .first()
    )
    winner_counts = winners["technology"].value_counts()
    top_technology = str(winner_counts.index[0])
    top_count = int(winner_counts.iloc[0])
    total = int(len(winners))
    share = top_count / total * 100.0 if total else 0.0
    ranking_signatures = (
        df.sort_values(["parameter", "parameter_value", "lcer_eur_per_mwh"])
        .groupby(["parameter", "parameter_value"])["technology"]
        .apply(lambda s: tuple(s.astype(str)))
    )
    ranking_changed = ranking_signatures.nunique() > 1
    return {
        "top_technology": top_technology,
        "top_count": top_count,
        "total": total,
        "share": share,
        "ranking_changed": ranking_changed,
    }


def _ranking_stability_text(results_df: pd.DataFrame, group_label: str) -> str:
    stats = _ranking_stability_stats(results_df)
    if stats is None:
        return "Ranking stability cannot be calculated because required LCER columns are missing."
    top_technology = stats["top_technology"]
    top_count = stats["top_count"]
    total = stats["total"]
    share = stats["share"]
    ranking_changed = stats["ranking_changed"]
    changed_text = "ranking changes occur" if ranking_changed else "the ranking is stable"
    return (
        f"For {group_label}, **{top_technology}** is the lowest-LCER option in "
        f"{top_count} of {total} scenarios ({share:.0f}%). Overall, {changed_text}."
    )


def _bold_markdown_to_html(text: str) -> str:
    escaped = html.escape(str(text))
    return re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", escaped)


def _sensitivity_parameter_label(parameter: str) -> str:
    if parameter in ECONOMIC_SENSITIVITY_LABELS:
        return ECONOMIC_SENSITIVITY_LABELS[parameter]
    if parameter in TECHNICAL_PARAMETER_TITLES:
        return TECHNICAL_PARAMETER_TITLES[parameter].split(". ", 1)[-1]
    return parameter.replace("_", " ")


def _strongest_sensitivity_text(results_df: pd.DataFrame, group_label: str) -> str:
    if results_df is None or results_df.empty:
        return ""
    required = {"parameter", "technology", "lcer_eur_per_mwh"}
    if not required.issubset(results_df.columns):
        return ""
    df = results_df.copy()
    df["lcer_eur_per_mwh"] = pd.to_numeric(df["lcer_eur_per_mwh"], errors="coerce")
    ranges = (
        df.dropna(subset=["lcer_eur_per_mwh"])
        .groupby(["technology", "parameter"])["lcer_eur_per_mwh"]
        .agg(lambda x: float(x.max() - x.min()))
        .reset_index(name="lcer_range")
        .sort_values("lcer_range", ascending=False)
    )
    if ranges.empty:
        return ""
    strongest = ranges.iloc[0]
    parameter_label = _sensitivity_parameter_label(str(strongest["parameter"]))
    return (
        f"The largest LCER spread in {group_label} is for **{strongest['technology']}** "
        f"under **{parameter_label}** ({strongest['lcer_range']:,.0f} EUR/MWh)."
    )


def render_sensitivity_insight_box(
    results_df: pd.DataFrame | None,
    group_label: str,
) -> None:
    if results_df is None or results_df.empty:
        return
    st.markdown("**Interpretation and ranking stability**")
    stats = _ranking_stability_stats(results_df)
    if stats is not None:
        cols = st.columns(3)
        cols[0].metric("Most frequent rank 1", stats["top_technology"])
        cols[1].metric("Rank-1 stability", f"{stats['share']:.0f}%")
        cols[2].metric(
            "Ranking status",
            "Changes" if stats["ranking_changed"] else "Stable",
        )
    stability = _ranking_stability_text(results_df, group_label)
    strongest = _strongest_sensitivity_text(results_df, group_label)
    body = f"{_bold_markdown_to_html(stability)}<br>{_bold_markdown_to_html(strongest)}"
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Interpretation</strong><br>
            {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_economic_sensitivity_spiders(results_dir: Path) -> None:
    results_path = results_dir / "economic_sensitivity_results.csv"
    results_df = read_csv_if_exists(results_path)
    if results_df is None or results_df.empty:
        st.warning("Economic sensitivity results are missing. Run economic sensitivity to create the LCER spider charts.")
        return

    preferred = ["HT-ATES", "Community battery", "Aggregated home batteries"]
    present = set(results_df["technology"].astype(str)) if "technology" in results_df.columns else set()
    technologies = [technology for technology in preferred if technology in present]
    missing = [technology for technology in preferred if technology not in present]
    if missing:
        st.info(
            "Some technologies are not included in this sensitivity output: "
            f"{', '.join(missing)}. This can happen when the selected area has no usable "
            "ThermoGIS-HTO data, so HT-ATES is not evaluated for that area."
        )

    inconsistent = []
    for technology in technologies:
        prepared = prepare_economic_spider_data(results_df, technology)
        if prepared.empty or "relative_value" not in prepared.columns:
            continue
        base_points = prepared[(prepared["relative_value"] - 1.0).abs() < 1e-6]
        if not base_points.empty and (base_points["lcer_eur_per_mwh"].max() - base_points["lcer_eur_per_mwh"].min()) > 1.0:
            inconsistent.append(technology)
    if inconsistent:
        st.warning(
            "The existing economic sensitivity CSV has inconsistent base-case LCER points for "
            f"{', '.join(inconsistent)}. Rerun economic sensitivity to regenerate it with the corrected OPEX handling."
        )
    st.markdown("**LCER spider charts**")
    st.caption(
        "Each line varies one economic parameter while keeping the technical sizing and dispatch fixed. "
        "The x-axis is relative to the base-case parameter value; the y-axis is LCER."
    )
    if not technologies:
        st.warning("No recognized technologies are available in the economic sensitivity output.")
        return
    cols = st.columns(max(len(technologies), 1))
    for col, technology in zip(cols, technologies):
        with col:
            st.plotly_chart(
                make_economic_spider_chart(results_df, technology),
                use_container_width=True,
                theme="streamlit",
            )
    render_sensitivity_insight_box(results_df, "economic sensitivity")


TECHNICAL_GENERAL_PARAMETERS = [
    "exceedance_reference_percentile",
    "pv_generation_multiplier",
]

TECHNICAL_SPECIFIC_PARAMETERS = [
    "home_battery_aggregator_available_fraction",
    "community_battery_max_modules_per_base_unit",
    "reference_heat_pump_cop",
    "charging_heat_pump_cop",
]

TECHNICAL_PARAMETER_TITLES = {
    "exceedance_reference_percentile": "A. Exceedance reference percentile",
    "pv_generation_multiplier": "B. PV generation multiplier",
    "home_battery_aggregator_available_fraction": "A. Home-battery availability",
    "community_battery_max_modules_per_base_unit": "B. Community-battery modularity",
    "reference_heat_pump_cop": "C. Reference heat-pump COP",
    "charging_heat_pump_cop": "D. Charging heat-pump COP",
}

TECHNICAL_PARAMETER_AXIS_TITLES = {
    "exceedance_reference_percentile": "Reference percentile",
    "pv_generation_multiplier": "PV multiplier",
    "home_battery_aggregator_available_fraction": "Available share",
    "community_battery_max_modules_per_base_unit": "Maximum modules per base unit",
    "reference_heat_pump_cop": "COP_ref",
    "charging_heat_pump_cop": "COP_ch",
}

TECHNICAL_TECH_COLORS = {
    "HT-ATES": "#4A4A4A",
    "Community battery": "#858585",
    "Aggregated home batteries": "#B8B8B8",
}


def _technical_scenario_label(parameter: str, value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if parameter == "exceedance_reference_percentile":
        return f"P{numeric * 100:g}"
    if parameter == "pv_generation_multiplier":
        return f"PV x {numeric:.2f}"
    if parameter == "home_battery_aggregator_available_fraction":
        return f"Available share {numeric * 100:.0f}%"
    if parameter == "community_battery_max_modules_per_base_unit":
        return f"Mmax {int(round(numeric))}"
    if parameter == "reference_heat_pump_cop":
        return f"COP_ref {numeric:g}"
    if parameter == "charging_heat_pump_cop":
        return f"COP_ch {numeric:g}"
    return f"{numeric:g}"


def _load_technical_sensitivity_group(results_dir: Path, group: str) -> pd.DataFrame | None:
    """Load split technical sensitivity results, falling back to the older combined CSV."""
    if group == "general":
        preferred = results_dir / "technical_sensitivity_general_results.csv"
        parameters = TECHNICAL_GENERAL_PARAMETERS
    elif group == "technology-specific":
        preferred = results_dir / "technical_sensitivity_technology_specific_results.csv"
        parameters = TECHNICAL_SPECIFIC_PARAMETERS
    else:
        preferred = results_dir / "technical_sensitivity_results.csv"
        parameters = TECHNICAL_GENERAL_PARAMETERS + TECHNICAL_SPECIFIC_PARAMETERS

    df = read_csv_if_exists(preferred)
    if df is not None and not df.empty:
        return df

    fallback = read_csv_if_exists(results_dir / "technical_sensitivity_results.csv")
    if fallback is None or fallback.empty or "parameter" not in fallback.columns:
        return None
    return fallback[fallback["parameter"].isin(parameters)].copy()


def _prepare_technical_plot_data(df: pd.DataFrame, parameters: list[str]) -> pd.DataFrame:
    out = df[df["parameter"].isin(parameters)].copy()
    if out.empty:
        return out
    out["parameter_value"] = pd.to_numeric(out["parameter_value"], errors="coerce")
    out["lcer_eur_per_mwh"] = pd.to_numeric(out["lcer_eur_per_mwh"], errors="coerce")
    out["annualized_cost_kEUR_per_year"] = (
        pd.to_numeric(out["total_annualized_cost_eur_per_year"], errors="coerce") / 1000.0
    )
    out["scenario_label"] = [
        _technical_scenario_label(parameter, value)
        for parameter, value in zip(out["parameter"], out["parameter_value"])
    ]
    return out.dropna(subset=["parameter_value"])


def _add_grouped_bar_trace(fig: Any, data: pd.DataFrame, y_column: str, row: int, col: int) -> None:
    import plotly.graph_objects as go

    for technology in ["HT-ATES", "Community battery", "Aggregated home batteries"]:
        subset = data[data["technology"] == technology]
        if subset.empty:
            continue
        subset = subset.sort_values("parameter_value")
        fig.add_trace(
            go.Bar(
                x=subset["scenario_label"],
                y=subset[y_column],
                name=technology,
                marker_color=TECHNICAL_TECH_COLORS.get(technology, "#777777"),
                marker_line={"color": "#333333", "width": 0.8},
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "%{x}<br>"
                    "%{y:,.1f}<extra></extra>"
                ),
                showlegend=(row == 1 and col == 1),
            ),
            row=row,
            col=col,
        )


def make_technical_general_bar_chart(df: pd.DataFrame, metric: str):
    from plotly.subplots import make_subplots

    y_column = "lcer_eur_per_mwh" if metric == "LCER" else "annualized_cost_kEUR_per_year"
    y_title = "LCER [EUR/MWh]" if metric == "LCER" else "Annualized cost [kEUR/year]"
    data = _prepare_technical_plot_data(df, TECHNICAL_GENERAL_PARAMETERS)
    shared_y_max = (
        _nice_lcer_axis_max(data[y_column])
        if metric == "LCER"
        else _nice_cost_axis_max(data[y_column])
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[TECHNICAL_PARAMETER_TITLES[p] for p in TECHNICAL_GENERAL_PARAMETERS],
        horizontal_spacing=0.09,
    )
    for idx, parameter in enumerate(TECHNICAL_GENERAL_PARAMETERS, start=1):
        _add_grouped_bar_trace(fig, data[data["parameter"] == parameter], y_column, 1, idx)
        fig.update_xaxes(title_text=TECHNICAL_PARAMETER_AXIS_TITLES[parameter], row=1, col=idx)
    fig.update_yaxes(title_text=y_title, range=[0, shared_y_max], row=1, col=1)
    fig.update_yaxes(title_text=y_title, range=[0, shared_y_max], row=1, col=2)
    fig.update_layout(
        barmode="group",
        height=430,
        margin={"l": 10, "r": 10, "t": 70, "b": 30},
        legend={"orientation": "h", "y": 1.16, "x": 0.5, "xanchor": "center"},
    )
    return fig


def _tech_specific_subset(df: pd.DataFrame, parameter: str) -> pd.DataFrame:
    data = df[df["parameter"] == parameter].copy()
    if parameter == "home_battery_aggregator_available_fraction":
        data = data[data["technology"] == "Aggregated home batteries"]
    elif parameter == "community_battery_max_modules_per_base_unit":
        data = data[data["technology"] == "Community battery"]
    elif parameter in {"reference_heat_pump_cop", "charging_heat_pump_cop"}:
        data = data[data["technology"] == "HT-ATES"]
    return data.sort_values("parameter_value")


def _specific_bar_text(data: pd.DataFrame, parameter: str) -> list[str]:
    if parameter == "home_battery_aggregator_available_fraction" and "required_units" in data.columns:
        return [f"{int(float(v))} units" if pd.notna(v) else "" for v in data["required_units"]]
    if parameter == "community_battery_max_modules_per_base_unit" and "required_units" in data.columns:
        return [str(v) if pd.notna(v) else "" for v in data["required_units"]]
    return ["" for _ in range(len(data))]


def _nice_cost_axis_max(values: pd.Series) -> float:
    """Return a shared, readable kEUR/year axis ceiling for cost panels."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return 1.0
    raw_max = max(float(numeric.max()) * 1.08, 1.0)
    if raw_max <= 100:
        step = 25
    elif raw_max <= 500:
        step = 100
    elif raw_max <= 1000:
        step = 200
    else:
        step = 500
    return float(((int(raw_max + step - 1) // step) * step))


def _nice_lcer_axis_max(values: pd.Series) -> float:
    """Return a shared, report-friendly LCER axis ceiling for sensitivity panels."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return 1.0
    raw_max = max(float(numeric.max()) * 1.08, 1.0)
    if raw_max <= 1000:
        step = 250
    elif raw_max <= 6000:
        step = 1000
    elif raw_max <= 15000:
        step = 2500
    else:
        step = 5000
    return float(((int(raw_max + step - 1) // step) * step))


def make_technical_specific_bar_chart(df: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    data = _prepare_technical_plot_data(df, TECHNICAL_SPECIFIC_PARAMETERS)
    shared_y_max = _nice_lcer_axis_max(data["lcer_eur_per_mwh"])
    available_parameters = [
        parameter
        for parameter in TECHNICAL_SPECIFIC_PARAMETERS
        if not _tech_specific_subset(data, parameter).empty
    ]
    if not available_parameters:
        available_parameters = TECHNICAL_SPECIFIC_PARAMETERS
    n_panels = len(available_parameters)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int((n_panels + n_cols - 1) / n_cols)
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[TECHNICAL_PARAMETER_TITLES[p] for p in available_parameters],
        horizontal_spacing=0.12,
        vertical_spacing=0.18,
    )
    positions = [
        (idx // n_cols + 1, idx % n_cols + 1)
        for idx in range(n_panels)
    ]
    for parameter, (row, col) in zip(available_parameters, positions):
        subset = _tech_specific_subset(data, parameter)
        if subset.empty:
            continue
        technology = str(subset["technology"].iloc[0])
        fig.add_trace(
            go.Bar(
                x=subset["scenario_label"],
                y=subset["lcer_eur_per_mwh"],
                text=_specific_bar_text(subset, parameter),
                textposition="outside",
                name=technology,
                marker_color=TECHNICAL_TECH_COLORS.get(technology, "#777777"),
                marker_line={"color": "#333333", "width": 0.8},
                hovertemplate="<b>%{x}</b><br>LCER: %{y:,.0f} EUR/MWh<extra></extra>",
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text=TECHNICAL_PARAMETER_AXIS_TITLES[parameter], row=row, col=col)
        fig.update_yaxes(title_text="LCER [EUR/MWh]", range=[0, shared_y_max], row=row, col=col)
    fig.update_layout(
        height=720 if n_rows > 1 else 430,
        margin={"l": 10, "r": 10, "t": 70, "b": 30},
    )
    return fig


def render_technical_general_sensitivity(results_dir: Path) -> None:
    df = _load_technical_sensitivity_group(results_dir, "general")
    if df is None or df.empty:
        st.warning("General technical sensitivity results are missing. Run the general sensitivity to create the charts.")
        return
    metric = st.radio(
        "Show",
        ["LCER", "Annualized cost"],
        horizontal=True,
        key="technical-general-metric",
        help="LCER matches the main technical sensitivity figure; annualized cost is the supporting cost view.",
    )
    st.plotly_chart(
        make_technical_general_bar_chart(df, metric),
        use_container_width=True,
        theme="streamlit",
    )
    render_sensitivity_insight_box(df, "general technical sensitivity")


def render_technical_specific_sensitivity(results_dir: Path) -> None:
    df = _load_technical_sensitivity_group(results_dir, "technology-specific")
    if df is None or df.empty:
        st.warning(
            "Technology-specific technical sensitivity results are missing. "
            "Run the technology-specific sensitivity to create the chart."
        )
        return
    st.plotly_chart(
        make_technical_specific_bar_chart(df),
        use_container_width=True,
        theme="streamlit",
    )


def show_sensitivity_tables(results_dir: Path, kind: str) -> None:
    results_path, summary_path = sensitivity_result_paths(results_dir, kind)
    summary_df = read_csv_if_exists(summary_path)
    results_df = read_csv_if_exists(results_path)
    if (results_df is None or results_df.empty) and kind == "technical_general":
        results_df = _load_technical_sensitivity_group(results_dir, "general")
    if (results_df is None or results_df.empty) and kind == "technical_specific":
        results_df = _load_technical_sensitivity_group(results_dir, "technology-specific")
    if (summary_df is None or summary_df.empty) and results_df is not None and not results_df.empty:
        summary_df = (
            results_df.groupby(["sensitivity", "parameter", "technology"], as_index=False)
            .agg(
                min_lcer_eur_per_mwh=("lcer_eur_per_mwh", "min"),
                max_lcer_eur_per_mwh=("lcer_eur_per_mwh", "max"),
                min_annualized_cost_kEUR_per_year=(
                    "total_annualized_cost_eur_per_year",
                    lambda x: float(pd.to_numeric(x, errors="coerce").min()) / 1000.0,
                ),
                max_annualized_cost_kEUR_per_year=(
                    "total_annualized_cost_eur_per_year",
                    lambda x: float(pd.to_numeric(x, errors="coerce").max()) / 1000.0,
                ),
            )
        )

    if summary_df is None or summary_df.empty:
        st.warning(f"{kind.capitalize()} sensitivity summary is missing.")
    else:
        st.markdown("**Summary table**")
        show_dataframe(summary_df)

    if results_df is None or results_df.empty:
        st.warning(f"{kind.capitalize()} sensitivity detailed results are missing.")
    else:
        with st.expander("Detailed sensitivity results"):
            show_dataframe(results_df)


def render_sensitivity_analysis(
    area_code: str,
    area_type: str | None,
    results_dir: Path,
    figures_dir: Path,
    selected_pv_profile_year: int | None,
    selected_pv_profile_label: str,
    disabled: bool,
) -> None:
    """Render separated economic and technical sensitivity controls and outputs."""
    st.header("5. Sensitivity analysis")
    st.caption(
        "Run cost-only and technical sensitivities separately. Figures are shown first; "
        "interpretation and ranking stability are available below each chart."
    )
    htates_feasible, htates_reason = htates_availability_from_results(results_dir)
    if htates_feasible is False:
        st.info(
            "HT-ATES is not available for this selected area, so HT-ATES cost and COP "
            f"sensitivities are skipped to reduce runtime. Reason: {htates_reason}"
        )
        render_htates_thermogis_context_expander()

    run_both = st.button(
        "Run both sensitivity analyses",
        type="primary",
        disabled=disabled,
        help="Explicitly runs economic and technical sensitivity analyses.",
    )
    if run_both and area_code:
        run_sensitivity_from_app(
            area_code,
            area_type,
            "all",
            "both sensitivity analyses",
            selected_pv_profile_year,
            selected_pv_profile_label,
        )

    econ_tab, tech_tab = st.tabs(["Economic sensitivity", "Technical sensitivity"])
    with econ_tab:
        st.caption("Cost parameters vary one at a time; base-case sizing and dispatch stay fixed.")
        if st.button(
            "Run economic sensitivity",
            disabled=disabled,
            key="run-economic-sensitivity",
        ) and area_code:
            run_sensitivity_from_app(
                area_code,
                area_type,
                "economic-sensitivity",
                "economic sensitivity",
                selected_pv_profile_year,
                selected_pv_profile_label,
            )
        render_economic_sensitivity_spiders(results_dir)
        with st.expander("Economic sensitivity tables"):
            show_sensitivity_tables(results_dir, "economic")
        with st.expander("Download economic sensitivity outputs"):
            show_sensitivity_downloads(results_dir, "economic")

    with tech_tab:
        st.caption("Technical scenarios rerun sizing, dispatch, costs and LCER.")
        general_col, specific_col = st.columns(2)
        with general_col:
            st.markdown("**General target and PV sensitivities**")
            st.caption("Runs exceedance reference percentile and PV generation multiplier scenarios.")
            if st.button(
                "Run general technical sensitivity",
                disabled=disabled,
                key="run-technical-general-sensitivity",
            ) and area_code:
                run_sensitivity_from_app(
                    area_code,
                    area_type,
                    "technical-sensitivity-general",
                    "general technical sensitivity",
                    selected_pv_profile_year,
                    selected_pv_profile_label,
                )
        with specific_col:
            st.markdown("**Technology-specific sensitivities**")
            st.caption("Runs home-battery availability, community-battery modularity and HT-ATES COP scenarios.")
            if st.button(
                "Run technology-specific sensitivity",
                disabled=disabled,
                key="run-technical-specific-sensitivity",
            ) and area_code:
                run_sensitivity_from_app(
                    area_code,
                    area_type,
                    "technical-sensitivity-technology-specific",
                    "technology-specific technical sensitivity",
                    selected_pv_profile_year,
                    selected_pv_profile_label,
                )

        st.markdown("#### General target and PV results")
        render_technical_general_sensitivity(results_dir)
        with st.expander("General sensitivity tables"):
            show_sensitivity_tables(results_dir, "technical_general")
        with st.expander("Download general sensitivity outputs"):
            show_sensitivity_downloads(results_dir, "technical_general")

        st.markdown("#### Technology-specific results")
        render_technical_specific_sensitivity(results_dir)
        with st.expander("Technology-specific sensitivity tables"):
            show_sensitivity_tables(results_dir, "technical_specific")
        with st.expander("Download technology-specific sensitivity outputs"):
            show_sensitivity_downloads(results_dir, "technical_specific")


def main() -> None:
    st.set_page_config(
        page_title="Guidehouse Grid Exceedance Relief Model",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .app-hero {
            padding: 1.1rem 1.25rem 1.2rem 1.25rem;
            margin: 0.15rem 0 1.0rem 0;
            border: 1px solid rgba(145, 150, 160, 0.28);
            border-radius: 0.8rem;
            background:
                linear-gradient(135deg, rgba(205, 58, 58, 0.14), rgba(120, 125, 135, 0.08)),
                rgba(120, 125, 135, 0.05);
        }
        .app-hero h1 {
            margin: 0.15rem 0 0.35rem 0;
            font-size: 2.35rem;
            line-height: 1.08;
        }
        .app-hero p {
            margin: 0;
            max-width: 58rem;
            color: var(--text-color);
            opacity: 0.78;
            font-size: 1.02rem;
        }
        .app-eyebrow {
            color: #ff4b4b;
            font-weight: 700;
            letter-spacing: 0.035em;
            text-transform: uppercase;
            font-size: 0.78rem;
        }
        .summary-card {
            padding: 0.8rem 0.95rem 0.35rem 0.95rem;
            margin: 0.2rem 0 1.0rem 0;
            border: 1px solid rgba(145, 150, 160, 0.25);
            border-radius: 0.7rem;
            background: rgba(120, 125, 135, 0.06);
        }
        .insight-box {
            padding: 0.65rem 0.85rem;
            margin: 0.45rem 0 0.65rem 0;
            border-left: 3px solid rgba(255, 75, 75, 0.75);
            border-radius: 0.45rem;
            background: rgba(120, 125, 135, 0.075);
        }
        .insight-box strong {
            color: var(--text-color);
        }
        .area-overview [data-testid="stMetric"] {
            padding: 0.15rem 0 0.35rem 0;
        }
        .area-overview [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
        }
        .area-overview [data-testid="stMetricValue"] {
            font-size: 1.85rem;
            line-height: 1.15;
        }
        .area-overview [data-testid="stImage"] img {
            border-radius: 0.35rem;
        }
        .cost-analysis-table-wrap {
            width: 100%;
            overflow-x: auto;
            margin: 0.25rem 0 1.05rem 0;
        }
        .cost-analysis-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
        }
        .cost-analysis-table th {
            text-align: left;
            color: var(--text-color);
            background: rgba(120, 125, 135, 0.14);
            border-bottom: 1px solid rgba(145, 150, 160, 0.35);
            padding: 0.48rem 0.55rem;
            font-weight: 650;
        }
        .cost-analysis-table td {
            border-bottom: 1px solid rgba(145, 150, 160, 0.18);
            padding: 0.45rem 0.55rem;
            vertical-align: middle;
        }
        .cost-analysis-table tbody tr:last-child td {
            border-bottom: 1px solid rgba(145, 150, 160, 0.35);
        }
        .calculated-cost-breakdown tbody tr.cost-section-start td {
            border-top: 3px double rgba(180, 185, 195, 0.72);
        }
        .calculated-cost-breakdown tbody tr.cost-annualized td:first-child,
        .calculated-cost-breakdown tbody tr.cost-annualized td:nth-child(2) {
            font-weight: 700;
        }
        .calculated-cost-breakdown tbody tr.cost-opex-total td:first-child,
        .calculated-cost-breakdown tbody tr.cost-opex-total td:nth-child(2),
        .calculated-cost-breakdown tbody tr.cost-opex-total td:nth-child(3) {
            font-weight: 700;
        }
        .calculated-cost-breakdown tbody tr.cost-grand-total td {
            font-weight: 800;
            background: rgba(120, 125, 135, 0.16);
            border-top: 3px double rgba(220, 225, 235, 0.9);
            border-bottom: 2px solid rgba(220, 225, 235, 0.75);
        }
        .calculated-cost-breakdown tbody tr.cost-grand-total td:nth-child(3) {
            color: var(--text-color);
        }
        .cost-analysis-table td:nth-child(3) {
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        .math-symbol {
            font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif;
            font-size: 1.02rem;
            font-style: italic;
            white-space: nowrap;
            letter-spacing: 0.01em;
        }
        .math-symbol sub {
            font-size: 0.66em;
            line-height: 0;
            vertical-align: -0.35em;
            margin-left: 0.02em;
        }
        .math-symbol .math-dot {
            padding: 0 0.22em;
            font-style: normal;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_landing_header()

    with section_container():
        st.header("1. Input")
        col_code, col_options = st.columns([1.35, 1.0])
        with col_code:
            area_options = area_selection_options()
            default_code = "BU19631000"
            default_matches = area_options.index[area_options["code"] == default_code].tolist()
            selected_area_label = st.selectbox(
                "Search buurt or wijk",
                options=area_options["label"].tolist(),
                index=default_matches[0] if default_matches else 0,
                help=(
                    "Start typing a place name or CBS code. For example, typing "
                    "'Strij' shows Strijen buurten and Wijk Strijen."
                ),
            )
            raw_code = str(area_options.loc[area_options["label"] == selected_area_label, "code"].iloc[0])
        with col_options:
            pv_profile_options = [pv_profile_option_label(None)] + [
                pv_profile_option_label(year) for year in range(2005, 2021)
            ]
            selected_pv_profile_label = st.selectbox(
                "PVGIS weather profile",
                options=pv_profile_options,
                index=0,
                help=(
                    "Use the 2005-2020 PVGIS average, or select one historical "
                    "weather year for sunny/dull-year exploration. KNMI monthly "
                    "and seasonal climate overviews can help interpret whether a "
                    "selected year was relatively sunny or closer to average: "
                    "https://www.knmi.nl/nederland-nu/klimatologie/maand-en-seizoensoverzichten"
                ),
            )
            selected_pv_profile_year = pv_profile_year_from_label(selected_pv_profile_label)
            with st.expander("PVGIS year guidance", expanded=False):
                st.markdown(
                    """
                    Use the average profile for the standard base case. For sensitivity
                    checks, single-year profiles can represent different solar-weather
                    conditions.
                    """
                )
                sun_years = pd.DataFrame(
                    [
                        {"Year": 2020, "Sun hours": 2026, "Model label": "Very sunny"},
                        {"Year": 2019, "Sun hours": 1964, "Model label": "Very sunny"},
                        {"Year": 2018, "Sun hours": 2090, "Model label": "Very sunny"},
                        {"Year": 2017, "Sun hours": 1763, "Model label": "Average"},
                        {"Year": 2016, "Sun hours": 1881, "Model label": "Sunny"},
                        {"Year": 2015, "Sun hours": 1894, "Model label": "Sunny"},
                        {"Year": 2014, "Sun hours": 1844, "Model label": "Sunny"},
                        {"Year": 2013, "Sun hours": 1710, "Model label": "Low sun"},
                        {"Year": 2012, "Sun hours": 1730, "Model label": "Low sun"},
                        {"Year": 2011, "Sun hours": 1836, "Model label": "Sunny"},
                        {"Year": 2010, "Sun hours": 1772, "Model label": "Average"},
                        {"Year": 2009, "Sun hours": 1888, "Model label": "Sunny"},
                        {"Year": 2008, "Sun hours": 1794, "Model label": "Average"},
                        {"Year": 2007, "Sun hours": 1728, "Model label": "Low sun"},
                        {"Year": 2006, "Sun hours": 1782, "Model label": "Average"},
                        {"Year": 2005, "Sun hours": 1820, "Model label": "Average"},
                    ]
                )
                st.dataframe(
                    sun_years.style.format({"Sun hours": "{:,.0f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Sun-hour labels are indicative categories for selecting PVGIS single-year profiles. "
                    "Source: KNMI monthly and seasonal climate overviews: "
                    "https://www.knmi.nl/nederland-nu/klimatologie/maand-en-seizoensoverzichten"
                )
            with_plots = st.checkbox(
                "Generate figures",
                value=True,
                help="Turn this off for faster testing. Existing figures remain available below.",
            )

        area_code, area_type, error = validate_area_code(raw_code)
        if error:
            st.error(error)
        elif area_type:
            st.info(f"Selected area type: {area_type}")

        selected_mode = "base"
        selected_output_dir = (
            cached_scenario_output_dir(area_code, selected_mode, selected_pv_profile_year)
            if area_code
            else OUTPUT_DIR
        )
        selected_results_dir = selected_output_dir / "results" if area_code else DEFAULT_RESULTS_DIR
        selected_figures_dir = selected_output_dir / "figures" if area_code else DEFAULT_FIGURES_DIR
        legacy_summary = read_json_if_exists(DEFAULT_RESULTS_DIR / "run_summary.json")
        legacy_matches_area = (
            area_code is not None
            and selected_pv_profile_year is None
            and not (selected_results_dir / "technology_results.csv").exists()
            and str(legacy_summary.get("area_code", "")).upper() == area_code
        )
        if legacy_matches_area:
            selected_results_dir = DEFAULT_RESULTS_DIR
            selected_figures_dir = DEFAULT_FIGURES_DIR

        if area_code is not None:
            if has_cached_results(area_code, selected_mode, selected_pv_profile_year):
                st.success(
                    f"Cached outputs found for this area, mode and {selected_pv_profile_label}. "
                    "The tables and figures below are loaded from disk."
                )
            elif legacy_matches_area:
                st.info(
                    "Showing matching legacy outputs from outputs/results. "
                    "Press a refresh button to save this area into the new scenario cache."
                )
            elif any(
                (output_dir / "results" / "technology_results.csv").exists()
                for output_dir in scenario_output_dirs(area_code, selected_pv_profile_year)
            ):
                st.info(
                    f"Base-case cached outputs exist for this area and {selected_pv_profile_label}. "
                    "Use the Sensitivity analysis section below to run economic or technical sensitivity separately."
                )
            else:
                st.warning(
                    "No cached model outputs found for this area yet. "
                    "Run the model once to create them."
                )

        run_base_clicked = st.button(
            "Run / refresh base case",
            type="primary",
            disabled=error is not None,
            help="Runs only the base-case model and saves it to this area's scenario folder.",
        )

    run_clicked = run_base_clicked
    run_mode_selected = "base"

    if run_clicked and area_code is not None:
        st.header("Run status")
        mode = run_mode_selected
        mode_name = "full analysis" if mode == "all" else "base case"
        status = st.status("Running pipeline...", expanded=True)
        progress_bar = st.progress(0)
        progress_text = st.empty()

        def update_base_progress(completed: int, total: int, message: str) -> None:
            if total <= 0:
                fraction = 0.0
            else:
                fraction = max(0.0, min(1.0, float(completed) / float(total)))
            progress_bar.progress(fraction)
            progress_text.caption(f"{fraction * 100:,.0f}% - {message}")

        update_base_progress(0, 1, f"Starting {mode_name}")
        try:
            with st.spinner("This may take several minutes. Cached results will load quickly next time."):
                summary, log = run_pipeline_from_app(
                    area_code,
                    mode,
                    with_plots,
                    selected_pv_profile_year,
                    progress_callback=update_base_progress,
                )
            st.session_state["last_area_code"] = area_code
            st.session_state["last_area_type"] = area_type
            st.session_state["last_pv_profile_year"] = selected_pv_profile_year
            st.session_state["last_mode"] = mode
            st.session_state["last_run_summary"] = summary
            st.session_state["last_log"] = log
            selected_output_dir = scenario_output_dir(area_code, selected_pv_profile_year)
            selected_results_dir = selected_output_dir / "results"
            selected_figures_dir = selected_output_dir / "figures"
            status.update(label="Model run completed", state="complete", expanded=False)
            progress_bar.progress(1.0)
            progress_text.caption(f"100% - Finished {mode_name}")
            st.success(
                f"Finished {mode_name} for {area_code} using {selected_pv_profile_label}. "
                f"Outputs saved to {scenario_output_dir(area_code, selected_pv_profile_year)}."
            )
        except Exception as exc:
            status.update(label="Model run failed", state="error", expanded=True)
            progress_text.caption(f"Stopped while running {mode_name}.")
            st.error(str(exc))
            st.info(
                "If this area has no usable HT-ATES capacity, the pipeline should report "
                "HT-ATES as infeasible. Other failures usually mean an input file is missing "
                "or the Python environment is not activated."
            )
            if "last_log" in st.session_state:
                with st.expander("Previous run log"):
                    st.code(st.session_state["last_log"])
            return

    current_area_code = area_code or ""
    current_mode = (
        st.session_state.get("last_mode")
        if st.session_state.get("last_area_code") == current_area_code
        and st.session_state.get("last_pv_profile_year") == selected_pv_profile_year
        else selected_mode
    )
    current_mode = current_mode or selected_mode
    current_results_dir = selected_results_dir
    current_figures_dir = selected_figures_dir

    run_summary = read_json_if_exists(current_results_dir / "run_summary.json")
    if (
        "last_run_summary" in st.session_state
        and st.session_state.get("last_area_code") == current_area_code
        and st.session_state.get("last_pv_profile_year") == selected_pv_profile_year
    ):
        run_summary = st.session_state["last_run_summary"] or run_summary

    baseline_df = read_csv_if_exists(current_results_dir / "baseline_exceedance.csv")
    baseline_profile_df = read_csv_if_exists(current_results_dir / "baseline_exceedance_profile.csv")
    technology_df = read_csv_if_exists(current_results_dir / "technology_results.csv")

    if run_summary or baseline_df is not None or technology_df is not None:
        render_run_summary_card(
            run_summary,
            baseline_df,
            technology_df,
            str(current_area_code or "").upper(),
            selected_pv_profile_label,
        )

    with section_container():
        st.header("2. Base results")
        if run_summary or baseline_df is not None or technology_df is not None:
            district = run_summary.get("district", {}) if isinstance(run_summary, dict) else {}
            displayed_code = run_summary.get("area_code", current_area_code)
            displayed_name = district.get("district_name", "selected area") if isinstance(district, dict) else "selected area"
            dwelling_count = get_dwelling_count(run_summary, technology_df)
            household_count = get_household_count(run_summary, technology_df)

            show_area_overview_card(
                str(displayed_code or ""),
                infer_area_type(displayed_code),
                displayed_name,
                dwelling_count,
                household_count,
                current_figures_dir,
            )
            render_htates_feasibility_card(
                str(displayed_code or current_area_code).upper(),
                current_results_dir,
            )

            if baseline_df is not None and not baseline_df.empty:
                render_baseline_exceedance_summary(
                    baseline_df.iloc[0],
                    baseline_profile_df,
                    str(displayed_code or current_area_code).upper(),
                )
            else:
                st.warning("Baseline exceedance output not found.")
        else:
            st.info("Run the model to create and display results.")

    with section_container():
        st.header("3. Model figures")
        show_figures(str(current_area_code or "").upper(), current_figures_dir, current_results_dir)

    with section_container():
        render_cost_analysis(current_results_dir, technology_df)

    with section_container():
        render_sensitivity_analysis(
            str(current_area_code or "").upper(),
            area_type,
            current_results_dir,
            current_figures_dir,
            selected_pv_profile_year,
            selected_pv_profile_label,
            disabled=error is not None,
        )

    with section_container():
        st.header("6. Downloads")
        show_downloads(current_results_dir)

    if "last_log" in st.session_state:
        with st.expander("Run log"):
            st.code(st.session_state["last_log"])


if __name__ == "__main__":
    main()
