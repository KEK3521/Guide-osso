from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
os.environ.setdefault("MPLBACKEND", "Agg")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_mode  # noqa: E402
from config import (  # noqa: E402
    HTATES_BUFFER_M,
    KWB_MODEL_INPUTS_CSV,
    KWB_MODEL_INPUTS_GPKG,
    MAP_CONTEXT_BUFFER_METERS,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_RESULTS_DIR = OUTPUT_DIR / "results"
DEFAULT_FIGURES_DIR = OUTPUT_DIR / "figures"
SCENARIOS_DIR = OUTPUT_DIR / "scenarios"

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
]


def scenario_output_dir(area_code: str) -> Path:
    """Return the cache folder for one selected BU/WK scenario."""
    return SCENARIOS_DIR / area_code.upper()


def scenario_results_dir(area_code: str) -> Path:
    return scenario_output_dir(area_code) / "results"


def scenario_figures_dir(area_code: str) -> Path:
    return scenario_output_dir(area_code) / "figures"


def cached_result_files(area_code: str, mode: str) -> list[Path]:
    results_dir = scenario_results_dir(area_code)
    names = list(BASE_RESULT_FILES)
    if mode == "all":
        names.extend(FULL_ANALYSIS_RESULT_FILES)
    return [results_dir / name for name in names]


def has_cached_results(area_code: str, mode: str) -> bool:
    """Check whether the selected area already has saved outputs for this mode."""
    return all(path.exists() for path in cached_result_files(area_code, mode))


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


def format_number(value: Any, digits: int = 1, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if pd.isna(number):
        return "n/a"
    return f"{number:,.{digits}f}{suffix}"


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
    )
    cols[1].metric(
        "Export reference limit",
        format_number(baseline.get("export_limit_MW"), 3, " MW"),
    )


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


@st.cache_data(show_spinner=False)
def load_dwelling_stats(area_code: str) -> pd.DataFrame:
    """Load dwelling totals and dwelling-archetype counts for the selected BU/WK."""
    kwb = pd.read_csv(KWB_MODEL_INPUTS_CSV)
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
        "Households": "a_hh",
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


def _save_dwelling_bar_chart(
    stats: pd.DataFrame,
    area_code: str,
    figures_dir: Path,
) -> Path | None:
    archetypes = stats[
        stats["Statistic"].isin(
            [
                "Apartments",
                "Terraced houses",
                "Corner houses",
                "Semi-detached houses",
                "Detached houses",
            ]
        )
    ].copy()
    if archetypes.empty:
        return None

    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / f"selected_area_dwelling_archetypes_{area_code}.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(archetypes["Statistic"], archetypes["Value"], color="#4C78A8")
    ax.set_title(f"Dwelling archetypes - {area_code}")
    ax.set_ylabel("Number of dwellings")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return fig_path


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

    municipality = selected["gm_naam"].iloc[0] if "gm_naam" in selected.columns else None
    if municipality and "gm_naam" in gdf.columns:
        context = gdf[gdf["gm_naam"] == municipality].copy()
    else:
        context = gdf[gdf.intersects(selected.unary_union.buffer(MAP_CONTEXT_BUFFER_METERS))].copy()

    selected_geom = selected.dissolve()
    district_name = (
        selected["regio"].iloc[0]
        if code.startswith("BU") and "regio" in selected.columns
        else f"Wijk {code}"
    )

    output_figures_dir = Path(figures_dir)
    output_figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_figures_dir / f"selected_area_map_{code}.png"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    context.plot(ax=ax, color="#EEF1F4", edgecolor="#C7D0D8", linewidth=0.7)
    selected.plot(ax=ax, color="#2F6EA6", edgecolor="#102A43", linewidth=1.1)
    selected_geom.boundary.plot(ax=ax, color="#102A43", linewidth=2.0)
    ax.set_title(f"Selected area: {district_name} ({code})", fontsize=14, fontweight="bold")
    ax.set_axis_off()
    minx, miny, maxx, maxy = context.total_bounds
    pad_x = max((maxx - minx) * 0.05, 1)
    pad_y = max((maxy - miny) * 0.05, 1)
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
    import matplotlib.pyplot as plt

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
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    viable.plot(
        ax=ax,
        column="depth",
        cmap="viridis_r",
        legend=True,
        markersize=38,
        alpha=0.85,
        legend_kwds={"label": "Well depth [m]"},
    )
    buffered.boundary.plot(ax=ax, color="#888888", linestyle="--", linewidth=1.0)
    selected.dissolve().boundary.plot(ax=ax, color="#0B1F33", linewidth=2.0)
    ax.set_title(f"HT-ATES viable cells and depth - {code}", fontsize=13, fontweight="bold")
    ax.set_xlabel("RD X [m]")
    ax.set_ylabel("RD Y [m]")
    ax.grid(alpha=0.2)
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


def show_dataframe(df: pd.DataFrame, use_container_width: bool = True) -> None:
    numeric_formats = {
        col: "{:,.1f}"
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    }
    st.dataframe(
        df.style.format(numeric_formats),
        use_container_width=use_container_width,
        hide_index=True,
    )


def figure_groups(area_code: str, figures_dir: Path) -> dict[str, list[Path]]:
    files = sorted(figures_dir.glob("*.png"), key=lambda path: path.name)
    selected = []
    generic_prefixes = (
        "home_battery_5kwh",
        "community_battery_modular",
        "community_battery_800kwh",
        "htates_dispatch",
    )
    for path in files:
        name = path.name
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


def show_figures(area_code: str, figures_dir: Path) -> None:
    groups = figure_groups(area_code, figures_dir)
    if not any(groups.values()):
        st.info("No figures found yet. Run the model with plots enabled to generate figures.")
        return

    tabs = st.tabs([name for name, paths in groups.items() if paths])
    for tab, (name, paths) in zip(tabs, [(n, p) for n, p in groups.items() if p]):
        with tab:
            for path in paths:
                st.image(str(path), caption=path.name, use_container_width=True)


def show_area_maps_and_dwelling_stats(area_code: str, figures_dir: Path) -> None:
    """Show selected-area maps and dwelling statistics for the current BU/WK code."""
    code = str(area_code or "").upper()
    if not code:
        st.info("Enter a CBS buurt or wijk code to show area maps and dwelling statistics.")
        return

    st.subheader("Housing statistics")
    try:
        stats = load_dwelling_stats(code)
        totals = stats.set_index("Statistic")["Value"].to_dict()
        cols = st.columns(2)
        cols[0].metric("Total dwellings", format_number(totals.get("Total dwellings"), 0))
        cols[1].metric("Households", format_number(totals.get("Households"), 0))
        show_dataframe(stats)

        chart_path = _save_dwelling_bar_chart(stats, code, figures_dir)
        if chart_path is not None:
            st.image(str(chart_path), caption=chart_path.name, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load dwelling statistics: {exc}")

    st.subheader("Maps")
    area_map_file = figures_dir / f"selected_area_map_{code}.png"
    depth_map_file = figures_dir / f"selected_area_htates_depth_map_{code}.png"
    map_cols = st.columns(2)
    with map_cols[0]:
        if area_map_file.exists():
            st.image(str(area_map_file), caption=area_map_file.name, use_container_width=True)
        else:
            st.info("Selected-area map is not cached yet.")
    with map_cols[1]:
        if depth_map_file.exists():
            st.image(str(depth_map_file), caption=depth_map_file.name, use_container_width=True)
        else:
            st.info("HT-ATES depth map is not cached yet.")

    if st.button(
        "Generate / refresh area maps",
        key=f"generate-maps-{code}",
        help="Creates the selected-area map and HT-ATES depth map. This may take a moment.",
    ):
        try:
            with st.spinner("Creating selected-area map..."):
                area_map_path = build_selected_area_map(code, str(figures_dir))
            st.image(area_map_path, caption=Path(area_map_path).name, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not create selected-area map: {exc}")

        try:
            with st.spinner("Creating HT-ATES depth map for viable cells..."):
                depth_map_path = build_htates_depth_map(code, str(figures_dir))
            if depth_map_path is None:
                st.info("No viable HT-ATES cells were found near this selected area.")
            else:
                st.image(depth_map_path, caption=Path(depth_map_path).name, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not create HT-ATES depth map: {exc}")


def download_button_for_file(path: Path) -> None:
    if not path.exists() or path.is_dir():
        return
    st.download_button(
        label=f"Download {path.name}",
        data=path.read_bytes(),
        file_name=path.name,
        mime="text/csv" if path.suffix.lower() == ".csv" else "application/octet-stream",
        key=f"download-{path.name}",
    )


def show_downloads(mode: str, results_dir: Path) -> None:
    wanted = [
        results_dir / "base_case_summary.csv",
        results_dir / "technology_results.csv",
        results_dir / "baseline_exceedance.csv",
        results_dir / "run_summary.json",
    ]
    if mode == "all":
        wanted.extend(
            [
                results_dir / "economic_sensitivity_results.csv",
                results_dir / "economic_sensitivity_summary.csv",
                results_dir / "technical_sensitivity_results.csv",
                results_dir / "technical_sensitivity_summary.csv",
            ]
        )
    existing = [path for path in wanted if path.exists()]
    if not existing:
        st.info("No downloadable outputs found yet.")
        return
    for path in existing:
        download_button_for_file(path)


def run_pipeline_from_app(area_code: str, mode: str, with_plots: bool) -> tuple[dict[str, Any], str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        summary = run_mode(
            mode=mode,
            output_dir=scenario_output_dir(area_code),
            no_plots=not with_plots,
            area_code=area_code,
        )
    return summary, buffer.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Guidehouse Grid Exceedance Relief Model",
        layout="wide",
    )

    st.title("Grid Exceedance Relief Model")
    st.caption("Local Streamlit interface for the Guidehouse MSc Energy Science model")
    st.write(
        "Run the existing district-level pipeline for HT-ATES, a modular community "
        "battery and aggregated home batteries. Positive net load means import; "
        "negative net load means export."
    )

    st.header("1. Input")
    col_code, col_mode, col_options = st.columns([1.2, 1.1, 1.0])
    with col_code:
        raw_code = st.text_input(
            "CBS buurt or wijk code",
            value="BU19631000",
            help="Examples: BU19631000 or WK044800",
        )
    with col_mode:
        mode_label = st.selectbox(
            "Analysis mode",
            list(MODE_LABELS),
            help="Full analysis runs base case, economic sensitivity and technical sensitivity.",
        )
    with col_options:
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

    selected_mode = MODE_LABELS[mode_label]
    selected_results_dir = scenario_results_dir(area_code) if area_code else DEFAULT_RESULTS_DIR
    selected_figures_dir = scenario_figures_dir(area_code) if area_code else DEFAULT_FIGURES_DIR
    legacy_summary = read_json_if_exists(DEFAULT_RESULTS_DIR / "run_summary.json")
    legacy_matches_area = (
        area_code is not None
        and not (selected_results_dir / "technology_results.csv").exists()
        and str(legacy_summary.get("area_code", "")).upper() == area_code
    )
    if legacy_matches_area:
        selected_results_dir = DEFAULT_RESULTS_DIR
        selected_figures_dir = DEFAULT_FIGURES_DIR

    if area_code is not None:
        if has_cached_results(area_code, selected_mode):
            st.success(
                "Cached outputs found for this area and mode. "
                "The tables and figures below are loaded from disk."
            )
        elif legacy_matches_area:
            st.info(
                "Showing matching legacy outputs from outputs/results. "
                "Press a refresh button to save this area into the new scenario cache."
            )
        elif (scenario_results_dir(area_code) / "technology_results.csv").exists():
            st.info(
                "Base-case cached outputs exist for this area. "
                "Run full analysis if you also need sensitivity outputs."
            )
        else:
            st.warning(
                "No cached model outputs found for this area yet. "
                "Run the model once to create them."
            )

    col_run_base, col_run_full = st.columns(2)
    with col_run_base:
        run_base_clicked = st.button(
            "Run / refresh base case",
            type="primary",
            disabled=error is not None,
            help="Runs only the base-case model and saves it to this area's scenario folder.",
        )
    with col_run_full:
        run_full_clicked = st.button(
            "Run / refresh full analysis",
            disabled=error is not None,
            help="Runs base case, economic sensitivity and technical sensitivity.",
        )

    run_clicked = run_base_clicked or run_full_clicked
    run_mode_selected = "all" if run_full_clicked else "base"

    if run_clicked and area_code is not None:
        st.header("2. Run status")
        mode = run_mode_selected
        mode_name = "full analysis" if mode == "all" else "base case"
        status = st.status("Running pipeline...", expanded=True)
        try:
            with st.spinner("This may take several minutes. Cached results will load quickly next time."):
                summary, log = run_pipeline_from_app(area_code, mode, with_plots)
            st.session_state["last_area_code"] = area_code
            st.session_state["last_area_type"] = area_type
            st.session_state["last_mode"] = mode
            st.session_state["last_run_summary"] = summary
            st.session_state["last_log"] = log
            status.update(label="Model run completed", state="complete", expanded=False)
            st.success(
                f"Finished {mode_name} for {area_code}. "
                f"Outputs saved to {scenario_output_dir(area_code)}."
            )
        except Exception as exc:
            status.update(label="Model run failed", state="error", expanded=True)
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
        else selected_mode
    )
    current_mode = current_mode or selected_mode
    current_results_dir = selected_results_dir
    current_figures_dir = selected_figures_dir

    run_summary = read_json_if_exists(current_results_dir / "run_summary.json")
    if (
        "last_run_summary" in st.session_state
        and st.session_state.get("last_area_code") == current_area_code
    ):
        run_summary = st.session_state["last_run_summary"] or run_summary

    baseline_df = read_csv_if_exists(current_results_dir / "baseline_exceedance.csv")
    technology_df = read_csv_if_exists(current_results_dir / "technology_results.csv")

    st.header("3. Base results")
    if run_summary or baseline_df is not None or technology_df is not None:
        district = run_summary.get("district", {}) if isinstance(run_summary, dict) else {}
        displayed_code = run_summary.get("area_code", current_area_code)
        displayed_name = district.get("district_name", "selected area") if isinstance(district, dict) else "selected area"
        dwelling_count = get_dwelling_count(run_summary, technology_df)

        cols = st.columns(4)
        cols[0].metric("Selected area", displayed_code or "n/a")
        cols[1].metric("Area type", infer_area_type(displayed_code))
        cols[2].metric("Area name", displayed_name)
        cols[3].metric(
            "Dwellings",
            f"{dwelling_count:,.0f}" if dwelling_count is not None else "n/a",
        )

        if baseline_df is not None and not baseline_df.empty:
            st.subheader("Baseline exceedance summary")
            display_metric_row(baseline_df.iloc[0])
            with st.expander("Baseline table"):
                show_dataframe(baseline_df)
        else:
            st.warning("Baseline exceedance output not found.")

        if technology_df is not None and not technology_df.empty:
            st.subheader("Technology comparison and LCER ranking")
            tidy = tidy_technology_results(technology_df)
            show_dataframe(tidy)

            infeasible = technology_df[
                (technology_df["technology"].astype(str).str.contains("HT-ATES", case=False, na=False))
                & (technology_df["total_exceedance_relief_mwh_per_year"].fillna(0) <= 0)
            ]
            htates_cost = read_csv_if_exists(current_results_dir / "htates_cost_summary.csv")
            if htates_cost is not None and "htates_feasible" in htates_cost.columns:
                if not bool(htates_cost["htates_feasible"].iloc[0]):
                    reason = htates_cost.get("htates_infeasible_reason", pd.Series([""])).iloc[0]
                    st.warning(f"HT-ATES not possible in this area. {reason}")
            elif not infeasible.empty:
                st.warning("HT-ATES did not provide grid exceedance relief in this run.")
        else:
            st.warning("Technology comparison output not found.")
    else:
        st.info("Run the model to create and display results.")

    st.header("4. Selected area maps and dwelling statistics")
    show_area_maps_and_dwelling_stats(str(current_area_code or "").upper(), current_figures_dir)

    st.header("5. Model figures")
    show_figures(str(current_area_code or "").upper(), current_figures_dir)

    st.header("6. Downloads")
    show_downloads(current_mode, current_results_dir)

    if "last_log" in st.session_state:
        with st.expander("Run log"):
            st.code(st.session_state["last_log"])


if __name__ == "__main__":
    main()
