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


def safe_folder_name(value: str) -> str:
    """Return a Windows-safe, readable folder name."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    safe = re.sub(r"_+", "_", safe).strip("._-")
    return safe or "selected_area"


def scenario_folder_name(area_code: str) -> str:
    """Return the preferred readable cache folder name for an area."""
    code = str(area_code or "").upper()
    if not code:
        return "selected_area"
    name = area_display_name(code)
    label = f"{name}_{code}" if name and name != code else code
    return safe_folder_name(label)


def scenario_output_dir(area_code: str) -> Path:
    """Return the cache folder for one selected BU/WK scenario."""
    return SCENARIOS_DIR / scenario_folder_name(area_code)


def legacy_scenario_output_dir(area_code: str) -> Path:
    """Return the original code-only cache folder used by older app versions."""
    return SCENARIOS_DIR / str(area_code or "").upper()


def scenario_output_dirs(area_code: str) -> list[Path]:
    """Return preferred and legacy cache folders, without duplicates."""
    preferred = scenario_output_dir(area_code)
    legacy = legacy_scenario_output_dir(area_code)
    return [preferred] if preferred == legacy else [preferred, legacy]


def scenario_results_dir(area_code: str) -> Path:
    return scenario_output_dir(area_code) / "results"


def scenario_figures_dir(area_code: str) -> Path:
    return scenario_output_dir(area_code) / "figures"


def cached_result_files(area_code: str, mode: str, output_dir: Path | None = None) -> list[Path]:
    results_dir = (output_dir or scenario_output_dir(area_code)) / "results"
    names = list(BASE_RESULT_FILES)
    if mode == "all":
        names.extend(FULL_ANALYSIS_RESULT_FILES)
    return [results_dir / name for name in names]


def has_cached_results(area_code: str, mode: str) -> bool:
    """Check whether the selected area already has saved outputs for this mode."""
    return any(
        all(path.exists() for path in cached_result_files(area_code, mode, output_dir))
        for output_dir in scenario_output_dirs(area_code)
    )


def cached_scenario_output_dir(area_code: str, mode: str) -> Path:
    """Return the folder to display: cached preferred/legacy folder, else preferred."""
    for output_dir in scenario_output_dirs(area_code):
        if all(path.exists() for path in cached_result_files(area_code, mode, output_dir)):
            return output_dir
    for output_dir in scenario_output_dirs(area_code):
        if (output_dir / "results" / "technology_results.csv").exists():
            return output_dir
    return scenario_output_dir(area_code)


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
def make_interactive_area_map(area_code: str, area_name: str):
    """Create a zoomable Netherlands map with the selected CBS area highlighted."""
    import plotly.graph_objects as go
    import geopandas as gpd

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
        showlegend=False,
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
            try:
                st.plotly_chart(
                    make_interactive_area_map(area_code, area_name),
                    use_container_width=True,
                    theme="streamlit",
                    config={"scrollZoom": True},
                )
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
            else:
                depth_map_file = ensure_htates_depth_map(area_code, figures_dir)
                if depth_map_file is not None and depth_map_file.exists():
                    st.image(
                        str(depth_map_file),
                        caption="HT-ATES viable cells and depth",
                        use_container_width=True,
                    )
                else:
                    st.info(
                        "No HT-ATES depth map is available for this area. "
                        "This can happen when no viable ThermoGIS cells are found nearby."
                    )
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
        return "n/a"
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


def _render_cost_table(df: pd.DataFrame, symbol_col: str = "Symbol") -> None:
    """Render a compact HTML table so mathematical symbols can use real subscripts."""
    if df is None or df.empty:
        st.warning("No table data available.")
        return
    display = df.copy()
    if symbol_col in display.columns:
        display[symbol_col] = display[symbol_col].map(_symbol_html)
    html = display.to_html(
        escape=False,
        index=False,
        classes="cost-analysis-table",
        border=0,
    )
    st.markdown(f'<div class="cost-analysis-table-wrap">{html}</div>', unsafe_allow_html=True)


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
        size_rows = [
            _cost_row("HT-ATES doublets", "N_d", row.get("required_units"), "doublets", 0),
            _cost_row("Well depth", "d", row.get("well_depth_m"), "m", 1),
            _cost_row("Installed thermal power", "P_th", row.get("installed_capacity_MW"), "MWth", 2),
            _cost_row("Annual thermal energy moved", "E_moved,th", row.get("annual_thermal_energy_moved_MWh"), "MWhth/year", 1),
            _cost_row("Annual pump electricity", "E_pump,ann", row.get("annual_pump_electricity_MWh"), "MWhe/year", 1),
        ]
        assumption_rows = [
            _cost_row("WACC", "r", row.get("wacc"), "-", 3),
            _cost_row("Lifetime", "n", row.get("lifetime_years"), "years", 0),
            _cost_row("Capital recovery factor", "CRF", row.get("crf"), "-", 3),
            _cost_row("Base CAPEX", "CAPEX_base", row.get("capex_base_eur"), "EUR", 0),
            _cost_row("Variable CAPEX", "c_var", row.get("capex_variable_eur"), "EUR", 0),
            _cost_row("Contingency", "CAPEX_cont", row.get("capex_contingency_eur"), "EUR", 0),
            _cost_row("Electricity price", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
            _cost_row("Thermal-to-pump electricity ratio", "R_pump", row.get("thermal_to_pump_electricity_ratio_MWhth_per_MWhe"), "MWhth/MWhe", 1),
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
        size_rows = [
            _cost_row("Base units", "N_base", row.get("n_base_units"), "units", 0),
            _cost_row("Modules", "N_mod", row.get("n_modules"), "modules", 0),
            _cost_row("Installed power", "P_bat", row.get("installed_capacity_MW"), "MW", 3),
            _cost_row("Base energy capacity", "E_base", row.get("base_energy_MWh"), "MWh/unit", 1),
            _cost_row("Module energy capacity", "E_mod", row.get("module_energy_MWh"), "MWh/module", 1),
        ]
        assumption_rows = [
            _cost_row("WACC", "r", row.get("wacc"), "-", 3),
            _cost_row("Lifetime", "n", row.get("lifetime_years"), "years", 0),
            _cost_row("Capital recovery factor", "CRF", row.get("crf"), "-", 3),
            _cost_row("Module CAPEX", "CAPEX_mod", row.get("module_capex_eur"), "EUR/module", 0),
            _cost_row("Module fixed OPEX", "OPEX_mod", row.get("module_opex_eur_per_year"), "EUR/module/year", 0),
            _cost_row("Grid connection cost", "CAPEX_grid", row.get("grid_connection_cost_per_base_eur"), "EUR/base unit", 0),
            _cost_row("Modular premium", "f_prem", row.get("modular_integration_premium"), "-", 2),
            _cost_row("Electricity price", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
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
        size_rows = [
            _cost_row("Number of batteries", "N_bat", row.get("n_units"), "batteries", 0),
            _cost_row("Aggregator-available share", "f_avail", aggregator_share, "-", 2),
            _cost_row("Required size basis", "basis", row.get("sizing_basis"), "-", 0),
        ]
        assumption_rows = [
            _cost_row("WACC", "r", row.get("wacc"), "-", 3),
            _cost_row("Lifetime", "n", row.get("lifetime_years"), "years", 0),
            _cost_row("Capital recovery factor", "CRF", row.get("crf"), "-", 3),
            _cost_row("Battery CAPEX", "CAPEX_unit", row.get("battery_capex_per_unit_eur"), "EUR/battery", 0),
            _cost_row("Installation cost", "CAPEX_inst", row.get("installation_cost_per_unit_eur"), "EUR/battery", 0),
            _cost_row("Fixed OPEX", "OPEX_fix,unit", row.get("fixed_opex_per_unit_eur_per_year"), "EUR/battery/year", 0),
            _cost_row("Aggregator control cost", "OPEX_agg,unit", row.get("aggregator_control_cost_per_unit_eur_per_year"), "EUR/battery/year", 0),
            _cost_row("Electricity price", "p_el", row.get("electricity_price_eur_per_MWh"), "EUR/MWh", 0),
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
        "terms": terms,
        "metrics": metrics,
        "size": pd.DataFrame(size_rows),
        "assumptions": pd.DataFrame(assumption_rows),
        "costs": pd.DataFrame(cost_rows),
    }


def economic_ranking_table(technology_results: pd.DataFrame) -> pd.DataFrame:
    """Return report-style economic KPI ranking table."""
    columns = {
        "technology": "Technology",
        "lcer_eur_per_mwh": "LCER [EUR/MWh]",
        "total_annualized_cost_eur_per_year": "Total annualized cost [EUR/year]",
        "total_exceedance_relief_mwh_per_year": "Annual exceedance relieved [MWh/year]",
        "annualized_cost_per_dwelling_eur_per_year": "Cost per dwelling [EUR/dwelling/year]",
        "capex_share_percent": "CAPEX share [%]",
        "opex_share_percent": "OPEX share [%]",
        "rank_by_lcer": "Rank",
    }
    existing = [col for col in columns if col in technology_results.columns]
    out = technology_results[existing].copy().rename(columns=columns)
    return out.sort_values("Rank").reset_index(drop=True)


def render_cost_analysis(results_dir: Path, technology_results: pd.DataFrame | None) -> None:
    """Render cost-breakdown and economic ranking tables."""
    st.header("5. Cost analysis")
    breakdown_tab, ranking_tab = st.tabs(["Technology cost breakdown", "Economic ranking KPIs"])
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
            terms_df = pd.DataFrame(
                [{"Symbol": symbol, "Meaning": meaning} for symbol, meaning in sections["terms"].items()]
            )
            _render_cost_table(terms_df)

        st.markdown("**Technology size**")
        _render_cost_table(sections["size"])

        table_cols = st.columns(2, gap="large")
        with table_cols[0]:
            st.markdown("**Cost assumptions**")
            _render_cost_table(sections["assumptions"])
        with table_cols[1]:
            st.markdown("**Calculated cost breakdown**")
            _render_cost_table(sections["costs"])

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
    st.markdown(
        """
        <style>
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
    selected_output_dir = cached_scenario_output_dir(area_code, selected_mode) if area_code else OUTPUT_DIR
    selected_results_dir = selected_output_dir / "results" if area_code else DEFAULT_RESULTS_DIR
    selected_figures_dir = selected_output_dir / "figures" if area_code else DEFAULT_FIGURES_DIR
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
        elif any(
            (output_dir / "results" / "technology_results.csv").exists()
            for output_dir in scenario_output_dirs(area_code)
        ):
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
            selected_output_dir = scenario_output_dir(area_code)
            selected_results_dir = selected_output_dir / "results"
            selected_figures_dir = selected_output_dir / "figures"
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
    baseline_profile_df = read_csv_if_exists(current_results_dir / "baseline_exceedance_profile.csv")
    technology_df = read_csv_if_exists(current_results_dir / "technology_results.csv")

    st.header("3. Base results")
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

        if baseline_df is not None and not baseline_df.empty:
            render_baseline_exceedance_summary(
                baseline_df.iloc[0],
                baseline_profile_df,
                str(displayed_code or current_area_code).upper(),
            )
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

    st.header("4. Model figures")
    show_figures(str(current_area_code or "").upper(), current_figures_dir, current_results_dir)

    render_cost_analysis(current_results_dir, technology_df)

    st.header("6. Downloads")
    show_downloads(current_mode, current_results_dir)

    if "last_log" in st.session_state:
        with st.expander("Run log"):
            st.code(st.session_state["last_log"])


if __name__ == "__main__":
    main()
