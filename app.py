"""
app.py — Streamlit webapp for the Guide-osso peak-shaving model.

Run locally:
    streamlit run app.py

It calls src/pipeline.py::run_peak_analysis(), which reproduces notebook 05
(demand + PV + baseline grid exceedance) for whichever buurt the user types in.
No Python knowledge is required from the end user — they fill in boxes and read
the results.
"""
from __future__ import annotations

import io

import streamlit as st

from src import config
from src.pipeline import run_peak_analysis

st.set_page_config(page_title="Buurt Peak-Shaving Explorer", layout="wide")

st.title("Buurt Peak-Shaving Explorer")
st.caption(
    "Pick a neighbourhood, set the reference percentile, and view the baseline "
    "grid-load results — demand, PV, and how often the grid limits are exceeded."
)

# ── Inputs (left sidebar) ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("Inputs")
    area_code = st.text_input(
        "Buurt code",
        value=str(config.SELECTED_AREA_CODE or "BU19631000"),
        help="CBS neighbourhood code, e.g. BU19631000.",
    ).strip()
    percentile = st.slider(
        "Reference percentile",
        min_value=0.90,
        max_value=0.99,
        value=float(config.EXCEEDANCE_REFERENCE_PERCENTILE),
        step=0.01,
        help="Grid import/export limits are set at this percentile of the year.",
    )
    run = st.button("Run analysis", type="primary", use_container_width=True)
    st.divider()
    if st.button("Clear saved scenarios", use_container_width=True):
        st.session_state.pop("runs", None)

# ── Run the model when the button is clicked ──────────────────────────────────
if run:
    try:
        with st.spinner(f"Running the model for {area_code}…"):
            result = run_peak_analysis(area_code=area_code, percentile=percentile)
    except Exception as exc:  # noqa: BLE001 — surface any failure to the user
        st.error(
            f"Could not run the analysis for '{area_code}'.\n\n"
            f"Check that the buurt code is valid and the data files are present.\n\n"
            f"Details: {exc}"
        )
        st.stop()

    m = result.metrics
    pct_label = f"P{percentile * 100:g}"

    st.subheader(f"{result.area_name} — {result.municipality} ({result.area_code})")

    # headline numbers as clean cards (not terminal text)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annual demand", f"{m['annual_demand_GWh']:.2f} GWh")
    c2.metric("PV capacity", f"{m['pv_capacity_MWp']:.2f} MWp")
    c3.metric(f"Import limit ({pct_label})", f"{m['import_limit_MW']:.2f} MW")
    c4.metric(f"Export limit ({pct_label})", f"{m['export_limit_MW']:.2f} MW")

    c5, c6, c7 = st.columns(3)
    c5.metric("Hours over limit", f"{m['n_total_exceedance_hours']:.0f} h/yr")
    c6.metric("Import exceedance", f"{m['annual_import_exceedance_MWh']:.1f} MWh/yr")
    c7.metric("Export exceedance", f"{m['annual_export_exceedance_MWh']:.1f} MWh/yr")

    st.caption(f"PV profile source: {result.pv_profile_source}")

    # the chart, inline
    if result.figure is not None:
        st.pyplot(result.figure)

    # downloads
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            "Download profile (CSV)",
            result.exceedance_df.to_csv(index=False),
            file_name=f"{result.area_code}_exceedance_profile.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_b:
        if result.figure is not None:
            png = io.BytesIO()
            result.figure.savefig(png, format="png", dpi=150, bbox_inches="tight")
            st.download_button(
                "Download plot (PNG)",
                png.getvalue(),
                file_name=f"{result.area_code}_net_load.png",
                mime="image/png",
                use_container_width=True,
            )

    with st.expander("Demand breakdown by dwelling type"):
        st.dataframe(result.demand_breakdown, use_container_width=True)

    # remember this run so the user can compare scenarios
    st.session_state.setdefault("runs", []).append(
        {
            "Buurt": result.area_name,
            "Code": result.area_code,
            "Percentile": percentile,
            "Demand (GWh)": round(m["annual_demand_GWh"], 2),
            "PV (MWp)": round(m["pv_capacity_MWp"], 2),
            "Import limit (MW)": round(m["import_limit_MW"], 2),
            "Export limit (MW)": round(m["export_limit_MW"], 2),
            "Hours over limit": round(m["n_total_exceedance_hours"]),
        }
    )

# ── Scenario comparison table ─────────────────────────────────────────────────
if st.session_state.get("runs"):
    st.subheader("Saved scenarios")
    st.caption("Each run you make is added here so you can compare neighbourhoods or percentiles.")
    st.dataframe(st.session_state["runs"], use_container_width=True)
