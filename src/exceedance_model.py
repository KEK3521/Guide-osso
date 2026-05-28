from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _check_required_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")


def _check_missing_values(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a clear error if required numeric columns contain missing values."""
    missing_counts = df[columns].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        details = ", ".join(f"{col}: {int(count)}" for col, count in missing_counts.items())
        raise ValueError(f"Missing values found in required column(s): {details}")


def _normalize_percentile(percentile: float) -> float:
    """
    Normalize percentile input to a 0-1 quantile.

    The public API uses 0.95 by default. Values such as 95 are accepted for
    compatibility with older config settings and converted to 0.95.
    """
    percentile = float(percentile)
    if 0 < percentile < 1:
        return percentile
    if 1 <= percentile <= 100:
        return percentile / 100.0
    raise ValueError("percentile must be between 0 and 1, or between 1 and 100.")


def _percentile_label(percentile: float) -> str:
    """Return a readable percentile label such as P95 or P99."""
    q = _normalize_percentile(percentile)
    return f"P{q * 100:g}"


def _get_pyplot():
    """Import matplotlib only when plotting is requested."""
    import matplotlib.pyplot as plt

    return plt


def calculate_net_load(
    df: pd.DataFrame,
    demand_col: str = "demand_MW",
    pv_col: str = "pv_generation_MW",
) -> pd.DataFrame:
    """
    Add net load, import, and export columns to an hourly demand/PV profile.

    Positive net load means import from the grid. Negative net load means export
    to the grid. Export is stored as a positive value in ``export_MW``.
    """
    _check_required_columns(df, [demand_col, pv_col])

    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        _check_missing_values(out, ["timestamp"])
        out = out.sort_values("timestamp").reset_index(drop=True)

    out[demand_col] = pd.to_numeric(out[demand_col], errors="coerce")
    out[pv_col] = pd.to_numeric(out[pv_col], errors="coerce")
    _check_missing_values(out, [demand_col, pv_col])

    out["net_load_MW"] = out[demand_col] - out[pv_col]
    out["import_MW"] = out["net_load_MW"].clip(lower=0.0)
    out["export_MW"] = (-out["net_load_MW"]).clip(lower=0.0)
    return out


def calculate_percentile_limits(
    df: pd.DataFrame,
    import_col: str = "import_MW",
    export_col: str = "export_MW",
    percentile: float = 0.95,
) -> tuple[float, float]:
    """
    Calculate import and export reference limits from annual profiles.

    For ``percentile=0.95``, the 95th percentile is used. This means the highest
    5% of import/export hours are treated as critical hours above the reference
    limit. Zero export hours remain in the export profile, so districts with
    little or no export naturally get low or zero export limits.
    """
    _check_required_columns(df, [import_col, export_col])

    out = df.copy()
    out[import_col] = pd.to_numeric(out[import_col], errors="coerce")
    out[export_col] = pd.to_numeric(out[export_col], errors="coerce")
    _check_missing_values(out, [import_col, export_col])

    q = _normalize_percentile(percentile)
    import_limit_MW = float(out[import_col].quantile(q))
    export_limit_MW = float(out[export_col].quantile(q))
    return import_limit_MW, export_limit_MW


def calculate_exceedance(
    df: pd.DataFrame,
    import_limit_MW: float,
    export_limit_MW: float,
) -> pd.DataFrame:
    """
    Add hourly import, export, and total exceedance columns.

    Exceedance values are clipped at zero so they are never negative.
    """
    _check_required_columns(df, ["import_MW", "export_MW"])

    out = df.copy()
    out["import_MW"] = pd.to_numeric(out["import_MW"], errors="coerce")
    out["export_MW"] = pd.to_numeric(out["export_MW"], errors="coerce")
    _check_missing_values(out, ["import_MW", "export_MW"])

    out["import_limit_MW"] = float(import_limit_MW)
    out["export_limit_MW"] = float(export_limit_MW)
    out["import_exceedance_MW"] = (out["import_MW"] - out["import_limit_MW"]).clip(lower=0.0)
    out["export_exceedance_MW"] = (out["export_MW"] - out["export_limit_MW"]).clip(lower=0.0)
    out["total_exceedance_MW"] = out["import_exceedance_MW"] + out["export_exceedance_MW"]
    return out


def summarize_annual_exceedance(
    df: pd.DataFrame,
    timestep_hours: float = 1.0,
    percentile: float | None = None,
) -> pd.DataFrame:
    """
    Summarize annual baseline grid exceedance.

    Because the profiles are hourly by default, MW multiplied by hours gives
    MWh/year. For 15-minute data, pass ``timestep_hours=0.25``.
    """
    required = [
        "import_MW",
        "export_MW",
        "import_limit_MW",
        "export_limit_MW",
        "import_exceedance_MW",
        "export_exceedance_MW",
        "total_exceedance_MW",
    ]
    _check_required_columns(df, required)
    _check_missing_values(df, required)

    n_rows = len(df)
    if n_rows == 0:
        raise ValueError("Cannot summarize exceedance for an empty DataFrame.")

    import_exceedance_mask = df["import_exceedance_MW"] > 0
    export_exceedance_mask = df["export_exceedance_MW"] > 0
    total_exceedance_mask = df["total_exceedance_MW"] > 0

    summary = {
        "annual_import_exceedance_MWh": float(df["import_exceedance_MW"].sum() * timestep_hours),
        "annual_export_exceedance_MWh": float(df["export_exceedance_MW"].sum() * timestep_hours),
        "annual_total_exceedance_MWh": float(df["total_exceedance_MW"].sum() * timestep_hours),
        "import_limit_MW": float(df["import_limit_MW"].iloc[0]),
        "export_limit_MW": float(df["export_limit_MW"].iloc[0]),
        "max_import_MW": float(df["import_MW"].max()),
        "max_export_MW": float(df["export_MW"].max()),
        "max_import_exceedance_MW": float(df["import_exceedance_MW"].max()),
        "max_export_exceedance_MW": float(df["export_exceedance_MW"].max()),
        "n_import_exceedance_hours": float(import_exceedance_mask.sum() * timestep_hours),
        "n_export_exceedance_hours": float(export_exceedance_mask.sum() * timestep_hours),
        "n_total_exceedance_hours": float(total_exceedance_mask.sum() * timestep_hours),
        "share_import_exceedance_hours": float(import_exceedance_mask.mean()),
        "share_export_exceedance_hours": float(export_exceedance_mask.mean()),
    }
    if percentile is not None:
        summary["percentile_used"] = _normalize_percentile(percentile)

    return pd.DataFrame([summary])


def run_baseline_exceedance_analysis(
    df: pd.DataFrame,
    percentile: float = 0.95,
    timestep_hours: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full baseline exceedance workflow.

    Returns
    -------
    hourly_df, summary_df:
        The hourly profile with net-load/exceedance columns and a one-row
        annual summary table.
    """
    hourly_df = calculate_net_load(df)
    import_limit_MW, export_limit_MW = calculate_percentile_limits(
        hourly_df,
        percentile=percentile,
    )
    hourly_df = calculate_exceedance(hourly_df, import_limit_MW, export_limit_MW)
    summary_df = summarize_annual_exceedance(
        hourly_df,
        timestep_hours=timestep_hours,
        percentile=percentile,
    )
    return hourly_df, summary_df


def plot_net_load_with_limits(df: pd.DataFrame):
    """
    Plot net load with import/export reference limits.

    Export is negative in net-load terms, so the export reference line is drawn
    at ``-export_limit_MW``.
    """
    _check_required_columns(df, ["timestamp", "net_load_MW", "import_limit_MW", "export_limit_MW"])

    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp"], df["net_load_MW"], linewidth=0.6, label="Net load")
    ax.axhline(df["import_limit_MW"].iloc[0], color="tab:blue", linestyle="--", label="Import limit")
    ax.axhline(-df["export_limit_MW"].iloc[0], color="tab:orange", linestyle="--", label="Export limit")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Net load with import/export reference limits")
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_exceedance_duration_curve(df: pd.DataFrame):
    """Plot sorted import and export duration curves with reference limits."""
    _check_required_columns(df, ["import_MW", "export_MW", "import_limit_MW", "export_limit_MW"])

    plt = _get_pyplot()
    import_duration = df["import_MW"].sort_values(ascending=False).reset_index(drop=True)
    export_duration = df["export_MW"].sort_values(ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(import_duration, label="Import", linewidth=1.0)
    ax.plot(export_duration, label="Export", linewidth=1.0)
    ax.axhline(df["import_limit_MW"].iloc[0], color="tab:blue", linestyle="--", label="Import limit")
    ax.axhline(df["export_limit_MW"].iloc[0], color="tab:orange", linestyle="--", label="Export limit")
    ax.set_title("Import/export duration curves")
    ax.set_ylabel("MW")
    ax.set_xlabel("Hours sorted from highest to lowest")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_exceedance_timeseries(df: pd.DataFrame):
    """Plot hourly import-side and export-side exceedance over time."""
    _check_required_columns(df, ["timestamp", "import_exceedance_MW", "export_exceedance_MW"])

    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp"], df["import_exceedance_MW"], linewidth=0.7, label="Import exceedance")
    ax.plot(df["timestamp"], df["export_exceedance_MW"], linewidth=0.7, label="Export exceedance")
    ax.set_title("Hourly baseline exceedance")
    ax.set_ylabel("MW above reference limit")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def save_baseline_exceedance_plots(
    df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "baseline_exceedance",
) -> list[Path]:
    """Save the three baseline exceedance plots and return their paths."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plot_specs = [
        (plot_net_load_with_limits, output_path / f"{prefix}_net_load_limits.png"),
        (plot_exceedance_duration_curve, output_path / f"{prefix}_duration_curve.png"),
        (plot_exceedance_timeseries, output_path / f"{prefix}_timeseries.png"),
    ]

    saved_paths: list[Path] = []
    plt = _get_pyplot()
    for plot_func, path in plot_specs:
        fig, _ = plot_func(df)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(path)

    return saved_paths


# Backward-compatible names used by earlier notebook versions.
def calculate_reference_limits(
    net_load_df: pd.DataFrame,
    percentile: float | None = None,
) -> tuple[float, float]:
    """Compatibility wrapper for older code."""
    return calculate_percentile_limits(
        net_load_df,
        percentile=0.95 if percentile is None else percentile,
    )


def add_exceedance_columns(
    net_load_df: pd.DataFrame,
    import_limit_MW: float | None = None,
    export_limit_MW: float | None = None,
    percentile: float | None = None,
) -> pd.DataFrame:
    """Compatibility wrapper for older code."""
    out = net_load_df.copy()
    if "net_load_MW" not in out.columns or "import_MW" not in out.columns or "export_MW" not in out.columns:
        out = calculate_net_load(out)
    if import_limit_MW is None or export_limit_MW is None:
        import_limit_MW, export_limit_MW = calculate_percentile_limits(
            out,
            percentile=0.95 if percentile is None else percentile,
        )
    return calculate_exceedance(out, import_limit_MW, export_limit_MW)


def summarize_exceedance(
    exceedance_df: pd.DataFrame,
    percentile: float | None = None,
) -> pd.DataFrame:
    """Compatibility wrapper for older code."""
    return summarize_annual_exceedance(
        exceedance_df,
        timestep_hours=_infer_interval_hours(exceedance_df["timestamp"]) if "timestamp" in exceedance_df.columns else 1.0,
        percentile=0.95 if percentile is None else percentile,
    )


def _infer_interval_hours(timestamps: pd.Series) -> float:
    """Infer profile time step in hours; default to 1 hour if unclear."""
    ts = pd.to_datetime(timestamps, errors="coerce").dropna().sort_values()
    deltas = ts.diff().dropna().dt.total_seconds() / 3600.0
    if deltas.empty:
        return 1.0
    return float(deltas.median())
