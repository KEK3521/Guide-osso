from __future__ import annotations

from pathlib import Path

import pandas as pd


def _get_pyplot():
    """Import matplotlib only when plotting is requested."""
    import matplotlib.pyplot as plt

    return plt


def _time_axis(df: pd.DataFrame):
    """Return timestamps if available, otherwise the row index."""
    if "timestamp" in df.columns:
        return pd.to_datetime(df["timestamp"])
    return df.index


def plot_annual_net_load_before_after(
    df: pd.DataFrame,
    title: str,
    storage_label: str = "battery",
):
    """Plot annual net load before and after storage dispatch."""
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = _time_axis(df)
    import_limit = float(df["import_limit_MW"].iloc[0])
    export_limit = float(df["export_limit_MW"].iloc[0])
    ax.plot(x, df["net_load_MW"], color="0.65", linewidth=0.6, label="Baseline net load")
    ax.plot(
        x,
        df["net_load_after_battery_MW"],
        color="tab:green",
        linewidth=0.7,
        label=f"After {storage_label}",
    )
    ax.axhline(import_limit, color="tab:blue", linestyle="--", linewidth=1.1, label="Fixed import limit")
    ax.axhline(-export_limit, color="tab:orange", linestyle="--", linewidth=1.1, label="Fixed export limit")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    ax.text(
        0.01,
        0.04,
        f"Import limit: {import_limit:.3f} MW\nExport limit: {export_limit:.3f} MW",
        transform=ax.transAxes,
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    fig.tight_layout()
    return fig, ax


def plot_annual_net_load_after_only(
    df: pd.DataFrame,
    title: str,
    storage_label: str = "battery",
):
    """Plot only the post-storage annual net load against the fixed limits."""
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = _time_axis(df)
    import_limit = float(df["import_limit_MW"].iloc[0])
    export_limit = float(df["export_limit_MW"].iloc[0])
    after = df["net_load_after_battery_MW"]

    ax.plot(x, after, color="tab:green", linewidth=0.75, label=f"Net load after {storage_label}")
    ax.axhline(import_limit, color="tab:blue", linestyle="--", linewidth=1.1, label="Fixed import limit")
    ax.axhline(-export_limit, color="tab:orange", linestyle="--", linewidth=1.1, label="Fixed export limit")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(x, import_limit, after, where=after > import_limit, color="tab:red", alpha=0.25, label="Residual import exceedance")
    ax.fill_between(x, -export_limit, after, where=after < -export_limit, color="tab:purple", alpha=0.22, label="Residual export exceedance")
    ax.set_title(title)
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig, ax


def plot_zoom_week(
    df: pd.DataFrame,
    title: str,
    mode: str = "import",
    storage_label: str = "battery",
):
    """Plot a seven-day window around the largest import or export event."""
    plt = _get_pyplot()
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    if mode == "export":
        center_idx = data["export_MW"].idxmax()
        limit_value = -float(data["export_limit_MW"].iloc[0])
        limit_label = "Fixed export limit"
    else:
        center_idx = data["import_MW"].idxmax()
        limit_value = float(data["import_limit_MW"].iloc[0])
        limit_label = "Fixed import limit"

    center_time = data.loc[center_idx, "timestamp"]
    start_time = center_time - pd.Timedelta(days=3)
    end_time = center_time + pd.Timedelta(days=4)
    zoom = data[(data["timestamp"] >= start_time) & (data["timestamp"] < end_time)]

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(zoom["timestamp"], zoom["net_load_MW"], label="Baseline net load", linewidth=1.0)
    ax.plot(
        zoom["timestamp"],
        zoom["net_load_after_battery_MW"],
        label=f"After {storage_label}",
        linewidth=1.0,
    )
    ax.axhline(limit_value, color="tab:blue" if mode == "import" else "tab:orange", linestyle="--", label=limit_label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_peak_exceedance_month_before_after(
    df: pd.DataFrame,
    title: str,
    mode: str = "import",
    storage_label: str = "battery",
):
    """
    Plot the calendar month with the most import or export exceedance hours.

    The plot uses the same structure as the annual before/after plot, but zooms
    the x-axis to one calendar month.
    """
    plt = _get_pyplot()
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])

    if mode == "export":
        exceedance_mask = data["export_MW"] > data["export_limit_MW"]
        fallback_value_col = "export_MW"
    else:
        exceedance_mask = data["import_MW"] > data["import_limit_MW"]
        fallback_value_col = "import_MW"

    month_key = data["timestamp"].dt.to_period("M")
    monthly_exceedance_hours = exceedance_mask.groupby(month_key).sum()
    if monthly_exceedance_hours.max() > 0:
        selected_month = monthly_exceedance_hours.idxmax()
    else:
        monthly_peak = data[fallback_value_col].groupby(month_key).max()
        selected_month = monthly_peak.idxmax()

    month_data = data[month_key == selected_month]
    fig, ax = plt.subplots(figsize=(14, 4.5))
    import_limit = float(data["import_limit_MW"].iloc[0])
    export_limit = float(data["export_limit_MW"].iloc[0])

    ax.plot(month_data["timestamp"], month_data["net_load_MW"], color="0.65", linewidth=0.9, label="Baseline net load")
    ax.plot(
        month_data["timestamp"],
        month_data["net_load_after_battery_MW"],
        color="tab:green",
        linewidth=0.9,
        label=f"After {storage_label}",
    )
    ax.axhline(import_limit, color="tab:blue", linestyle="--", linewidth=1.1, label="Fixed import limit")
    ax.axhline(-export_limit, color="tab:orange", linestyle="--", linewidth=1.1, label="Fixed export limit")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{title} ({selected_month})")
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    ax.text(
        0.01,
        0.96,
        f"Import limit: {import_limit:.3f} MW\nExport limit: {export_limit:.3f} MW",
        transform=ax.transAxes,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    fig.tight_layout()
    return fig, ax


def plot_calendar_month_before_after(
    df: pd.DataFrame,
    month: int,
    title: str,
    storage_label: str = "battery",
):
    """Plot baseline and post-dispatch net load for one calendar month."""
    if month not in range(1, 13):
        raise ValueError("month must be between 1 and 12.")

    plt = _get_pyplot()
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    month_data = data[data["timestamp"].dt.month == month]
    if month_data.empty:
        raise ValueError(f"No timestamps found for calendar month {month}.")

    fig, ax = plt.subplots(figsize=(14, 4.5))
    import_limit = float(data["import_limit_MW"].iloc[0])
    export_limit = float(data["export_limit_MW"].iloc[0])
    ax.plot(
        month_data["timestamp"],
        month_data["net_load_MW"],
        color="0.65",
        linewidth=0.9,
        label="Baseline net load",
    )
    ax.plot(
        month_data["timestamp"],
        month_data["net_load_after_battery_MW"],
        color="tab:green",
        linewidth=0.9,
        label=f"After {storage_label}",
    )
    ax.axhline(
        import_limit,
        color="tab:blue",
        linestyle="--",
        linewidth=1.1,
        label="Fixed import limit",
    )
    ax.axhline(
        -export_limit,
        color="tab:orange",
        linestyle="--",
        linewidth=1.1,
        label="Fixed export limit",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("MW")
    ax.set_xlabel("Timestamp")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig, ax


def plot_residual_exceedance_duration_curve(
    df: pd.DataFrame,
    title: str,
    storage_label: str = "battery",
):
    """Plot before/after exceedance duration curves."""
    plt = _get_pyplot()
    before = df["total_exceedance_MW"].sort_values(ascending=False).reset_index(drop=True)
    after = df["total_exceedance_after_MW"].sort_values(ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(before, label="Baseline exceedance", linewidth=1.2)
    ax.plot(after, label=f"Residual exceedance after {storage_label}", linewidth=1.2)
    ax.set_title(title)
    ax.set_ylabel("MW above fixed limits")
    ax.set_xlabel("Hours sorted from highest to lowest")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def save_battery_dispatch_plots(
    df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str,
    title_prefix: str,
    storage_label: str = "battery",
) -> list[Path]:
    """Create and save the standard storage dispatch figures."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plot_specs = [
        (
            lambda: plot_annual_net_load_before_after(
                df,
                f"{title_prefix}: annual net load before and after {storage_label}",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_annual_net_load_before_after.png",
        ),
        (
            lambda: plot_annual_net_load_after_only(
                df,
                f"{title_prefix}: annual net load after {storage_label}",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_annual_net_load_after_only.png",
        ),
        (
            lambda: plot_zoom_week(
                df,
                f"{title_prefix}: winter import peak week",
                mode="import",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_winter_import_week.png",
        ),
        (
            lambda: plot_peak_exceedance_month_before_after(
                df,
                f"{title_prefix}: month with most import exceedance hours",
                mode="import",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_peak_import_month_before_after.png",
        ),
        (
            lambda: plot_zoom_week(
                df,
                f"{title_prefix}: summer export peak week",
                mode="export",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_summer_export_week.png",
        ),
        (
            lambda: plot_peak_exceedance_month_before_after(
                df,
                f"{title_prefix}: month with most export exceedance hours",
                mode="export",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_peak_export_month_before_after.png",
        ),
        (
            lambda: plot_residual_exceedance_duration_curve(
                df,
                f"{title_prefix}: residual exceedance duration curve",
                storage_label=storage_label,
            ),
            output_path / f"{prefix}_residual_exceedance_duration_curve.png",
        ),
    ]

    saved_paths: list[Path] = []
    plt = _get_pyplot()
    for make_plot, path in plot_specs:
        fig, _ = make_plot()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(path)
    return saved_paths
