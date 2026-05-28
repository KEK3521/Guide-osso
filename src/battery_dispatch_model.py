from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exceedance_model import (
    calculate_exceedance,
    calculate_net_load,
    calculate_percentile_limits,
    summarize_annual_exceedance,
)


def _check_required_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a clear error if required input columns are missing."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")


def _check_no_missing_values(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a clear error if required columns contain NaN values."""
    missing = df[columns].isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        details = ", ".join(f"{col}: {int(count)}" for col, count in missing.items())
        raise ValueError(f"Missing values found in required column(s): {details}")


def _infer_timestep_hours(df: pd.DataFrame, fallback: float = 1.0) -> float:
    """Infer the median timestamp spacing in hours."""
    if "timestamp" not in df.columns:
        return fallback
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce").dropna().sort_values()
    if len(timestamps) < 2:
        return fallback
    deltas = timestamps.diff().dropna().dt.total_seconds() / 3600.0
    if deltas.empty:
        return fallback
    return float(deltas.median())


def validate_hourly_battery_input(df: pd.DataFrame) -> None:
    """Validate that a battery input profile is hourly and complete enough."""
    _check_required_columns(df, ["timestamp", "demand_MW", "pv_generation_MW"])
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Some timestamps could not be parsed.")
    if timestamps.duplicated().any():
        raise ValueError("Duplicate timestamps found in battery input profile.")

    timestep_hours = _infer_timestep_hours(df)
    if not np.isclose(timestep_hours, 1.0):
        raise ValueError(f"Battery model currently expects hourly data; inferred {timestep_hours:g} hours.")
    if len(df) not in {8760, 8784}:
        raise ValueError(f"Battery model expects 8760 or 8784 hourly rows; found {len(df)} rows.")


def prepare_baseline_profile(
    df: pd.DataFrame,
    percentile: float = 0.95,
    timestep_hours: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate baseline net load, fixed percentile limits, and baseline exceedance.

    The percentile limits are calculated once from the baseline import/export
    profile. Battery simulations must keep these limits fixed so that relief is
    measured against the same reference grid condition.
    """
    validate_hourly_battery_input(df)
    baseline = calculate_net_load(df)
    import_limit_MW, export_limit_MW = calculate_percentile_limits(
        baseline,
        percentile=percentile,
    )
    baseline = calculate_exceedance(baseline, import_limit_MW, export_limit_MW)
    summary = summarize_annual_exceedance(
        baseline,
        timestep_hours=timestep_hours,
        percentile=percentile,
    )
    return baseline, summary


def _build_horizon_lp(
    net_load: np.ndarray,
    import_limit_MW: float,
    export_limit_MW: float,
    total_energy_MWh: float,
    total_power_MW: float,
    eta_charge: float,
    eta_discharge: float,
    soc_start_MWh: float,
    soc_min_MWh: float,
    soc_max_MWh: float,
    timestep_hours: float,
) -> tuple[np.ndarray, list[tuple[float | None, float | None]], Any, Any]:
    """Build linear-program inputs for one short dispatch horizon."""
    n = len(net_load)
    i_charge = 0
    i_discharge = n
    i_soc = 2 * n
    i_import_ex = 3 * n
    i_export_ex = 4 * n
    n_vars = 5 * n

    c = np.zeros(n_vars)
    # Import gets the highest weight, then export. A small throughput penalty
    # discourages unnecessary cycling and simultaneous charge/discharge.
    c[i_charge : i_charge + n] = 1e-3
    c[i_discharge : i_discharge + n] = 1e-3
    c[i_import_ex : i_import_ex + n] = 10.0
    c[i_export_ex : i_export_ex + n] = 5.0

    bounds: list[tuple[float | None, float | None]] = []
    bounds.extend([(0.0, total_power_MW)] * n)
    bounds.extend([(0.0, total_power_MW)] * n)
    bounds.extend([(soc_min_MWh, soc_max_MWh)] * n)
    bounds.extend([(0.0, None)] * n)
    bounds.extend([(0.0, None)] * n)

    a_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    for t in range(n):
        row = np.zeros(n_vars)
        row[i_soc + t] = 1.0
        row[i_charge + t] = -eta_charge * timestep_hours
        row[i_discharge + t] = timestep_hours / eta_discharge
        if t > 0:
            row[i_soc + t - 1] = -1.0
            b_eq.append(0.0)
        else:
            b_eq.append(soc_start_MWh)
        a_eq.append(row)

    # Each short horizon ends where it started. This prevents the battery from
    # storing summer PV energy and releasing it in winter.
    end_row = np.zeros(n_vars)
    end_row[i_soc + n - 1] = 1.0
    a_eq.append(end_row)
    b_eq.append(soc_start_MWh)

    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for t, net_before in enumerate(net_load):
        import_row = np.zeros(n_vars)
        import_row[i_charge + t] = 1.0
        import_row[i_discharge + t] = -1.0
        import_row[i_import_ex + t] = -1.0
        a_ub.append(import_row)
        b_ub.append(import_limit_MW - net_before)

        export_row = np.zeros(n_vars)
        export_row[i_charge + t] = -1.0
        export_row[i_discharge + t] = 1.0
        export_row[i_export_ex + t] = -1.0
        a_ub.append(export_row)
        b_ub.append(export_limit_MW + net_before)

        # Grid charging is allowed during low-load hours, but it may not create
        # new import exceedance above the fixed baseline import limit.
        import_cap_row = np.zeros(n_vars)
        import_cap_row[i_charge + t] = 1.0
        import_cap_row[i_discharge + t] = -1.0
        a_ub.append(import_cap_row)
        b_ub.append(max(net_before, import_limit_MW) - net_before)

    return c, bounds, (np.vstack(a_eq), np.array(b_eq)), (np.vstack(a_ub), np.array(b_ub))


def _dispatch_horizon_with_linprog(
    net_load: np.ndarray,
    import_limit_MW: float,
    export_limit_MW: float,
    total_energy_MWh: float,
    total_power_MW: float,
    eta_charge: float,
    eta_discharge: float,
    soc_start_MWh: float,
    soc_min_MWh: float,
    soc_max_MWh: float,
    timestep_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve one dispatch horizon with scipy.optimize.linprog."""
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None

    c, bounds, eq, ub = _build_horizon_lp(
        net_load=net_load,
        import_limit_MW=import_limit_MW,
        export_limit_MW=export_limit_MW,
        total_energy_MWh=total_energy_MWh,
        total_power_MW=total_power_MW,
        eta_charge=eta_charge,
        eta_discharge=eta_discharge,
        soc_start_MWh=soc_start_MWh,
        soc_min_MWh=soc_min_MWh,
        soc_max_MWh=soc_max_MWh,
        timestep_hours=timestep_hours,
    )
    a_eq, b_eq = eq
    a_ub, b_ub = ub
    result = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return None

    n = len(net_load)
    charge = result.x[0:n]
    discharge = result.x[n : 2 * n]
    soc = result.x[2 * n : 3 * n]
    return charge, discharge, soc


def _dispatch_horizon_rule_based(
    net_load: np.ndarray,
    import_limit_MW: float,
    export_limit_MW: float,
    total_power_MW: float,
    eta_charge: float,
    eta_discharge: float,
    soc_start_MWh: float,
    soc_min_MWh: float,
    soc_max_MWh: float,
    timestep_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simple fallback dispatch used only when SciPy is unavailable.

    It reduces import peaks first, then export peaks. The optimization path is
    preferred because it can plan charging within the 48-hour horizon.
    """
    n = len(net_load)
    charge = np.zeros(n)
    discharge = np.zeros(n)
    soc = np.zeros(n)
    current_soc = soc_start_MWh

    for t, net_before in enumerate(net_load):
        if net_before > import_limit_MW:
            available_discharge = max(current_soc - soc_min_MWh, 0.0) * eta_discharge / timestep_hours
            discharge[t] = min(net_before - import_limit_MW, total_power_MW, available_discharge)
            current_soc -= discharge[t] * timestep_hours / eta_discharge
        elif net_before < -export_limit_MW:
            available_charge = max(soc_max_MWh - current_soc, 0.0) / eta_charge / timestep_hours
            import_headroom = max(import_limit_MW - net_before, 0.0)
            charge[t] = min(-export_limit_MW - net_before, total_power_MW, available_charge, import_headroom)
            current_soc += eta_charge * charge[t] * timestep_hours
        soc[t] = current_soc

    return charge, discharge, soc


def dispatch_battery_rolling_horizon(
    df: pd.DataFrame,
    total_energy_MWh: float,
    total_power_MW: float,
    eta_charge: float = 0.95,
    eta_discharge: float = 0.95,
    soc_initial_fraction: float = 0.5,
    soc_min_fraction: float = 0.0,
    soc_max_fraction: float = 1.0,
    horizon_hours: int = 48,
    timestep_hours: float = 1.0,
    tolerance: float = 1e-6,
) -> pd.DataFrame:
    """
    Dispatch a battery over a full year using short 48-hour horizons.

    Charging increases net load and discharging decreases net load. The fixed
    import/export limits must already be present in ``df`` or are calculated
    from the baseline profile. They are not recalculated after battery dispatch.
    """
    if total_energy_MWh < 0 or total_power_MW < 0:
        raise ValueError("Battery energy and power capacity must be non-negative.")
    if not 0 < eta_charge <= 1 or not 0 < eta_discharge <= 1:
        raise ValueError("Battery efficiencies must be between 0 and 1.")
    if not 0 <= soc_min_fraction <= soc_initial_fraction <= soc_max_fraction <= 1:
        raise ValueError("SOC fractions must satisfy 0 <= min <= initial <= max <= 1.")

    out = df.copy()
    if "net_load_MW" not in out.columns or "import_MW" not in out.columns or "export_MW" not in out.columns:
        out = calculate_net_load(out)
    if "import_limit_MW" not in out.columns or "export_limit_MW" not in out.columns:
        import_limit_MW, export_limit_MW = calculate_percentile_limits(out, percentile=0.95)
        out = calculate_exceedance(out, import_limit_MW, export_limit_MW)

    _check_required_columns(out, ["net_load_MW", "import_limit_MW", "export_limit_MW"])
    _check_no_missing_values(out, ["net_load_MW", "import_limit_MW", "export_limit_MW"])
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.sort_values("timestamp").reset_index(drop=True)

    n_rows = len(out)
    charge = np.zeros(n_rows)
    discharge = np.zeros(n_rows)
    soc = np.zeros(n_rows)

    if total_energy_MWh <= tolerance or total_power_MW <= tolerance:
        soc[:] = 0.0
    else:
        soc_min_MWh = soc_min_fraction * total_energy_MWh
        soc_max_MWh = soc_max_fraction * total_energy_MWh
        soc_start_MWh = soc_initial_fraction * total_energy_MWh
        horizon_steps = max(1, int(round(horizon_hours / timestep_hours)))
        net = out["net_load_MW"].to_numpy(dtype=float)
        import_limit = float(out["import_limit_MW"].iloc[0])
        export_limit = float(out["export_limit_MW"].iloc[0])

        for start in range(0, n_rows, horizon_steps):
            end = min(start + horizon_steps, n_rows)
            horizon_net = net[start:end]
            solution = _dispatch_horizon_with_linprog(
                horizon_net,
                import_limit,
                export_limit,
                total_energy_MWh,
                total_power_MW,
                eta_charge,
                eta_discharge,
                soc_start_MWh,
                soc_min_MWh,
                soc_max_MWh,
                timestep_hours,
            )
            if solution is None:
                solution = _dispatch_horizon_rule_based(
                    horizon_net,
                    import_limit,
                    export_limit,
                    total_power_MW,
                    eta_charge,
                    eta_discharge,
                    soc_start_MWh,
                    soc_min_MWh,
                    soc_max_MWh,
                    timestep_hours,
                )
            charge[start:end], discharge[start:end], soc[start:end] = solution

    # Remove tiny numerical noise from the optimizer.
    charge[np.abs(charge) < tolerance] = 0.0
    discharge[np.abs(discharge) < tolerance] = 0.0

    out["battery_charge_MW"] = charge
    out["battery_discharge_MW"] = discharge
    out["battery_SOC_MWh"] = soc
    out["net_load_after_battery_MW"] = out["net_load_MW"] + charge - discharge
    out["import_after_battery_MW"] = out["net_load_after_battery_MW"].clip(lower=0.0)
    out["export_after_battery_MW"] = (-out["net_load_after_battery_MW"]).clip(lower=0.0)
    out["import_exceedance_after_MW"] = (
        out["import_after_battery_MW"] - out["import_limit_MW"]
    ).clip(lower=0.0)
    out["export_exceedance_after_MW"] = (
        out["export_after_battery_MW"] - out["export_limit_MW"]
    ).clip(lower=0.0)
    out["total_exceedance_after_MW"] = (
        out["import_exceedance_after_MW"] + out["export_exceedance_after_MW"]
    )
    return out


def summarize_battery_dispatch(
    df_after: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    timestep_hours: float = 1.0,
    tolerance_MW: float = 0.001,
) -> pd.DataFrame:
    """Summarize residual exceedance and relief after battery dispatch."""
    required = [
        "import_exceedance_after_MW",
        "export_exceedance_after_MW",
        "total_exceedance_after_MW",
        "import_limit_MW",
        "export_limit_MW",
    ]
    _check_required_columns(df_after, required)
    _check_no_missing_values(df_after, required)

    if baseline_summary.empty:
        raise ValueError("baseline_summary must contain one row.")
    baseline = baseline_summary.iloc[0]

    annual_import = float(df_after["import_exceedance_after_MW"].sum() * timestep_hours)
    annual_export = float(df_after["export_exceedance_after_MW"].sum() * timestep_hours)
    annual_total = float(df_after["total_exceedance_after_MW"].sum() * timestep_hours)

    max_import = float(df_after["import_exceedance_after_MW"].max())
    max_export = float(df_after["export_exceedance_after_MW"].max())
    import_target_met = max_import <= tolerance_MW
    export_target_met = max_export <= tolerance_MW

    n_import_hours = int((df_after["import_exceedance_after_MW"] > tolerance_MW).sum())
    n_export_hours = int((df_after["export_exceedance_after_MW"] > tolerance_MW).sum())
    n_total_hours = int((df_after["total_exceedance_after_MW"] > tolerance_MW).sum())

    summary = {
        "annual_baseline_import_exceedance_MWh": float(baseline["annual_import_exceedance_MWh"]),
        "annual_baseline_export_exceedance_MWh": float(baseline["annual_export_exceedance_MWh"]),
        "annual_baseline_total_exceedance_MWh": float(baseline["annual_total_exceedance_MWh"]),
        "annual_import_exceedance_after_MWh": annual_import,
        "annual_export_exceedance_after_MWh": annual_export,
        "annual_total_exceedance_after_MWh": annual_total,
        "annual_residual_import_exceedance_MWh": annual_import,
        "annual_residual_export_exceedance_MWh": annual_export,
        "annual_residual_total_exceedance_MWh": annual_total,
        "annual_import_relief_MWh": float(baseline["annual_import_exceedance_MWh"]) - annual_import,
        "annual_export_relief_MWh": float(baseline["annual_export_exceedance_MWh"]) - annual_export,
        "annual_total_relief_MWh": float(baseline["annual_total_exceedance_MWh"]) - annual_total,
        "import_limit_MW": float(df_after["import_limit_MW"].iloc[0]),
        "export_limit_MW": float(df_after["export_limit_MW"].iloc[0]),
        "max_import_exceedance_after_MW": max_import,
        "max_export_exceedance_after_MW": max_export,
        "number_of_import_exceedance_hours_after": n_import_hours,
        "number_of_export_exceedance_hours_after": n_export_hours,
        "number_of_total_exceedance_hours_after": n_total_hours,
        "n_import_exceedance_hours_after": n_import_hours,
        "n_export_exceedance_hours_after": n_export_hours,
        "n_total_exceedance_hours_after": n_total_hours,
        "import_target_met": bool(import_target_met),
        "export_target_met": bool(export_target_met),
        "both_targets_met": bool(import_target_met and export_target_met),
    }
    return pd.DataFrame([summary])


def save_dispatch_profile(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save an hourly dispatched profile to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
