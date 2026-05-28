from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from battery_dispatch_model import (
    dispatch_battery_rolling_horizon,
    prepare_baseline_profile,
    summarize_battery_dispatch,
)
from battery_parameter_loader import load_battery_parameters


def _default_max_units(battery_params: dict[str, Any]) -> int:
    """Choose a practical default search limit from the unit size."""
    unit_energy = float(battery_params["unit_energy_MWh"])
    if unit_energy <= 0.01:
        return 5000
    return 100


def _target_column(target: str) -> str:
    """Map target names to summary boolean columns."""
    target = target.lower()
    if target == "import":
        return "import_target_met"
    if target == "export":
        return "export_target_met"
    if target == "both":
        return "both_targets_met"
    raise ValueError("target must be 'import', 'export', or 'both'.")


def test_battery_size(
    df: pd.DataFrame,
    battery_params: dict[str, Any],
    n_units: int,
    baseline_summary: pd.DataFrame | None = None,
    tolerance_MW: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch and summarize one candidate integer number of battery units."""
    if n_units < 0:
        raise ValueError("n_units must be non-negative.")

    if baseline_summary is None:
        df, baseline_summary = prepare_baseline_profile(df)

    total_energy_MWh = n_units * float(battery_params["unit_energy_MWh"])
    total_power_MW = n_units * float(battery_params["unit_power_MW"])

    dispatched = dispatch_battery_rolling_horizon(
        df,
        total_energy_MWh=total_energy_MWh,
        total_power_MW=total_power_MW,
        eta_charge=float(battery_params.get("eta_charge", 0.95)),
        eta_discharge=float(battery_params.get("eta_discharge", 0.95)),
        soc_initial_fraction=float(battery_params.get("soc_initial_fraction", 0.5)),
        soc_min_fraction=float(battery_params.get("soc_min_fraction", 0.0)),
        soc_max_fraction=float(battery_params.get("soc_max_fraction", 1.0)),
        horizon_hours=int(float(battery_params.get("dispatch_horizon_h", 48))),
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
        tolerance=1e-6,
    )
    summary = summarize_battery_dispatch(
        dispatched,
        baseline_summary,
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
        tolerance_MW=tolerance_MW,
    )
    summary["n_units"] = int(n_units)
    summary["total_energy_MWh"] = float(total_energy_MWh)
    summary["total_power_MW"] = float(total_power_MW)
    summary["unit_energy_MWh"] = float(battery_params["unit_energy_MWh"])
    summary["unit_power_MW"] = float(battery_params["unit_power_MW"])
    summary["technology"] = battery_params.get("technology", "battery")
    for household_col in ["n_households", "households", "aantal_huishoudens"]:
        if household_col in df.columns:
            household_count = pd.to_numeric(df[household_col], errors="coerce").dropna()
            if not household_count.empty and household_count.iloc[0] > 0:
                summary["district_household_count"] = float(household_count.iloc[0])
                summary["required_participation_rate"] = float(n_units / household_count.iloc[0])
            break
    return dispatched, summary


def find_minimum_battery_size(
    df: pd.DataFrame,
    battery_params: dict[str, Any],
    target: str = "both",
    max_units: int | None = None,
    tolerance_MW: float = 0.001,
    baseline_summary: pd.DataFrame | None = None,
    result_cache: dict[int, tuple[pd.DataFrame, pd.DataFrame]] | None = None,
) -> dict[str, Any]:
    """
    Find the smallest integer unit count that reaches one target.

    The search doubles the candidate size until the target is reached, then
    performs binary search between the last failing and first successful size.
    """
    target_flag = _target_column(target)
    max_units = _default_max_units(battery_params) if max_units is None else int(max_units)
    cache = result_cache if result_cache is not None else {}

    if baseline_summary is None:
        df, baseline_summary = prepare_baseline_profile(df)

    def evaluate(n_units: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        if n_units not in cache:
            cache[n_units] = test_battery_size(
                df,
                battery_params,
                n_units,
                baseline_summary=baseline_summary,
                tolerance_MW=tolerance_MW,
            )
        return cache[n_units]

    _, zero_summary = evaluate(0)
    history = [zero_summary]
    if bool(zero_summary[target_flag].iloc[0]):
        return {
            "target": target,
            "status": f"{target} target reached",
            "target_reached": True,
            "required_units": 0,
            "summary": zero_summary,
            "dispatch": cache[0][0],
            "history": pd.concat(history, ignore_index=True),
        }

    last_fail = 0
    first_success: int | None = None
    candidate = 1
    while candidate <= max_units:
        _, summary = evaluate(candidate)
        history.append(summary)
        if bool(summary[target_flag].iloc[0]):
            first_success = candidate
            break
        last_fail = candidate
        candidate *= 2

    if first_success is None:
        _, max_summary = evaluate(max_units)
        history.append(max_summary)
        if bool(max_summary[target_flag].iloc[0]):
            first_success = max_units
        else:
            return {
                "target": target,
                "status": f"{target} target not reached",
                "target_reached": False,
                "required_units": None,
                "summary": max_summary,
                "dispatch": cache[max_units][0],
                "history": pd.concat(history, ignore_index=True).drop_duplicates("n_units"),
            }

    low = last_fail + 1
    high = first_success
    while low < high:
        midpoint = (low + high) // 2
        _, summary = evaluate(midpoint)
        history.append(summary)
        if bool(summary[target_flag].iloc[0]):
            high = midpoint
        else:
            low = midpoint + 1

    dispatch, summary = evaluate(low)
    history.append(summary)
    return {
        "target": target,
        "status": f"{target} target reached",
        "target_reached": True,
        "required_units": int(low),
        "summary": summary,
        "dispatch": dispatch,
        "history": pd.concat(history, ignore_index=True).drop_duplicates("n_units"),
    }


def run_battery_sizing_for_scenario(
    df: pd.DataFrame,
    parameter_csv_path: str | Path,
    scenario_name: str,
    max_units: int | None = None,
    tolerance_MW: float = 0.001,
    percentile: float = 0.95,
) -> dict[str, Any]:
    """Run import-only, export-only, and combined sizing for one battery CSV."""
    battery_params = load_battery_parameters(parameter_csv_path)
    baseline_df, baseline_summary = prepare_baseline_profile(
        df,
        percentile=percentile,
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
    )

    cache: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    results = {
        target: find_minimum_battery_size(
            baseline_df,
            battery_params,
            target=target,
            max_units=max_units,
            tolerance_MW=tolerance_MW,
            baseline_summary=baseline_summary,
            result_cache=cache,
        )
        for target in ["import", "export", "both"]
    }

    both_summary = results["both"]["summary"].copy()
    both_summary["scenario"] = scenario_name
    both_summary["required_units_import_target"] = results["import"]["required_units"]
    both_summary["required_units_export_target"] = results["export"]["required_units"]
    both_summary["required_units_both_targets"] = results["both"]["required_units"]
    both_summary["total_energy_MWh_both_targets"] = both_summary["total_energy_MWh"]
    both_summary["total_power_MW_both_targets"] = both_summary["total_power_MW"]
    both_summary["status_import_target"] = results["import"]["status"]
    both_summary["status_export_target"] = results["export"]["status"]
    both_summary["status_both_targets"] = results["both"]["status"]

    return {
        "scenario_name": scenario_name,
        "battery_params": battery_params,
        "baseline_df": baseline_df,
        "baseline_summary": baseline_summary,
        "results": results,
        "best_dispatch": results["both"]["dispatch"],
        "summary": both_summary,
        "candidate_history": pd.concat(
            [results[target]["history"].assign(target=target) for target in ["import", "export", "both"]],
            ignore_index=True,
        ),
    }


def build_battery_sizing_summary_table(scenario_results: list[dict[str, Any]]) -> pd.DataFrame:
    """Create the final comparison table expected by the notebook."""
    frames = [result["summary"] for result in scenario_results]
    summary = pd.concat(frames, ignore_index=True)
    ordered_columns = [
        "technology",
        "scenario",
        "unit_energy_MWh",
        "unit_power_MW",
        "required_units_import_target",
        "required_units_export_target",
        "required_units_both_targets",
        "district_household_count",
        "required_participation_rate",
        "total_energy_MWh_both_targets",
        "total_power_MW_both_targets",
        "import_target_met",
        "export_target_met",
        "both_targets_met",
        "annual_baseline_import_exceedance_MWh",
        "annual_baseline_export_exceedance_MWh",
        "annual_baseline_total_exceedance_MWh",
        "annual_residual_import_exceedance_MWh",
        "annual_residual_export_exceedance_MWh",
        "annual_residual_total_exceedance_MWh",
        "annual_total_relief_MWh",
        "max_import_exceedance_after_MW",
        "max_export_exceedance_after_MW",
        "n_import_exceedance_hours_after",
        "n_export_exceedance_hours_after",
        "status_import_target",
        "status_export_target",
        "status_both_targets",
    ]
    return summary[[col for col in ordered_columns if col in summary.columns]]
