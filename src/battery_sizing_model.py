from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from battery_dispatch_model import (
    dispatch_battery_rolling_horizon,
    prepare_baseline_profile,
    summarize_battery_dispatch,
)
from battery_parameter_loader import load_battery_parameters
from battery_cost_model import (
    calculate_modular_community_battery_costs,
    estimate_annual_grid_charged_electricity,
)
from exceedance_model import (
    calculate_exceedance,
    calculate_net_load,
    summarize_annual_exceedance,
)


def _dispatch_cache_signature(df: pd.DataFrame) -> str:
    """Compact signature for a fixed net-load/limit profile used in dispatch caching."""
    columns = ["net_load_MW", "import_limit_MW", "export_limit_MW"]
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot cache dispatch; missing columns: {missing}")
    hashed = pd.util.hash_pandas_object(df[columns], index=False).to_numpy()
    return hashlib.blake2b(hashed.tobytes(), digest_size=16).hexdigest()


def _dispatch_cache_key(
    df: pd.DataFrame,
    total_energy_MWh: float,
    total_power_MW: float,
    eta_charge: float,
    eta_discharge: float,
    soc_initial_fraction: float,
    soc_min_fraction: float,
    soc_max_fraction: float,
    horizon_hours: int,
    timestep_hours: float,
) -> tuple[Any, ...]:
    return (
        _dispatch_cache_signature(df),
        round(float(total_energy_MWh), 9),
        round(float(total_power_MW), 9),
        round(float(eta_charge), 9),
        round(float(eta_discharge), 9),
        round(float(soc_initial_fraction), 9),
        round(float(soc_min_fraction), 9),
        round(float(soc_max_fraction), 9),
        int(horizon_hours),
        round(float(timestep_hours), 9),
    )


def _prepare_baseline_for_sizing(
    df: pd.DataFrame,
    percentile: float,
    timestep_hours: float,
    fixed_limits: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare baseline exceedance, optionally with externally fixed limits."""
    if fixed_limits is None:
        return prepare_baseline_profile(
            df,
            percentile=percentile,
            timestep_hours=timestep_hours,
        )

    import_limit_MW, export_limit_MW = fixed_limits
    baseline_df = calculate_net_load(df)
    baseline_df = calculate_exceedance(
        baseline_df,
        import_limit_MW=float(import_limit_MW),
        export_limit_MW=float(export_limit_MW),
    )
    baseline_summary = summarize_annual_exceedance(
        baseline_df,
        timestep_hours=timestep_hours,
        percentile=percentile,
    )
    return baseline_df, baseline_summary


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
    available_capacity_fraction: float = 1.0,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch and summarize one candidate integer number of battery units."""
    if n_units < 0:
        raise ValueError("n_units must be non-negative.")
    if not 0 <= available_capacity_fraction <= 1:
        raise ValueError("available_capacity_fraction must be between 0 and 1.")

    if baseline_summary is None:
        df, baseline_summary = prepare_baseline_profile(df)

    total_installed_energy_MWh = n_units * float(battery_params["unit_energy_MWh"])
    total_installed_power_MW = n_units * float(battery_params["unit_power_MW"])
    aggregator_available_energy_MWh = (
        available_capacity_fraction * total_installed_energy_MWh
    )
    aggregator_available_power_MW = (
        available_capacity_fraction * total_installed_power_MW
    )
    self_consumption_reserved_fraction = 1.0 - available_capacity_fraction
    reserved_self_consumption_energy_MWh = (
        self_consumption_reserved_fraction * total_installed_energy_MWh
    )
    reserved_self_consumption_power_MW = (
        self_consumption_reserved_fraction * total_installed_power_MW
    )

    if aggregator_available_energy_MWh > total_installed_energy_MWh + 1e-12:
        raise ValueError("Available energy capacity cannot exceed installed capacity.")
    if aggregator_available_power_MW > total_installed_power_MW + 1e-12:
        raise ValueError("Available power capacity cannot exceed installed capacity.")

    eta_charge = float(battery_params.get("eta_charge", 0.95))
    eta_discharge = float(battery_params.get("eta_discharge", 0.95))
    soc_initial_fraction = float(battery_params.get("soc_initial_fraction", 0.5))
    soc_min_fraction = float(battery_params.get("soc_min_fraction", 0.0))
    soc_max_fraction = float(battery_params.get("soc_max_fraction", 1.0))
    horizon_hours = int(float(battery_params.get("dispatch_horizon_h", 48)))
    timestep_hours = float(battery_params.get("timestep_h", 1.0))
    cache_key = None
    if dispatch_result_cache is not None:
        cache_key = _dispatch_cache_key(
            df,
            aggregator_available_energy_MWh,
            aggregator_available_power_MW,
            eta_charge,
            eta_discharge,
            soc_initial_fraction,
            soc_min_fraction,
            soc_max_fraction,
            horizon_hours,
            timestep_hours,
        )
    if cache_key is not None and cache_key in dispatch_result_cache:
        dispatched = dispatch_result_cache[cache_key].copy()
    else:
        dispatched = dispatch_battery_rolling_horizon(
            df,
            total_energy_MWh=aggregator_available_energy_MWh,
            total_power_MW=aggregator_available_power_MW,
            eta_charge=eta_charge,
            eta_discharge=eta_discharge,
            soc_initial_fraction=soc_initial_fraction,
            soc_min_fraction=soc_min_fraction,
            soc_max_fraction=soc_max_fraction,
            horizon_hours=horizon_hours,
            timestep_hours=timestep_hours,
            tolerance=1e-6,
        )
        if cache_key is not None:
            dispatch_result_cache[cache_key] = dispatched.copy()
    dispatched["battery_installed_energy_MWh"] = total_installed_energy_MWh
    dispatched["battery_installed_power_MW"] = total_installed_power_MW
    dispatched["aggregator_available_fraction"] = available_capacity_fraction
    dispatched["self_consumption_reserved_fraction"] = (
        self_consumption_reserved_fraction
    )
    dispatched["battery_dispatch_energy_MWh"] = aggregator_available_energy_MWh
    dispatched["battery_dispatch_power_MW"] = aggregator_available_power_MW

    summary = summarize_battery_dispatch(
        dispatched,
        baseline_summary,
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
        tolerance_MW=tolerance_MW,
    )
    summary["n_units"] = int(n_units)
    # Keep these legacy names as installed capacities for backwards compatibility.
    summary["total_energy_MWh"] = float(total_installed_energy_MWh)
    summary["total_power_MW"] = float(total_installed_power_MW)
    summary["total_installed_energy_MWh"] = float(total_installed_energy_MWh)
    summary["total_installed_power_MW"] = float(total_installed_power_MW)
    summary["aggregator_available_fraction"] = float(available_capacity_fraction)
    summary["self_consumption_reserved_fraction"] = float(
        self_consumption_reserved_fraction
    )
    summary["aggregator_available_energy_MWh"] = float(
        aggregator_available_energy_MWh
    )
    summary["aggregator_available_power_MW"] = float(
        aggregator_available_power_MW
    )
    summary["reserved_self_consumption_energy_MWh"] = float(
        reserved_self_consumption_energy_MWh
    )
    summary["reserved_self_consumption_power_MW"] = float(
        reserved_self_consumption_power_MW
    )
    summary["residual_import_exceedance_MWh"] = summary[
        "annual_residual_import_exceedance_MWh"
    ]
    summary["residual_export_exceedance_MWh"] = summary[
        "annual_residual_export_exceedance_MWh"
    ]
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
    result_cache: dict[int, pd.DataFrame] | None = None,
    dispatch_cache: dict[int, pd.DataFrame] | None = None,
    available_capacity_fraction: float = 1.0,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """
    Find the smallest integer unit count that reaches one target.

    The search doubles the candidate size until the target is reached, then
    performs binary search between the last failing and first successful size.
    """
    target_flag = _target_column(target)
    max_units = _default_max_units(battery_params) if max_units is None else int(max_units)
    cache = result_cache if result_cache is not None else {}
    final_dispatches = dispatch_cache if dispatch_cache is not None else {}

    if baseline_summary is None:
        df, baseline_summary = prepare_baseline_profile(df)

    def evaluate(n_units: int) -> pd.DataFrame:
        if n_units not in cache:
            _, summary = test_battery_size(
                df,
                battery_params,
                n_units,
                baseline_summary=baseline_summary,
                tolerance_MW=tolerance_MW,
                available_capacity_fraction=available_capacity_fraction,
                dispatch_result_cache=dispatch_result_cache,
            )
            # Candidate searches only need the one-row summary. Retaining every
            # full 8760-hour dispatch profile can otherwise exhaust memory.
            cache[n_units] = summary
        return cache[n_units]

    def get_final_dispatch(n_units: int) -> pd.DataFrame:
        if n_units not in final_dispatches:
            dispatch, _ = test_battery_size(
                df,
                battery_params,
                n_units,
                baseline_summary=baseline_summary,
                tolerance_MW=tolerance_MW,
                available_capacity_fraction=available_capacity_fraction,
                dispatch_result_cache=dispatch_result_cache,
            )
            final_dispatches[n_units] = dispatch
        return final_dispatches[n_units]

    zero_summary = evaluate(0)
    history = [zero_summary]
    if bool(zero_summary[target_flag].iloc[0]):
        return {
            "target": target,
            "status": f"{target} target reached",
            "target_reached": True,
            "required_units": 0,
            "summary": zero_summary,
            "dispatch": get_final_dispatch(0),
            "history": pd.concat(history, ignore_index=True),
        }

    last_fail = 0
    first_success: int | None = None
    candidate = 1
    while candidate <= max_units:
        summary = evaluate(candidate)
        history.append(summary)
        if bool(summary[target_flag].iloc[0]):
            first_success = candidate
            break
        last_fail = candidate
        candidate *= 2

    if first_success is None:
        max_summary = evaluate(max_units)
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
                "dispatch": get_final_dispatch(max_units),
                "history": pd.concat(history, ignore_index=True).drop_duplicates("n_units"),
            }

    low = last_fail + 1
    high = first_success
    while low < high:
        midpoint = (low + high) // 2
        summary = evaluate(midpoint)
        history.append(summary)
        if bool(summary[target_flag].iloc[0]):
            high = midpoint
        else:
            low = midpoint + 1

    summary = evaluate(low)
    dispatch = get_final_dispatch(low)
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
    available_capacity_fraction: float = 1.0,
    fixed_limits: tuple[float, float] | None = None,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Run import-only, export-only, and combined sizing for one battery CSV."""
    if not 0 <= available_capacity_fraction <= 1:
        raise ValueError("available_capacity_fraction must be between 0 and 1.")

    battery_params = load_battery_parameters(parameter_csv_path)
    baseline_df, baseline_summary = _prepare_baseline_for_sizing(
        df,
        percentile=percentile,
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
        fixed_limits=fixed_limits,
    )

    cache: dict[int, pd.DataFrame] = {}
    dispatch_cache: dict[int, pd.DataFrame] = {}
    results = {
        target: find_minimum_battery_size(
            baseline_df,
            battery_params,
            target=target,
            max_units=max_units,
            tolerance_MW=tolerance_MW,
            baseline_summary=baseline_summary,
            result_cache=cache,
            dispatch_cache=dispatch_cache,
            available_capacity_fraction=available_capacity_fraction,
            dispatch_result_cache=dispatch_result_cache,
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
        "available_capacity_fraction": available_capacity_fraction,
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


def run_modular_community_battery_sizing(
    df: pd.DataFrame,
    parameter_csv_path: str | Path,
    max_modules_per_base_unit: int,
    max_base_units: int = 100,
    tolerance_MW: float = 0.001,
    percentile: float = 0.95,
    base_energy_MWh: float = 0.8,
    base_power_MW: float = 0.2,
    module_energy_MWh: float = 0.1,
    module_power_MW: float = 0.025,
    modular_integration_premium: float = 0.10,
    fixed_limits: tuple[float, float] | None = None,
    dispatch_result_cache: dict[tuple[Any, ...], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """
    Select the lowest-cost feasible modular community battery configuration.

    Every candidate contains at least one 800 kWh / 200 kW base unit. Up to
    ``max_modules_per_base_unit`` 100 kWh / 25 kW modules may be added per base
    unit. The shared rolling-horizon dispatch model is used without changes.
    """
    max_modules_per_base_unit = int(max_modules_per_base_unit)
    max_base_units = int(max_base_units)
    if max_modules_per_base_unit < 0:
        raise ValueError("max_modules_per_base_unit must be non-negative.")
    if max_base_units < 1:
        raise ValueError("max_base_units must be at least 1.")
    for name, value in {
        "base_energy_MWh": base_energy_MWh,
        "base_power_MW": base_power_MW,
        "module_energy_MWh": module_energy_MWh,
        "module_power_MW": module_power_MW,
    }.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    battery_params = load_battery_parameters(parameter_csv_path)
    baseline_df, baseline_summary = _prepare_baseline_for_sizing(
        df,
        percentile=percentile,
        timestep_hours=float(battery_params.get("timestep_h", 1.0)),
        fixed_limits=fixed_limits,
    )
    timestep_hours = float(battery_params.get("timestep_h", 1.0))
    baseline_import_hours = int(
        (baseline_df["import_exceedance_MW"] > 0.0).sum()
    )
    baseline_export_hours = int(
        (baseline_df["export_exceedance_MW"] > 0.0).sum()
    )

    candidate_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_dispatch: pd.DataFrame | None = None

    for n_base_units in range(1, max_base_units + 1):
        max_modules = max_modules_per_base_unit * n_base_units
        for n_modules in range(max_modules + 1):
            installed_energy_MWh = (
                n_base_units * base_energy_MWh
                + n_modules * module_energy_MWh
            )
            installed_power_MW = (
                n_base_units * base_power_MW
                + n_modules * module_power_MW
            )
            eta_charge = float(battery_params.get("eta_charge", 0.95))
            eta_discharge = float(battery_params.get("eta_discharge", 0.95))
            soc_initial_fraction = float(battery_params.get("soc_initial_fraction", 0.5))
            soc_min_fraction = float(battery_params.get("soc_min_fraction", 0.0))
            soc_max_fraction = float(battery_params.get("soc_max_fraction", 1.0))
            horizon_hours = int(float(battery_params.get("dispatch_horizon_h", 48)))
            cache_key = None
            if dispatch_result_cache is not None:
                cache_key = _dispatch_cache_key(
                    baseline_df,
                    installed_energy_MWh,
                    installed_power_MW,
                    eta_charge,
                    eta_discharge,
                    soc_initial_fraction,
                    soc_min_fraction,
                    soc_max_fraction,
                    horizon_hours,
                    timestep_hours,
                )
            if cache_key is not None and cache_key in dispatch_result_cache:
                dispatched = dispatch_result_cache[cache_key].copy()
            else:
                dispatched = dispatch_battery_rolling_horizon(
                    baseline_df,
                    total_energy_MWh=installed_energy_MWh,
                    total_power_MW=installed_power_MW,
                    eta_charge=eta_charge,
                    eta_discharge=eta_discharge,
                    soc_initial_fraction=soc_initial_fraction,
                    soc_min_fraction=soc_min_fraction,
                    soc_max_fraction=soc_max_fraction,
                    horizon_hours=horizon_hours,
                    timestep_hours=timestep_hours,
                    tolerance=1e-6,
                )
                if cache_key is not None:
                    dispatch_result_cache[cache_key] = dispatched.copy()
            dispatch_summary = summarize_battery_dispatch(
                dispatched,
                baseline_summary,
                timestep_hours=timestep_hours,
                tolerance_MW=tolerance_MW,
            ).iloc[0].to_dict()
            grid_charged_MWh = estimate_annual_grid_charged_electricity(
                dispatched,
                timestep_hours=timestep_hours,
            )
            cost = calculate_modular_community_battery_costs(
                n_base_units=n_base_units,
                n_modules=n_modules,
                installed_power_MW=installed_power_MW,
                annual_grid_charged_electricity_MWh=grid_charged_MWh,
                max_modules_per_base_unit=max_modules_per_base_unit,
                base_energy_MWh=base_energy_MWh,
                base_power_MW=base_power_MW,
                module_energy_MWh=module_energy_MWh,
                module_power_MW=module_power_MW,
                modular_integration_premium=modular_integration_premium,
            )

            import_hours_after = int(
                dispatch_summary["n_import_exceedance_hours_after"]
            )
            export_hours_after = int(
                dispatch_summary["n_export_exceedance_hours_after"]
            )
            import_hours_removed = baseline_import_hours - import_hours_after
            export_hours_removed = baseline_export_hours - export_hours_after
            total_hours_removed = (
                import_hours_removed + export_hours_removed
            )
            total_relief_MWh = float(
                dispatch_summary["annual_total_relief_MWh"]
            )
            annualized_cost = float(
                cost["total_annualized_cost_eur_per_year"]
            )

            row = {
                **dispatch_summary,
                **cost,
                "scenario": "community_battery_modular",
                "Nbase": n_base_units,
                "Nmod": n_modules,
                "Mmax": max_modules_per_base_unit,
                "Ebase": base_energy_MWh,
                "Pbase": base_power_MW,
                "Emod": module_energy_MWh,
                "Pmod": module_power_MW,
                "ECBmax": installed_energy_MWh,
                "PCBmax": installed_power_MW,
                "lambda_mod": modular_integration_premium,
                "Cmod": cost["module_capex_eur"],
                "OPEXmod": cost["module_opex_eur_per_year"],
                "CAPEX_CB": cost["total_capex_eur"],
                "CAPEX_CB_ann": cost[
                    "annualized_capex_eur_per_year"
                ],
                "OPEX_CB_ann": cost["annual_opex_eur_per_year"],
                "Cost_CB_ann": annualized_cost,
                "grid_charging_electricity_cost_eur_per_year": cost[
                    "electricity_opex_eur_per_year"
                ],
                "residual_import_exceedance_MWh": dispatch_summary[
                    "annual_residual_import_exceedance_MWh"
                ],
                "residual_export_exceedance_MWh": dispatch_summary[
                    "annual_residual_export_exceedance_MWh"
                ],
                "critical_import_hours_removed": import_hours_removed,
                "critical_export_hours_removed": export_hours_removed,
                "critical_total_hours_removed": total_hours_removed,
                "kpi_1_relief_MWh_per_million_eur_annualized_cost": (
                    total_relief_MWh / (annualized_cost / 1_000_000.0)
                    if annualized_cost > 0
                    else float("nan")
                ),
                "kpi_2_levelized_cost_eur_per_MWh_relief": (
                    annualized_cost / total_relief_MWh
                    if total_relief_MWh > 0
                    else float("nan")
                ),
                "kpi_3_annualized_cost_eur_per_avoided_critical_hour": (
                    annualized_cost / total_hours_removed
                    if total_hours_removed > 0
                    else float("nan")
                ),
            }
            candidate_rows.append(row)

            if bool(row["both_targets_met"]) and (
                best_row is None
                or annualized_cost
                < float(best_row["total_annualized_cost_eur_per_year"])
            ):
                best_row = row
                best_dispatch = dispatched

        if best_row is not None:
            next_base_count = n_base_units + 1
            if next_base_count > max_base_units:
                break
            lower_bound_cost = calculate_modular_community_battery_costs(
                n_base_units=next_base_count,
                n_modules=0,
                installed_power_MW=next_base_count * base_power_MW,
                annual_grid_charged_electricity_MWh=0.0,
                max_modules_per_base_unit=max_modules_per_base_unit,
                base_energy_MWh=base_energy_MWh,
                base_power_MW=base_power_MW,
                module_energy_MWh=module_energy_MWh,
                module_power_MW=module_power_MW,
                modular_integration_premium=modular_integration_premium,
            )["total_annualized_cost_eur_per_year"]
            if float(lower_bound_cost) >= float(
                best_row["total_annualized_cost_eur_per_year"]
            ):
                break

    candidate_history = pd.DataFrame(candidate_rows)
    if best_row is None or best_dispatch is None:
        raise RuntimeError(
            "No feasible modular community battery configuration was found "
            f"within {max_base_units} base units."
        )

    best_dispatch = best_dispatch.copy()
    best_dispatch["community_battery_base_units"] = int(best_row["Nbase"])
    best_dispatch["community_battery_modules"] = int(best_row["Nmod"])
    best_dispatch["battery_installed_energy_MWh"] = float(
        best_row["ECBmax"]
    )
    best_dispatch["battery_installed_power_MW"] = float(best_row["PCBmax"])

    return {
        "scenario_name": "community_battery_modular",
        "battery_params": battery_params,
        "baseline_df": baseline_df,
        "baseline_summary": baseline_summary,
        "best_dispatch": best_dispatch,
        "summary": pd.DataFrame([best_row]),
        "candidate_history": candidate_history,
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
        "total_installed_energy_MWh",
        "total_installed_power_MW",
        "aggregator_available_fraction",
        "self_consumption_reserved_fraction",
        "aggregator_available_energy_MWh",
        "aggregator_available_power_MW",
        "reserved_self_consumption_energy_MWh",
        "reserved_self_consumption_power_MW",
        "residual_import_exceedance_MWh",
        "residual_export_exceedance_MWh",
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
