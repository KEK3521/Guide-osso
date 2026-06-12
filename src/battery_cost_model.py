"""
Battery CAPEX and OPEX cost model.

Costs are calculated from the required number of battery units produced by the
sizing model. Electricity costs are applied only to charging energy that comes
from the grid, not to otherwise-exported PV surplus.
"""
from __future__ import annotations

import pandas as pd

try:
    # Used when the project root is on sys.path, as in notebook 08.
    from src.config import (
        BATTERY_LIFETIME_YR,
        ELECTRICITY_PRICE_EUR_PER_MWH,
        PROJECT_WACC,
    )
except ModuleNotFoundError as exc:
    if exc.name != "src":
        raise
    # Used when the src directory itself is on sys.path, as in notebook 06.
    from config import (
        BATTERY_LIFETIME_YR,
        ELECTRICITY_PRICE_EUR_PER_MWH,
        PROJECT_WACC,
    )


def capital_recovery_factor(r: float, n: int) -> float:
    """Return the capital recovery factor for discount rate ``r`` and lifetime ``n``."""
    r = float(r)
    n = int(n)
    if not 0 <= r <= 1:
        raise ValueError("WACC/discount rate must be between 0 and 1.")
    if n <= 0:
        raise ValueError("Lifetime must be positive.")
    if r == 0:
        return 1.0 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def _validate_non_negative(name: str, value: float) -> float:
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _validate_units(n_units: int | float) -> int:
    n_units_float = float(n_units)
    if n_units_float < 0:
        raise ValueError("Number of battery units must be non-negative.")
    if not n_units_float.is_integer():
        raise ValueError("Number of battery units must be an integer.")
    return int(n_units_float)


def estimate_annual_grid_charged_electricity(
    df: pd.DataFrame,
    charge_col: str = "battery_charge_MW",
    export_col: str = "export_MW",
    timestep_hours: float = 1.0,
) -> float:
    """
    Estimate annual battery charging energy taken from the grid [MWh/year].

    The dispatch output currently stores total charging power, but not a direct
    split between PV-surplus charging and grid charging. For the cost model we
    assign charging to otherwise-exported PV surplus first:

    grid_charge_MW = max(battery_charge_MW - export_MW, 0)

    This means only charging beyond the baseline export surplus is counted as
    grid-charged electricity. With hourly data, MW times hours gives MWh.
    """
    if timestep_hours <= 0:
        raise ValueError("timestep_hours must be positive.")
    missing = [col for col in [charge_col, export_col] if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required dispatch columns: {missing}")

    charge = pd.to_numeric(df[charge_col], errors="coerce")
    export = pd.to_numeric(df[export_col], errors="coerce")
    if charge.isna().any() or export.isna().any():
        raise ValueError("Dispatch charging/export columns contain missing values.")
    if (charge < -1e-9).any() or (export < -1e-9).any():
        raise ValueError("Dispatch charging/export columns must be non-negative.")

    grid_charge_MW = (charge.clip(lower=0.0) - export.clip(lower=0.0)).clip(lower=0.0)
    return float(grid_charge_MW.sum() * timestep_hours)


def calculate_home_battery_costs(
    n_units: int,
    annual_grid_charged_electricity_MWh: float = 0.0,
    battery_capex_per_unit_eur: float = 4000.0,
    installation_cost_per_unit_eur: float = 1000.0,
    fixed_opex_per_unit_eur_per_year: float = 40.0,
    aggregator_control_cost_per_unit_eur_per_year: float = 50.0,
    electricity_price_eur_per_MWh: float = ELECTRICITY_PRICE_EUR_PER_MWH,
    lifetime_years: int = BATTERY_LIFETIME_YR,
    wacc: float = PROJECT_WACC,
) -> dict[str, float | int | str]:
    """Calculate annualized costs for aggregated 5 kWh / 2.5 kW home batteries."""
    n_units = _validate_units(n_units)
    annual_grid_charged_electricity_MWh = _validate_non_negative(
        "annual_grid_charged_electricity_MWh", annual_grid_charged_electricity_MWh
    )
    battery_capex_per_unit_eur = _validate_non_negative(
        "battery_capex_per_unit_eur", battery_capex_per_unit_eur
    )
    installation_cost_per_unit_eur = _validate_non_negative(
        "installation_cost_per_unit_eur", installation_cost_per_unit_eur
    )
    fixed_opex_per_unit_eur_per_year = _validate_non_negative(
        "fixed_opex_per_unit_eur_per_year", fixed_opex_per_unit_eur_per_year
    )
    aggregator_control_cost_per_unit_eur_per_year = _validate_non_negative(
        "aggregator_control_cost_per_unit_eur_per_year",
        aggregator_control_cost_per_unit_eur_per_year,
    )
    electricity_price_eur_per_MWh = _validate_non_negative(
        "electricity_price_eur_per_MWh", electricity_price_eur_per_MWh
    )

    crf = capital_recovery_factor(wacc, lifetime_years)
    total_capex_eur = n_units * (
        battery_capex_per_unit_eur + installation_cost_per_unit_eur
    )
    fixed_opex_eur_per_year = n_units * fixed_opex_per_unit_eur_per_year
    aggregator_control_opex_eur_per_year = (
        n_units * aggregator_control_cost_per_unit_eur_per_year
    )
    annual_grid_tariff_eur_per_year = 0.0
    electricity_opex_eur_per_year = (
        electricity_price_eur_per_MWh * annual_grid_charged_electricity_MWh
    )
    annual_opex_eur_per_year = (
        fixed_opex_eur_per_year
        + aggregator_control_opex_eur_per_year
        + annual_grid_tariff_eur_per_year
        + electricity_opex_eur_per_year
    )
    annualized_capex_eur_per_year = total_capex_eur * crf

    return {
        "technology": "aggregated_home_battery_5kwh",
        "n_units": n_units,
        "lifetime_years": int(lifetime_years),
        "wacc": float(wacc),
        "crf": crf,
        "battery_capex_per_unit_eur": battery_capex_per_unit_eur,
        "installation_cost_per_unit_eur": installation_cost_per_unit_eur,
        "installation_or_grid_connection_cost_per_unit_eur": installation_cost_per_unit_eur,
        "fixed_opex_per_unit_eur_per_year": fixed_opex_per_unit_eur_per_year,
        "aggregator_control_cost_per_unit_eur_per_year": (
            aggregator_control_cost_per_unit_eur_per_year
        ),
        "total_capex_eur": total_capex_eur,
        "annualized_capex_eur_per_year": annualized_capex_eur_per_year,
        "annual_battery_opex_eur_per_year": fixed_opex_eur_per_year,
        "fixed_opex_eur_per_year": fixed_opex_eur_per_year,
        "aggregator_control_opex_eur_per_year": (
            aggregator_control_opex_eur_per_year
        ),
        "annual_grid_tariff_eur_per_year": annual_grid_tariff_eur_per_year,
        "annual_grid_charged_electricity_MWh": annual_grid_charged_electricity_MWh,
        "electricity_price_eur_per_MWh": electricity_price_eur_per_MWh,
        "electricity_opex_eur_per_year": electricity_opex_eur_per_year,
        "annual_opex_eur_per_year": annual_opex_eur_per_year,
        "annual_total_opex_eur_per_year": annual_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": (
            annualized_capex_eur_per_year + annual_opex_eur_per_year
        ),
    }


def calculate_community_battery_costs(
    n_units: int,
    annual_grid_charged_electricity_MWh: float = 0.0,
    battery_capex_per_unit_eur: float = 350000.0,
    grid_connection_cost_per_unit_eur: float = 15900.0,
    opex_per_unit_eur_per_year: float = 8600.0,
    annual_grid_tariff_per_unit_eur_per_year: float = 38275.0,
    electricity_price_eur_per_MWh: float = ELECTRICITY_PRICE_EUR_PER_MWH,
    lifetime_years: int = BATTERY_LIFETIME_YR,
    wacc: float = PROJECT_WACC,
) -> dict[str, float | int | str]:
    """Calculate annualized costs for 800 kWh / 200 kW community batteries."""
    n_units = _validate_units(n_units)
    annual_grid_charged_electricity_MWh = _validate_non_negative(
        "annual_grid_charged_electricity_MWh", annual_grid_charged_electricity_MWh
    )
    battery_capex_per_unit_eur = _validate_non_negative(
        "battery_capex_per_unit_eur", battery_capex_per_unit_eur
    )
    grid_connection_cost_per_unit_eur = _validate_non_negative(
        "grid_connection_cost_per_unit_eur", grid_connection_cost_per_unit_eur
    )
    opex_per_unit_eur_per_year = _validate_non_negative(
        "opex_per_unit_eur_per_year", opex_per_unit_eur_per_year
    )
    annual_grid_tariff_per_unit_eur_per_year = _validate_non_negative(
        "annual_grid_tariff_per_unit_eur_per_year",
        annual_grid_tariff_per_unit_eur_per_year,
    )
    electricity_price_eur_per_MWh = _validate_non_negative(
        "electricity_price_eur_per_MWh", electricity_price_eur_per_MWh
    )

    crf = capital_recovery_factor(wacc, lifetime_years)
    total_capex_eur = n_units * (
        battery_capex_per_unit_eur + grid_connection_cost_per_unit_eur
    )
    annual_battery_opex_eur_per_year = n_units * opex_per_unit_eur_per_year
    annual_grid_tariff_eur_per_year = (
        n_units * annual_grid_tariff_per_unit_eur_per_year
    )
    electricity_opex_eur_per_year = (
        electricity_price_eur_per_MWh * annual_grid_charged_electricity_MWh
    )
    fixed_opex_eur_per_year = (
        annual_battery_opex_eur_per_year + annual_grid_tariff_eur_per_year
    )
    annual_opex_eur_per_year = fixed_opex_eur_per_year + electricity_opex_eur_per_year
    annualized_capex_eur_per_year = total_capex_eur * crf

    return {
        "technology": "community_battery_800kwh",
        "n_units": n_units,
        "lifetime_years": int(lifetime_years),
        "wacc": float(wacc),
        "crf": crf,
        "battery_capex_per_unit_eur": battery_capex_per_unit_eur,
        "installation_or_grid_connection_cost_per_unit_eur": grid_connection_cost_per_unit_eur,
        "total_capex_eur": total_capex_eur,
        "annualized_capex_eur_per_year": annualized_capex_eur_per_year,
        "annual_battery_opex_eur_per_year": annual_battery_opex_eur_per_year,
        "annual_grid_tariff_eur_per_year": annual_grid_tariff_eur_per_year,
        "annual_grid_charged_electricity_MWh": annual_grid_charged_electricity_MWh,
        "electricity_price_eur_per_MWh": electricity_price_eur_per_MWh,
        "electricity_opex_eur_per_year": electricity_opex_eur_per_year,
        "fixed_opex_eur_per_year": fixed_opex_eur_per_year,
        "annual_opex_eur_per_year": annual_opex_eur_per_year,
        "annual_total_opex_eur_per_year": annual_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": (
            annualized_capex_eur_per_year + annual_opex_eur_per_year
        ),
    }


def calculate_modular_community_battery_costs(
    n_base_units: int,
    n_modules: int,
    installed_power_MW: float,
    annual_grid_charged_electricity_MWh: float = 0.0,
    max_modules_per_base_unit: int = 2,
    base_energy_MWh: float = 0.8,
    base_power_MW: float = 0.2,
    module_energy_MWh: float = 0.1,
    module_power_MW: float = 0.025,
    base_capex_eur: float = 350000.0,
    grid_connection_cost_per_base_eur: float = 15900.0,
    base_opex_eur_per_year: float = 8600.0,
    annual_grid_tariff_per_base_eur_per_year: float = 38275.0,
    modular_integration_premium: float = 0.10,
    electricity_price_eur_per_MWh: float = ELECTRICITY_PRICE_EUR_PER_MWH,
    lifetime_years: int = BATTERY_LIFETIME_YR,
    wacc: float = PROJECT_WACC,
) -> dict[str, float | int | str]:
    """Calculate costs for a modular front-of-the-meter community battery."""
    n_base_units = _validate_units(n_base_units)
    n_modules = _validate_units(n_modules)
    max_modules_per_base_unit = _validate_units(max_modules_per_base_unit)
    if n_base_units < 1:
        raise ValueError("A modular community battery requires at least one base unit.")
    if n_modules > max_modules_per_base_unit * n_base_units:
        raise ValueError("n_modules exceeds max_modules_per_base_unit * n_base_units.")

    installed_power_MW = _validate_non_negative(
        "installed_power_MW", installed_power_MW
    )
    annual_grid_charged_electricity_MWh = _validate_non_negative(
        "annual_grid_charged_electricity_MWh",
        annual_grid_charged_electricity_MWh,
    )
    base_energy_MWh = _validate_non_negative("base_energy_MWh", base_energy_MWh)
    base_power_MW = _validate_non_negative("base_power_MW", base_power_MW)
    module_energy_MWh = _validate_non_negative(
        "module_energy_MWh", module_energy_MWh
    )
    module_power_MW = _validate_non_negative(
        "module_power_MW", module_power_MW
    )
    base_capex_eur = _validate_non_negative("base_capex_eur", base_capex_eur)
    grid_connection_cost_per_base_eur = _validate_non_negative(
        "grid_connection_cost_per_base_eur",
        grid_connection_cost_per_base_eur,
    )
    base_opex_eur_per_year = _validate_non_negative(
        "base_opex_eur_per_year", base_opex_eur_per_year
    )
    annual_grid_tariff_per_base_eur_per_year = _validate_non_negative(
        "annual_grid_tariff_per_base_eur_per_year",
        annual_grid_tariff_per_base_eur_per_year,
    )
    modular_integration_premium = _validate_non_negative(
        "modular_integration_premium", modular_integration_premium
    )
    electricity_price_eur_per_MWh = _validate_non_negative(
        "electricity_price_eur_per_MWh", electricity_price_eur_per_MWh
    )
    if base_energy_MWh <= 0 or base_power_MW <= 0:
        raise ValueError("Community battery base energy and power must be positive.")

    expected_power_MW = (
        n_base_units * base_power_MW + n_modules * module_power_MW
    )
    if abs(installed_power_MW - expected_power_MW) > 1e-9:
        raise ValueError(
            "installed_power_MW is inconsistent with the selected base units and modules."
        )

    module_capex_eur = (
        (1.0 + modular_integration_premium)
        * base_capex_eur
        * module_energy_MWh
        / base_energy_MWh
    )
    module_opex_eur_per_year = (
        (1.0 + modular_integration_premium)
        * base_opex_eur_per_year
        * module_energy_MWh
        / base_energy_MWh
    )

    # Grid-connection CAPEX is linked only to full base units. Modules expand
    # an existing site and therefore do not receive a separate connection cost.
    total_capex_eur = (
        n_base_units * (base_capex_eur + grid_connection_cost_per_base_eur)
        + n_modules * module_capex_eur
    )
    base_unit_fixed_opex_eur_per_year = (
        n_base_units * base_opex_eur_per_year
    )
    module_fixed_opex_eur_per_year = (
        n_modules * module_opex_eur_per_year
    )
    # The annual grid tariff is approximated as proportional to total installed
    # power, rather than assigning a full tariff to each add-on module.
    annual_grid_tariff_eur_per_year = (
        annual_grid_tariff_per_base_eur_per_year
        * installed_power_MW
        / base_power_MW
    )
    electricity_opex_eur_per_year = (
        electricity_price_eur_per_MWh
        * annual_grid_charged_electricity_MWh
    )
    annual_opex_eur_per_year = (
        base_unit_fixed_opex_eur_per_year
        + module_fixed_opex_eur_per_year
        + annual_grid_tariff_eur_per_year
        + electricity_opex_eur_per_year
    )
    crf = capital_recovery_factor(wacc, lifetime_years)
    annualized_capex_eur_per_year = total_capex_eur * crf

    return {
        "technology": "community_battery_modular",
        "n_base_units": n_base_units,
        "n_modules": n_modules,
        "max_modules_per_base_unit": max_modules_per_base_unit,
        "base_energy_MWh": base_energy_MWh,
        "base_power_MW": base_power_MW,
        "module_energy_MWh": module_energy_MWh,
        "module_power_MW": module_power_MW,
        "modular_integration_premium": modular_integration_premium,
        "module_capex_eur": module_capex_eur,
        "module_opex_eur_per_year": module_opex_eur_per_year,
        "grid_connection_cost_per_base_eur": (
            grid_connection_cost_per_base_eur
        ),
        "installed_capacity_MW": installed_power_MW,
        "lifetime_years": int(lifetime_years),
        "wacc": float(wacc),
        "crf": crf,
        "total_capex_eur": total_capex_eur,
        "annualized_capex_eur_per_year": annualized_capex_eur_per_year,
        "base_unit_fixed_opex_eur_per_year": (
            base_unit_fixed_opex_eur_per_year
        ),
        "module_fixed_opex_eur_per_year": module_fixed_opex_eur_per_year,
        "annual_battery_opex_eur_per_year": (
            base_unit_fixed_opex_eur_per_year
            + module_fixed_opex_eur_per_year
        ),
        "annual_grid_tariff_eur_per_year": (
            annual_grid_tariff_eur_per_year
        ),
        "annual_grid_charged_electricity_MWh": (
            annual_grid_charged_electricity_MWh
        ),
        "electricity_price_eur_per_MWh": electricity_price_eur_per_MWh,
        "electricity_opex_eur_per_year": electricity_opex_eur_per_year,
        "fixed_opex_eur_per_year": (
            base_unit_fixed_opex_eur_per_year
            + module_fixed_opex_eur_per_year
            + annual_grid_tariff_eur_per_year
        ),
        "annual_opex_eur_per_year": annual_opex_eur_per_year,
        "annual_total_opex_eur_per_year": annual_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": (
            annualized_capex_eur_per_year + annual_opex_eur_per_year
        ),
    }
