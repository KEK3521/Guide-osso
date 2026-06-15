"""
ThermoGIS HT-ATES CAPEX and OPEX cost model.

The report cost model uses well depth and installed thermal capacity as the
main HT-ATES cost drivers. It no longer uses the older flow-capacity cost
factor as the active cost model.
"""
from __future__ import annotations

from src.config import (
    ELECTRICITY_PRICE_EUR_PER_MWH,
    HTATES_BASE_CAPEX_EUR,
    HTATES_CONTINGENCY_FRACTION,
    HTATES_LIFETIME_YR,
    HTATES_N_WELLS,
    HTATES_OPEX_BASE_EUR_PER_YEAR,
    HTATES_OPEX_EUR_PER_KW_PER_YEAR,
    HTATES_PUMP_THERMAL_TO_ELECTRICITY_RATIO,
    HTATES_VARIABLE_CAPEX_EUR_PER_KW,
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


def estimate_htates_auxiliary_pump_electricity(
    annual_charged_thermal_MWh: float,
    annual_discharged_thermal_MWh: float,
    thermal_to_pump_electricity_ratio: float = (
        HTATES_PUMP_THERMAL_TO_ELECTRICITY_RATIO
    ),
) -> dict[str, float]:
    """Estimate auxiliary pump electricity from annual thermal energy moved."""
    annual_charged_thermal_MWh = _validate_non_negative(
        "annual_charged_thermal_MWh", annual_charged_thermal_MWh
    )
    annual_discharged_thermal_MWh = _validate_non_negative(
        "annual_discharged_thermal_MWh", annual_discharged_thermal_MWh
    )
    thermal_to_pump_electricity_ratio = float(
        thermal_to_pump_electricity_ratio
    )
    if thermal_to_pump_electricity_ratio <= 0:
        raise ValueError(
            "thermal_to_pump_electricity_ratio must be positive."
        )

    annual_thermal_energy_moved_MWh = (
        annual_charged_thermal_MWh + annual_discharged_thermal_MWh
    )
    annual_pump_electricity_MWh = (
        annual_thermal_energy_moved_MWh
        / thermal_to_pump_electricity_ratio
    )
    return {
        "annual_charged_thermal_MWh": annual_charged_thermal_MWh,
        "annual_discharged_thermal_MWh": annual_discharged_thermal_MWh,
        "annual_thermal_energy_moved_MWh": annual_thermal_energy_moved_MWh,
        "thermal_to_pump_electricity_ratio_MWhth_per_MWhe": (
            thermal_to_pump_electricity_ratio
        ),
        "annual_pump_electricity_MWh": annual_pump_electricity_MWh,
    }


def calculate_htates_costs_thermogis(
    well_depth_m: float,
    installed_capacity_MW: float,
    annual_pump_electricity_MWh: float = 0.0,
    n_wells: int = HTATES_N_WELLS,
    base_capex_eur: float = HTATES_BASE_CAPEX_EUR,
    variable_capex_eur_per_kW: float = HTATES_VARIABLE_CAPEX_EUR_PER_KW,
    contingency_fraction: float = HTATES_CONTINGENCY_FRACTION,
    opex_base_eur_per_year: float = HTATES_OPEX_BASE_EUR_PER_YEAR,
    opex_eur_per_kW_per_year: float = HTATES_OPEX_EUR_PER_KW_PER_YEAR,
    electricity_price_eur_per_MWh: float = ELECTRICITY_PRICE_EUR_PER_MWH,
    lifetime_years: int = HTATES_LIFETIME_YR,
    wacc: float = PROJECT_WACC,
) -> dict[str, float | int | str]:
    """
    Calculate annualized HT-ATES costs with the ThermoGIS economic model.

    Parameters
    ----------
    well_depth_m:
        HT-ATES well depth [m].
    installed_capacity_MW:
        Installed HT-ATES thermal capacity from the sizing model [MW].
    annual_pump_electricity_MWh:
        Annual auxiliary groundwater-pump electricity consumption [MWh/year].
        Charging heat-pump electricity is not included in this term.
    """
    well_depth_m = float(well_depth_m)
    installed_capacity_MW = _validate_non_negative(
        "installed_capacity_MW", installed_capacity_MW
    )
    annual_pump_electricity_MWh = _validate_non_negative(
        "annual_pump_electricity_MWh", annual_pump_electricity_MWh
    )
    base_capex_eur = _validate_non_negative("base_capex_eur", base_capex_eur)
    variable_capex_eur_per_kW = _validate_non_negative(
        "variable_capex_eur_per_kW", variable_capex_eur_per_kW
    )
    contingency_fraction = _validate_non_negative(
        "contingency_fraction", contingency_fraction
    )
    opex_base_eur_per_year = _validate_non_negative(
        "opex_base_eur_per_year", opex_base_eur_per_year
    )
    opex_eur_per_kW_per_year = _validate_non_negative(
        "opex_eur_per_kW_per_year", opex_eur_per_kW_per_year
    )
    electricity_price_eur_per_MWh = _validate_non_negative(
        "electricity_price_eur_per_MWh", electricity_price_eur_per_MWh
    )

    if well_depth_m <= 0:
        raise ValueError("well_depth_m must be positive.")
    if int(n_wells) <= 0:
        raise ValueError("n_wells must be positive.")

    crf = capital_recovery_factor(wacc, lifetime_years)
    installed_capacity_kW = 1000.0 * installed_capacity_MW

    capex_well_per_well_eur = (
        100_000.0 + 1000.0 * well_depth_m + 0.3 * well_depth_m**2
    )
    capex_wells_eur = int(n_wells) * capex_well_per_well_eur
    capex_variable_eur = variable_capex_eur_per_kW * installed_capacity_kW
    capex_raw_eur = capex_wells_eur + base_capex_eur + capex_variable_eur
    capex_contingency_eur = capex_raw_eur * contingency_fraction
    total_capex_eur = capex_raw_eur + capex_contingency_eur

    fixed_opex_eur_per_year = (
        opex_base_eur_per_year + opex_eur_per_kW_per_year * installed_capacity_kW
    )
    electricity_opex_eur_per_year = (
        electricity_price_eur_per_MWh * annual_pump_electricity_MWh
    )
    annual_opex_eur_per_year = (
        fixed_opex_eur_per_year + electricity_opex_eur_per_year
    )
    annualized_capex_eur_per_year = total_capex_eur * crf
    total_annualized_cost_eur_per_year = (
        annualized_capex_eur_per_year + annual_opex_eur_per_year
    )

    return {
        "technology": "htates",
        "well_depth_m": well_depth_m,
        "installed_capacity_MW": installed_capacity_MW,
        "installed_capacity_kW": installed_capacity_kW,
        "annual_pump_electricity_MWh": annual_pump_electricity_MWh,
        "n_wells": int(n_wells),
        "lifetime_years": int(lifetime_years),
        "wacc": float(wacc),
        "crf": crf,
        "capex_well_per_well_eur": capex_well_per_well_eur,
        "capex_wells_eur": capex_wells_eur,
        "capex_base_eur": base_capex_eur,
        "capex_variable_eur": capex_variable_eur,
        "capex_raw_eur": capex_raw_eur,
        "capex_contingency_eur": capex_contingency_eur,
        "total_capex_eur": total_capex_eur,
        "annualized_capex_eur_per_year": annualized_capex_eur_per_year,
        "fixed_opex_eur_per_year": fixed_opex_eur_per_year,
        "electricity_opex_eur_per_year": electricity_opex_eur_per_year,
        "annual_opex_eur_per_year": annual_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": total_annualized_cost_eur_per_year,
        "electricity_price_eur_per_MWh": electricity_price_eur_per_MWh,
    }
