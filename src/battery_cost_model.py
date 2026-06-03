"""
Battery CAPEX/OPEX cost model.

The battery sizing model returns the required number of units. This module
turns those unit counts into annualized costs using the framework from the
project report:

CRF = r * (1 + r)^n / ((1 + r)^n - 1)
CAPEX_ann = CAPEX * CRF
Cost_ann = CAPEX_ann + OPEX_ann
"""
from __future__ import annotations

from typing import Any


def _validate_non_negative(value: float, name: str) -> float:
    """Return ``value`` as float after checking it is non-negative."""
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _validate_units(n_units: int | float) -> int:
    """Validate and return an integer battery unit count."""
    if float(n_units) < 0:
        raise ValueError("n_units must be non-negative.")
    if int(n_units) != float(n_units):
        raise ValueError("n_units must be an integer unit count.")
    return int(n_units)


def capital_recovery_factor(r: float, n: int) -> float:
    """
    Calculate the capital recovery factor.

    Parameters
    ----------
    r : float
        WACC / discount rate as a decimal. For example, 10% is 0.10.
    n : int
        Asset lifetime in years.
    """
    r = float(r)
    n = int(n)
    if not 0 <= r <= 1:
        raise ValueError("WACC must be between 0 and 1.")
    if n <= 0:
        raise ValueError("Lifetime must be positive.")
    if r == 0:
        return 1.0 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def calculate_home_battery_costs(
    n_units: int | float,
    battery_capex_per_unit_eur: float = 4_000,
    installation_cost_per_unit_eur: float = 1_000,
    opex_per_unit_eur_per_year: float = 40,
    lifetime_years: int = 15,
    wacc: float = 0.10,
) -> dict[str, Any]:
    """
    Calculate annualized costs for aggregated 5 kWh / 2.5 kW home batteries.

    Home batteries are assumed to operate behind existing household
    connections, so no separate grid tariff is included in the base case.
    """
    n_units = _validate_units(n_units)
    battery_capex_per_unit_eur = _validate_non_negative(
        battery_capex_per_unit_eur, "battery_capex_per_unit_eur"
    )
    installation_cost_per_unit_eur = _validate_non_negative(
        installation_cost_per_unit_eur, "installation_cost_per_unit_eur"
    )
    opex_per_unit_eur_per_year = _validate_non_negative(
        opex_per_unit_eur_per_year, "opex_per_unit_eur_per_year"
    )
    crf = capital_recovery_factor(wacc, lifetime_years)

    total_capex_eur = n_units * (
        battery_capex_per_unit_eur + installation_cost_per_unit_eur
    )
    annual_battery_opex_eur_per_year = n_units * opex_per_unit_eur_per_year
    annual_grid_tariff_eur_per_year = 0.0
    annual_opex_eur_per_year = (
        annual_battery_opex_eur_per_year + annual_grid_tariff_eur_per_year
    )
    annualized_capex_eur_per_year = total_capex_eur * crf
    total_annualized_cost_eur_per_year = (
        annualized_capex_eur_per_year + annual_opex_eur_per_year
    )

    return {
        "technology": "aggregated_home_battery_5kwh",
        "n_units": n_units,
        "lifetime_years": int(lifetime_years),
        "wacc": float(wacc),
        "crf": crf,
        "battery_capex_per_unit_eur": battery_capex_per_unit_eur,
        "installation_or_grid_connection_cost_per_unit_eur": installation_cost_per_unit_eur,
        "total_capex_eur": total_capex_eur,
        "annualized_capex_eur_per_year": annualized_capex_eur_per_year,
        "annual_battery_opex_eur_per_year": annual_battery_opex_eur_per_year,
        "annual_grid_tariff_eur_per_year": annual_grid_tariff_eur_per_year,
        "annual_opex_eur_per_year": annual_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": total_annualized_cost_eur_per_year,
    }


def calculate_community_battery_costs(
    n_units: int | float,
    battery_capex_per_unit_eur: float = 350_000,
    grid_connection_cost_per_unit_eur: float = 15_900,
    opex_per_unit_eur_per_year: float = 8_600,
    annual_grid_tariff_per_unit_eur_per_year: float = 38_275,
    lifetime_years: int = 15,
    wacc: float = 0.10,
) -> dict[str, Any]:
    """
    Calculate annualized costs for 800 kWh / 200 kW community batteries.

    The community battery is a front-of-the-meter asset. The one-time grid
    connection cost is included in CAPEX and the annual grid tariff is included
    in annual OPEX.
    """
    n_units = _validate_units(n_units)
    battery_capex_per_unit_eur = _validate_non_negative(
        battery_capex_per_unit_eur, "battery_capex_per_unit_eur"
    )
    grid_connection_cost_per_unit_eur = _validate_non_negative(
        grid_connection_cost_per_unit_eur, "grid_connection_cost_per_unit_eur"
    )
    opex_per_unit_eur_per_year = _validate_non_negative(
        opex_per_unit_eur_per_year, "opex_per_unit_eur_per_year"
    )
    annual_grid_tariff_per_unit_eur_per_year = _validate_non_negative(
        annual_grid_tariff_per_unit_eur_per_year,
        "annual_grid_tariff_per_unit_eur_per_year",
    )
    crf = capital_recovery_factor(wacc, lifetime_years)

    total_capex_eur = n_units * (
        battery_capex_per_unit_eur + grid_connection_cost_per_unit_eur
    )
    annual_battery_opex_eur_per_year = n_units * opex_per_unit_eur_per_year
    annual_grid_tariff_eur_per_year = (
        n_units * annual_grid_tariff_per_unit_eur_per_year
    )
    annual_total_opex_eur_per_year = (
        annual_battery_opex_eur_per_year + annual_grid_tariff_eur_per_year
    )
    annualized_capex_eur_per_year = total_capex_eur * crf
    total_annualized_cost_eur_per_year = (
        annualized_capex_eur_per_year + annual_total_opex_eur_per_year
    )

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
        "annual_total_opex_eur_per_year": annual_total_opex_eur_per_year,
        "annual_opex_eur_per_year": annual_total_opex_eur_per_year,
        "total_annualized_cost_eur_per_year": total_annualized_cost_eur_per_year,
    }
