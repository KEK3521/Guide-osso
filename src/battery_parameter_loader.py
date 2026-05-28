from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_BATTERY_PARAMETERS: dict[str, float] = {
    "eta_charge": 0.95,
    "eta_discharge": 0.95,
    "soc_min_fraction": 0.0,
    "soc_max_fraction": 1.0,
    "soc_initial_fraction": 0.5,
    "dispatch_horizon_h": 48.0,
    "timestep_h": 1.0,
}


def _as_float(value: Any) -> float | None:
    """Parse numeric CSV cells, returning None for blank or text assumptions."""
    if pd.isna(value):
        return None
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_unit(unit: Any) -> str:
    """Return a lowercase unit string without surrounding whitespace."""
    if pd.isna(unit):
        return ""
    return str(unit).strip().lower()


def _find_value(
    table: pd.DataFrame,
    symbols: list[str],
    preferred_units: list[str] | None = None,
) -> tuple[float | None, str | None]:
    """Find the first numeric value matching one of the requested symbols."""
    preferred_units = [unit.lower() for unit in (preferred_units or [])]
    symbol_lookup = {symbol.lower() for symbol in symbols}
    matches = table[table["symbol"].str.lower().isin(symbol_lookup)].copy()
    if matches.empty:
        return None, None

    if preferred_units:
        preferred = matches[matches["unit"].str.lower().isin(preferred_units)]
        if not preferred.empty:
            matches = preferred

    for _, row in matches.iterrows():
        value = _as_float(row["value"])
        if value is not None:
            return value, _normalize_unit(row["unit"])
    return None, None


def _convert_energy_to_mwh(value: float, unit: str | None) -> float:
    """Convert kWh/MWh energy capacity to MWh."""
    unit = (unit or "").lower()
    if unit == "kwh":
        return value / 1000.0
    return value


def _convert_power_to_mw(value: float, unit: str | None) -> float:
    """Convert kW/MW power capacity to MW."""
    unit = (unit or "").lower()
    if unit == "kw":
        return value / 1000.0
    return value


def _convert_soc_to_fraction(value: float, unit: str | None) -> float:
    """Convert SOC values such as 50 % to 0.5."""
    unit = (unit or "").lower()
    if unit == "%" or value > 1.0:
        return value / 100.0
    return value


def load_battery_parameters(csv_path: str | Path) -> dict[str, Any]:
    """
    Load technical and economic battery parameters from a project CSV file.

    The CSVs are written as human-readable assumption tables. This loader keeps
    that format but extracts standardized fields used by the dispatch and sizing
    model. Missing dispatch values fall back to documented model defaults.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Battery parameter CSV not found: {path}")

    table = pd.read_csv(path)
    required = {"symbol", "value", "unit"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Battery parameter CSV is missing columns: {sorted(missing)}")

    table = table.copy()
    table["symbol"] = table["symbol"].astype(str).str.strip()
    table["unit"] = table["unit"].astype(str).str.strip()

    energy_value, energy_unit = _find_value(table, ["E_hh", "E_CB"], preferred_units=["MWh"])
    power_value, power_unit = _find_value(table, ["P_hh", "P_CB"], preferred_units=["MW"])
    if energy_value is None:
        raise ValueError(f"Could not find unit energy capacity in {path}")
    if power_value is None:
        raise ValueError(f"Could not find unit power capacity in {path}")

    eta_charge, _ = _find_value(table, ["eta_c"])
    eta_discharge, _ = _find_value(table, ["eta_d"])
    eta_roundtrip, _ = _find_value(table, ["eta_rt"])
    soc_min, soc_min_unit = _find_value(table, ["SOC_min"])
    soc_max, soc_max_unit = _find_value(table, ["SOC_max"])
    soc_initial, soc_initial_unit = _find_value(table, ["SOC_0"])
    horizon, _ = _find_value(table, ["H"])
    timestep, _ = _find_value(table, ["Delta t"])
    capex, _ = _find_value(table, ["C_total", "C_bat"])
    opex, _ = _find_value(table, ["OPEX_ann"])
    lifetime, _ = _find_value(table, ["n"])

    params: dict[str, Any] = {
        "source_path": path,
        "technology": path.stem.replace("_parameters", ""),
        "unit_energy_MWh": _convert_energy_to_mwh(energy_value, energy_unit),
        "unit_power_MW": _convert_power_to_mw(power_value, power_unit),
        "eta_charge": eta_charge if eta_charge is not None else DEFAULT_BATTERY_PARAMETERS["eta_charge"],
        "eta_discharge": eta_discharge
        if eta_discharge is not None
        else DEFAULT_BATTERY_PARAMETERS["eta_discharge"],
        "roundtrip_efficiency": eta_roundtrip,
        "soc_min_fraction": _convert_soc_to_fraction(soc_min, soc_min_unit)
        if soc_min is not None
        else DEFAULT_BATTERY_PARAMETERS["soc_min_fraction"],
        "soc_max_fraction": _convert_soc_to_fraction(soc_max, soc_max_unit)
        if soc_max is not None
        else DEFAULT_BATTERY_PARAMETERS["soc_max_fraction"],
        "soc_initial_fraction": _convert_soc_to_fraction(soc_initial, soc_initial_unit)
        if soc_initial is not None
        else DEFAULT_BATTERY_PARAMETERS["soc_initial_fraction"],
        "dispatch_horizon_h": horizon
        if horizon is not None
        else DEFAULT_BATTERY_PARAMETERS["dispatch_horizon_h"],
        "timestep_h": timestep if timestep is not None else DEFAULT_BATTERY_PARAMETERS["timestep_h"],
        "capex_EUR_per_unit": capex,
        "opex_EUR_per_year_per_unit": opex,
        "lifetime_years": lifetime,
        "raw_table": table,
    }

    if params["unit_energy_MWh"] <= 0:
        raise ValueError("Battery unit energy capacity must be positive.")
    if params["unit_power_MW"] <= 0:
        raise ValueError("Battery unit power capacity must be positive.")
    if not 0 <= params["soc_min_fraction"] <= params["soc_max_fraction"] <= 1:
        raise ValueError("SOC limits must satisfy 0 <= SOC_min <= SOC_max <= 1.")
    if not params["soc_min_fraction"] <= params["soc_initial_fraction"] <= params["soc_max_fraction"]:
        raise ValueError("Initial SOC must lie between SOC_min and SOC_max.")

    return params
