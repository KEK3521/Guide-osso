"""
HT-ATES cost model based on Geerts et al. (2026).

The cost source uses two different flow/volume concepts:

* Vdot_max_m3_per_h is installed maximum injection flow capacity [m3/h].
  It is used for CAPEX and fixed OPEX.
* V_inj_ann_m3_per_year is annual injected water volume [m3/year].
  It is used for variable electricity OPEX.
"""
from __future__ import annotations

from src.config import (
    HTATES_CAPEX_FACTOR_MEUR_PER_M3H,
    HTATES_DISCOUNT_RATE,
    HTATES_ELECTRICITY_PRICE_EUR_PER_MWH,
    HTATES_ELECTRICITY_USE_KWH_PER_M3_INJECTED,
    HTATES_FIXED_OPEX_FACTOR_KEUR_PER_M3H_YR,
    HTATES_LIFETIME_YR,
)


def capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    """Return the capital recovery factor for annualising CAPEX."""
    r = float(discount_rate)
    n = int(lifetime_years)
    if n <= 0:
        raise ValueError("lifetime_years must be positive.")
    if r < 0:
        raise ValueError("discount_rate must be non-negative.")
    if r == 0:
        return 1.0 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def calculate_htates_costs(
    Vdot_max_m3_per_h: float,
    V_inj_ann_m3_per_year: float,
    capex_factor_MEUR_per_m3h: float = HTATES_CAPEX_FACTOR_MEUR_PER_M3H,
    fixed_opex_factor_kEUR_per_m3h_per_year: float = HTATES_FIXED_OPEX_FACTOR_KEUR_PER_M3H_YR,
    electricity_use_kWh_per_m3: float = HTATES_ELECTRICITY_USE_KWH_PER_M3_INJECTED,
    electricity_price_EUR_per_MWh: float = HTATES_ELECTRICITY_PRICE_EUR_PER_MWH,
    lifetime_years: int = HTATES_LIFETIME_YR,
    discount_rate: float = HTATES_DISCOUNT_RATE,
) -> dict[str, float]:
    """
    Calculate HT-ATES CAPEX, OPEX, and annualized total cost.

    CAPEX and fixed OPEX scale with installed flow capacity. Variable
    electricity OPEX scales with annual injected volume.
    """
    Vdot_max_m3_per_h = float(Vdot_max_m3_per_h)
    V_inj_ann_m3_per_year = float(V_inj_ann_m3_per_year)
    if Vdot_max_m3_per_h <= 0:
        raise ValueError("Vdot_max_m3_per_h must be positive.")
    if V_inj_ann_m3_per_year < 0:
        raise ValueError("V_inj_ann_m3_per_year must be non-negative.")

    CAPEX_HT_EUR = 1e6 * capex_factor_MEUR_per_m3h * Vdot_max_m3_per_h
    OPEX_fix_HT_EUR_per_year = (
        1e3 * fixed_opex_factor_kEUR_per_m3h_per_year * Vdot_max_m3_per_h
    )
    OPEX_var_HT_EUR_per_year = (
        V_inj_ann_m3_per_year
        * electricity_use_kWh_per_m3
        * electricity_price_EUR_per_MWh
        / 1000.0
    )
    OPEX_HT_EUR_per_year = (
        OPEX_fix_HT_EUR_per_year + OPEX_var_HT_EUR_per_year
    )
    CRF = capital_recovery_factor(discount_rate, lifetime_years)
    Cost_HT_EUR_per_year = CAPEX_HT_EUR * CRF + OPEX_HT_EUR_per_year

    return {
        "Vdot_max_m3_per_h": Vdot_max_m3_per_h,
        "V_inj_ann_m3_per_year": V_inj_ann_m3_per_year,
        "CAPEX_HT_EUR": CAPEX_HT_EUR,
        "OPEX_fix_HT_EUR_per_year": OPEX_fix_HT_EUR_per_year,
        "OPEX_var_HT_EUR_per_year": OPEX_var_HT_EUR_per_year,
        "OPEX_HT_EUR_per_year": OPEX_HT_EUR_per_year,
        "CRF": CRF,
        "Cost_HT_EUR_per_year": Cost_HT_EUR_per_year,
        "lifetime_years": float(lifetime_years),
        "discount_rate": float(discount_rate),
    }
