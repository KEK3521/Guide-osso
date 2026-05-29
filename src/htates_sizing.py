"""
HT-ATES sizing formulas.

Provides the three core calculations used in notebook 07:

1. Geological power capacity  — how much thermal power the aquifer can deliver
2. Demand-side capacity       — how much the district needs (from exceedance profile)
3. Minimum-operator sizing    — installed capacity = min(geology, demand)

All default parameters are read from src/config.py so the notebook only needs
to call these functions without repeating any numbers.
"""
from __future__ import annotations

import pandas as pd

from src.config import (
    CP_WATER,
    HTATES_COP_REF,
    HTATES_DELTA_T,
    RHO_WATER,
    WINTER_MONTHS,
)


# ---------------------------------------------------------------------------
# 1. Geological power capacity
# ---------------------------------------------------------------------------

def compute_geological_power(
    df,
    cp: float = CP_WATER,
    rho: float = RHO_WATER,
    delta_t: float = HTATES_DELTA_T,
) -> "pd.Series":
    """
    Add P_geology_MW to a ThermoGIS ATES cell DataFrame.

    P_geology [MW] = flow_rate [m³/h] × cp [J/kg/°C] × ρ [kg/m³] × ΔT [°C]
                     ─────────────────────────────────────────────────────────
                                    3600 [s/h] × 1 × 10⁶ [W → MW]

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``flow_rate`` column [m³/h].

    Returns
    -------
    pd.Series
        P_geology_MW values, same index as ``df``.
    """
    return df["flow_rate"] * cp * rho * delta_t / (3600.0 * 1e6)


# ---------------------------------------------------------------------------
# 2. Demand-side capacity
# ---------------------------------------------------------------------------

def compute_demand_capacity(
    x_imp: "pd.Series",
    timestamps: "pd.Series",
    cop_ref: float = HTATES_COP_REF,
    winter_months: list[int] = WINTER_MONTHS,
) -> tuple[float, float, int]:
    """
    Derive peak thermal power and seasonal energy needed from the district.

    P_demand [MW]  = max(X_imp) × COP_ref
    E_demand [MWh] = Σ_{t ∈ winter} X_imp,t × COP_ref × 1 h

    Parameters
    ----------
    x_imp : pd.Series
        Hourly import-side exceedance [MW], clipped at zero.
    timestamps : pd.Series
        Corresponding datetime values (used to identify winter hours).
    cop_ref : float
        Reference heat pump COP.
    winter_months : list[int]
        Month numbers that belong to the heating season.

    Returns
    -------
    P_demand : float   [MW]
    E_demand : float   [MWh]
    n_winter : int     number of winter hours in the profile
    """
    x_imp = x_imp.clip(lower=0.0)
    winter_mask = pd.to_datetime(timestamps).dt.month.isin(winter_months)

    P_demand = float(x_imp.max() * cop_ref)
    E_demand = float(x_imp[winter_mask].sum() * cop_ref)
    n_winter = int(winter_mask.sum())

    return P_demand, E_demand, n_winter


# ---------------------------------------------------------------------------
# 3. Minimum-operator sizing
# ---------------------------------------------------------------------------

def apply_min_constraint(
    p_geology: float,
    p_demand: float,
    e_geology: float,
    e_demand: float,
) -> tuple[float, float, str, str]:
    """
    Apply the minimum operator to derive installed HT-ATES capacity.

    P_th,max^HT,dis = min(P_geology, P_demand)
    E_season^HT     = min(E_geology, E_demand)

    Parameters
    ----------
    p_geology : float   geological power capacity of the best cell  [MW]
    p_demand  : float   district peak thermal demand                [MW]
    e_geology : float   geological seasonal energy of the best cell [MWh/yr]
    e_demand  : float   district seasonal thermal energy need       [MWh]

    Returns
    -------
    P_th_max  : float   installed discharge power   [MW]
    E_season  : float   installed seasonal energy   [MWh]
    P_binding : str     'geology' or 'demand'
    E_binding : str     'geology' or 'demand'
    """
    P_th_max  = min(p_geology, p_demand)
    E_season  = min(e_geology, e_demand)
    P_binding = "geology" if p_geology <= p_demand else "demand"
    E_binding = "geology" if e_geology <= e_demand else "demand"
    return P_th_max, E_season, P_binding, E_binding
