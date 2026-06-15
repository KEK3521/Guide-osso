from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_YEAR = 2024
REGION_LEVEL = "buurt"

# Target buurt for analysis. Format: "BU19631000".
SELECTED_AREA_CODE: str | None = "BU19631000"

# Reference percentile used for baseline import/export grid limits.
# Example: 0.95 means import/export exceedance is calculated above the P95 level.
EXCEEDANCE_REFERENCE_PERCENTILE: float = 0.95

# PV capacity-factor profile: which weather to use for the hourly PV shape.
#   None   -> PVGIS MULTI-YEAR AVERAGE (2005-2020) = a representative "typical
#             year". This is the default and what the model used before.
#   <int>  -> a SINGLE historical year, e.g. 2018 for a sunny year or 2017 for a
#             duller one, to test how much the results depend on the weather.
#             The chosen year's irradiance is mapped onto the model-year calendar
#             so it still lines up with the demand profile. Valid range is roughly
#             2005-2020 (PVGIS hourly radiation coverage).
PV_PROFILE_YEAR: int | None = None

# HT-ATES variable to map in notebook 04.
# Options: 'power', 'thermal_efficiency', 'energy_produced', 'energy_stored',
#          'flow_rate', 'depth', 'temperature', 'thickness', 'permeability',
#          'porosity'
HTATES_PLOT_COLUMN: str = "energy_stored"

RAW_DATA_DIR       = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_TABLES_DIR  = PROJECT_ROOT / "outputs" / "tables"
OUTPUT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
INPUTS_DIR         = PROJECT_ROOT / "inputs"

KWB_MODEL_INPUTS_CSV = PROCESSED_DATA_DIR / "cbs_kwb_2024_model_inputs.csv"
KWB_MODEL_INPUTS_GPKG = PROCESSED_DATA_DIR / "cbs_buurten_2024_model_inputs.gpkg"
HOME_BATTERY_PARAMETERS_CSV = INPUTS_DIR / "home_battery_5kwh_parameters.csv"
COMMUNITY_BATTERY_PARAMETERS_CSV = INPUTS_DIR / "community_battery_800kwh_parameters.csv"

# A community battery base unit can be expanded with this many 100 kWh /
# 25 kW modules. Change this value to test a different modularity constraint.
COMMUNITY_BATTERY_MAX_MODULES_PER_BASE_UNIT: int = 2

# Behind-the-meter home batteries are not assumed to be fully controllable by
# the aggregator. The remaining 35% is reserved for household self-consumption,
# user preferences, and uncertain availability. Community batteries use 100%.
HOME_BATTERY_AGGREGATOR_AVAILABLE_FRACTION: float = 0.65

# Profile inputs used by notebook 05. KWB should come from the processed project
# model-input file above; these raw CSVs provide the external archetype, load,
# PV, and coordinate tables that are not part of the processed KWB table.
DWELLING_ENERGY_BY_TYPE_CSV = RAW_DATA_DIR / "ENERGY_dwelling_type_2024.csv"
NEDU_LOADPROFILES_CSV = RAW_DATA_DIR / "LOADPROFILES_2024.csv"
PV_INSTALLED_2022_CSV = RAW_DATA_DIR / "PVinstalled_2022.csv"
PV_MUNICIPAL_2024_CSV = RAW_DATA_DIR / "PVmunicipal_2024.csv"
BUURT_COORDINATES_CSV = RAW_DATA_DIR / "buurt_coordinates.csv"

# Used only for maps around the selected district. EPSG:28992 uses metres.
MAP_CONTEXT_BUFFER_METERS = 1_000

# ---------------------------------------------------------------------------
# CBS buurten
# ---------------------------------------------------------------------------

# Local CBS buurten GeoPackage (Wijk- en buurtkaart 2024).
# Download from: https://www.cbs.nl/nl-nl/dossier/nederland-regionaal/
#                geografische-data/wijk-en-buurtkaart
# Place the file at the path below before running the notebooks.
CBS_BUURTEN_GPKG = RAW_DATA_DIR / "WijkBuurtkaart_2024_v2" / "wijkenbuurten_2024_v2.gpkg"
KWB_CLEANED_CSV = RAW_DATA_DIR / f"KWB_cleaned_{MODEL_YEAR}.csv"

# ---------------------------------------------------------------------------
# ThermoGIS HT-ATES
# ---------------------------------------------------------------------------

THERMOGIS_RAW_DIR = RAW_DATA_DIR / "ThermoGIS_grids_2_5_1"

# Pre-computed HT-ATES grids (Brussels Sand Mb, Paleogene).
THERMOGIS_ATES_DIR = (
    THERMOGIS_RAW_DIR / "2_Paleogene" / "Brussels Sand Mb (NLDOBR)" / "ATES"
)

# Heat Pump grids (optional — notebook 07 falls back to ATES power if absent).
THERMOGIS_HP_DIR = (
    THERMOGIS_RAW_DIR / "2_Paleogene" / "Brussels Sand Mb (NLDOBR)" / "HP"
)

# Output GeoPackage for processed results.
THERMOGIS_PROCESSED_GPKG = PROCESSED_DATA_DIR / "thermogis_results.gpkg"

# ---------------------------------------------------------------------------
# HT-ATES sizing parameters
# ---------------------------------------------------------------------------

CP_WATER: float   = 4_186.0   # J / (kg · °C)  specific heat of water
RHO_WATER: float  = 1_000.0   # kg / m³         water density

HTATES_T_INJ: float   = 80.0   # °C  hot-side injection temperature
HTATES_T_RET: float   = 30.0   # °C  cold-side return temperature
HTATES_DELTA_T: float = HTATES_T_INJ - HTATES_T_RET   # °C  temperature swing

HTATES_COP_REF: float  = 3.0   # −   reference COP (displaced residential HP, discharge side)
HTATES_COP_CH: float   = 2.75  # −   charging COP (HP injecting at 80 °C, charge side)
HTATES_BUFFER_M: float = 2_000  # m   spatial clip buffer around buurt boundary

WINTER_MONTHS: list[int] = [10, 11, 12, 1, 2, 3]   # heating season

# ---------------------------------------------------------------------------
# Processed artefacts used by notebook 07
# ---------------------------------------------------------------------------

BASELINE_EXCEEDANCE_CSV = PROCESSED_DATA_DIR / "baseline_exceedance_profile.csv"

# ---------------------------------------------------------------------------
# Technology cost model parameters
# ---------------------------------------------------------------------------

# Shared cost assumptions from the report cost model.
PROJECT_WACC: float = 0.10
ELECTRICITY_PRICE_EUR_PER_MWH: float = 80.0

# ThermoGIS HT-ATES economic model.
HTATES_LIFETIME_YR: int = 30
HTATES_N_WELLS: int = 2
HTATES_BASE_CAPEX_EUR: float = 1_100_000.0
HTATES_VARIABLE_CAPEX_EUR_PER_KW: float = 25.0
HTATES_CONTINGENCY_FRACTION: float = 0.25
HTATES_OPEX_BASE_EUR_PER_YEAR: float = 70_000.0
HTATES_OPEX_EUR_PER_KW_PER_YEAR: float = 6.8
# Annual thermal energy moved per unit of auxiliary groundwater-pump electricity.
# Base case is the midpoint of the 30-40 MWhth/MWhe IEA DHC ATES guidance range.
HTATES_PUMP_THERMAL_TO_ELECTRICITY_RATIO: float = 35.0

# Battery cost model.
BATTERY_LIFETIME_YR: int = 15
