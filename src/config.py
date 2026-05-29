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

# Output GeoPackage for processed results.
THERMOGIS_PROCESSED_GPKG = PROCESSED_DATA_DIR / "thermogis_results.gpkg"
