# File: src/cbs_loader.py

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import geopandas as gpd
import pandas as pd


def _validate_gpkg_path(path: str | Path) -> Path:
    """Validate that the GeoPackage path exists and has a .gpkg extension."""
    gpkg_path = Path(path).expanduser().resolve()

    if not gpkg_path.exists():
        raise FileNotFoundError(f"GeoPackage file not found: {gpkg_path}")

    if not gpkg_path.is_file():
        raise FileNotFoundError(f"Path is not a file: {gpkg_path}")

    if gpkg_path.suffix.lower() != ".gpkg":
        raise ValueError(f"Expected a .gpkg file, got: {gpkg_path.suffix}")

    return gpkg_path


def _ensure_geodataframe(gdf: gpd.GeoDataFrame) -> None:
    """Ensure the input is a GeoDataFrame."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("Expected a GeoDataFrame.")


def _dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    """Return unique string values while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _normalize_layer_name(layer: object) -> str:
    """
    Normalize a layer name returned by Fiona or Pyogrio.

    Handles:
    - 'buurten'
    - ['buurten', 'MultiPolygon']
    - ('buurten', 'MultiPolygon')
    - numpy arrays like array(['buurten', 'MultiPolygon'], dtype=object)
    """
    if isinstance(layer, str):
        return layer

    if isinstance(layer, (list, tuple)):
        if len(layer) >= 1:
            return str(layer[0])

    try:
        if hasattr(layer, "tolist"):
            converted = layer.tolist()
            if isinstance(converted, list) and len(converted) >= 1:
                return str(converted[0])
            return str(converted)
    except Exception:
        pass

    return str(layer)


def _column_lookup(columns: Iterable[str]) -> dict[str, str]:
    """Create a lowercase lookup for original column names."""
    return {str(col).strip().lower(): str(col) for col in columns}


def _first_existing_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    """Return the first matching source column from a candidate list."""
    lookup = _column_lookup(columns)
    for candidate in candidates:
        match = lookup.get(candidate.strip().lower())
        if match:
            return match
    return None


def _sample_available_values(gdf: pd.DataFrame, columns: list[str], n: int = 5) -> dict[str, list[str]]:
    """Collect a few non-null example values per column for error messages."""
    examples: dict[str, list[str]] = {}
    for col in columns:
        if col not in gdf.columns:
            continue

        values = (
            gdf[col]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .drop_duplicates()
            .head(n)
            .tolist()
        )

        if values:
            examples[col] = values

    return examples


def _build_code_search_columns(gdf: pd.DataFrame) -> list[str]:
    """Return likely code columns, standardized first."""
    explicit = [
        "area_code",
        "buurt_code",
        "wijk_code",
        "municipality_code",
        "statcode",
        "bu_code",
        "wk_code",
        "gm_code",
        "buurtcode",
        "wijkcode",
        "gemeentecode",
        "code",
    ]
    cols = list(gdf.columns)

    heuristic = [
        col for col in cols
        if any(token in str(col).strip().lower() for token in ["code", "statcode"])
    ]

    return _dedupe_preserve_order([col for col in explicit if col in cols] + heuristic)


def _build_name_search_columns(gdf: pd.DataFrame) -> list[str]:
    """Return likely name columns, standardized first."""
    explicit = [
        "area_name",
        "buurt_name",
        "wijk_name",
        "municipality_name",
        "statnaam",
        "bu_naam",
        "wk_naam",
        "gm_naam",
        "buurtnaam",
        "wijknaam",
        "gemeentenaam",
        "naam",
        "name",
    ]
    cols = list(gdf.columns)

    heuristic = [
        col for col in cols
        if any(token in str(col).strip().lower() for token in ["naam", "name"])
    ]

    return _dedupe_preserve_order([col for col in explicit if col in cols] + heuristic)


def list_gpkg_layers(path: str | Path) -> list[str]:
    """
    List layers available in a local GeoPackage.

    Parameters
    ----------
    path : str | Path
        Path to a local .gpkg file.

    Returns
    -------
    list[str]
        Available layer names.
    """
    gpkg_path = _validate_gpkg_path(path)

    raw_layers = None

    try:
        import fiona
        raw_layers = list(fiona.listlayers(str(gpkg_path)))
    except ImportError:
        try:
            from pyogrio import list_layers as pyogrio_list_layers
            raw_layers = pyogrio_list_layers(str(gpkg_path))
        except ImportError as exc:
            raise ImportError(
                "Could not list GeoPackage layers because neither 'fiona' nor 'pyogrio' "
                "is available. Install GeoPandas with its I/O dependencies."
            ) from exc

    if raw_layers is None:
        raise ValueError(f"No layers found in GeoPackage: {gpkg_path}")

    layers = [_normalize_layer_name(layer) for layer in raw_layers]
    layers = _dedupe_preserve_order(layers)

    if not layers:
        raise ValueError(f"No valid layer names found in GeoPackage: {gpkg_path}")

    print(f"GeoPackage: {gpkg_path}")
    print("Available layers:")
    for idx, layer_name in enumerate(layers, start=1):
        print(f"  {idx:>2}. {layer_name}")

    return layers


def load_cbs_geometry_local(path: str | Path, layer: str | None = None) -> gpd.GeoDataFrame:
    """
    Load a selected layer from a local CBS/PDOK GeoPackage into a GeoDataFrame.

    Parameters
    ----------
    path : str | Path
        Path to a local .gpkg file.
    layer : str | None, default None
        Layer name to load. If None, available layers are listed and a clear error is raised.

    Returns
    -------
    geopandas.GeoDataFrame
        Loaded geometry layer.
    """
    gpkg_path = _validate_gpkg_path(path)
    available_layers = list_gpkg_layers(gpkg_path)

    if layer is None:
        raise ValueError(
            "No layer selected. Please provide a layer name, for example:\n"
            f"  load_cbs_geometry_local(path, layer='{available_layers[0]}')"
        )

    layer_name = _normalize_layer_name(layer)

    if layer_name not in available_layers:
        raise ValueError(
            f"Layer '{layer_name}' not found in {gpkg_path.name}. "
            f"Available layers: {available_layers}"
        )

    try:
        gdf = gpd.read_file(gpkg_path, layer=layer_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load layer '{layer_name}' from GeoPackage: {gpkg_path}"
        ) from exc

    print(f"Loaded layer: {layer_name}")
    print(f"Rows: {len(gdf):,}")
    print(f"CRS: {gdf.crs}")
    print(f"First columns: {list(gdf.columns[:10])}")

    return gdf


def load_cbs_geometry_api(year: int = 2024, layer: str = "buurten") -> gpd.GeoDataFrame:
    """
    Placeholder for future PDOK OGC API loading.

    This function will later load CBS Wijken en Buurten geometry directly from the
    PDOK OGC API, so the model can switch between local-file and API-based loading
    without changing downstream code.
    """
    raise NotImplementedError(
        "API loading is not implemented yet. Use load_cbs_geometry_local(...) for now."
    )


def standardize_cbs_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Add standardized CBS/model column aliases without discarding original columns.
    """
    _ensure_geodataframe(gdf)

    out = gdf.copy()

    if out.geometry.name != "geometry":
        out = out.rename_geometry("geometry")

    source_candidates = {
        "municipality_code": ["municipality_code", "gm_code", "gemeentecode", "gemeente_code"],
        "municipality_name": ["municipality_name", "gm_naam", "gemeentenaam", "gemeente_naam"],
        "wijk_code": ["wijk_code", "wk_code", "wijkcode"],
        "wijk_name": ["wijk_name", "wk_naam", "wijknaam"],
        "buurt_code": ["buurt_code", "bu_code", "buurtcode"],
        "buurt_name": ["buurt_name", "bu_naam", "buurtnaam"],
    }

    found_mappings: dict[str, str] = {}

    for target_col, candidates in source_candidates.items():
        source_col = _first_existing_column(out.columns, candidates)
        if source_col:
            found_mappings[target_col] = source_col
            if target_col not in out.columns:
                out[target_col] = out[source_col]

    for source in ["buurt_code", "wijk_code", "municipality_code", "statcode", "code"]:
        if source in out.columns and "area_code" not in out.columns:
            out["area_code"] = out[source]
            break

    for source in ["buurt_name", "wijk_name", "municipality_name", "statnaam", "naam", "name"]:
        if source in out.columns and "area_name" not in out.columns:
            out["area_name"] = out[source]
            break

    print("Standardization summary:")
    if found_mappings:
        for target, source in found_mappings.items():
            print(f"  {target} <- {source}")
    else:
        print("  No known CBS code/name columns were recognized.")

    missing_important = [col for col in ["area_code", "area_name"] if col not in out.columns]
    if missing_important:
        print(f"Warning: missing important standardized columns: {missing_important}")

    return out


def inspect_cbs_columns(gdf: gpd.GeoDataFrame, max_columns: int = 100) -> pd.DataFrame:
    """
    Print available columns clearly and return a DataFrame with names and dtypes.
    """
    _ensure_geodataframe(gdf)

    overview = pd.DataFrame(
        {
            "column_name": list(gdf.columns),
            "dtype": [str(dtype) for dtype in gdf.dtypes],
        }
    )

    n_total = len(overview)
    n_show = min(max_columns, n_total)

    print(f"Available columns ({n_total} total):")
    for idx, row in overview.head(n_show).iterrows():
        print(f"  {idx + 1:>3}. {row['column_name']} ({row['dtype']})")

    if n_total > n_show:
        print(f"... {n_total - n_show} more columns not shown.")

    return overview


def select_area(
    gdf: gpd.GeoDataFrame,
    area_code: str | None = None,
    area_name: str | None = None,
    exact: bool = True,
) -> gpd.GeoDataFrame:
    """
    Select one area by code or name.
    """
    _ensure_geodataframe(gdf)

    if not area_code and not area_name:
        raise ValueError("Provide either area_code or area_name.")

    mask = pd.Series(True, index=gdf.index, dtype=bool)

    code_columns = _build_code_search_columns(gdf)
    name_columns = _build_name_search_columns(gdf)

    if area_code:
        if not code_columns:
            raise ValueError("No code-like columns were found to search in.")

        code_mask = pd.Series(False, index=gdf.index, dtype=bool)
        for col in code_columns:
            values = gdf[col].astype("string").str.strip()
            if exact:
                code_mask |= values.str.casefold() == str(area_code).strip().casefold()
            else:
                code_mask |= values.str.casefold().str.contains(str(area_code).strip().casefold(), na=False)
        mask &= code_mask

    if area_name:
        if not name_columns:
            raise ValueError("No name-like columns were found to search in.")

        name_mask = pd.Series(False, index=gdf.index, dtype=bool)
        for col in name_columns:
            values = gdf[col].astype("string").str.strip()
            if exact:
                name_mask |= values.str.casefold() == str(area_name).strip().casefold()
            else:
                name_mask |= values.str.casefold().str.contains(str(area_name).strip().casefold(), na=False)
        mask &= name_mask

    matches = gdf.loc[mask].copy()

    display_columns = [
        col for col in [
            "area_code",
            "area_name",
            "buurt_code",
            "buurt_name",
            "wijk_code",
            "wijk_name",
            "municipality_code",
            "municipality_name",
            "statcode",
            "statnaam",
            "bu_code",
            "bu_naam",
            "wk_code",
            "wk_naam",
            "gm_code",
            "gm_naam",
        ]
        if col in gdf.columns
    ]

    if matches.empty:
        code_examples = _sample_available_values(gdf, code_columns[:4], n=5)
        name_examples = _sample_available_values(gdf, name_columns[:4], n=5)
        raise ValueError(
            "No area matched the selection.\n"
            f"Search input: area_code={area_code!r}, area_name={area_name!r}, exact={exact}\n"
            f"Example codes: {code_examples}\n"
            f"Example names: {name_examples}"
        )

    if len(matches) > 1:
        preview = matches[display_columns].head(20).to_string(index=False) if display_columns else matches.head(20).to_string(index=False)
        raise ValueError(
            "Selection returned multiple matches. Refine the query.\n"
            f"Search input: area_code={area_code!r}, area_name={area_name!r}, exact={exact}\n"
            f"Matching rows:\n{preview}"
        )

    print("Selected 1 area:")
    if display_columns:
        print(matches[display_columns].to_string(index=False))

    return matches


def save_processed_geometry(gdf: gpd.GeoDataFrame, output_path: str | Path) -> None:
    """
    Save a processed GeoDataFrame to GeoPackage or GeoJSON.
    """
    _ensure_geodataframe(gdf)

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()

    try:
        if suffix == ".gpkg":
            gdf.to_file(path, layer=path.stem, driver="GPKG", index=False)
        elif suffix in {".geojson", ".json"}:
            gdf.to_file(path, driver="GeoJSON", index=False)
        else:
            raise ValueError(
                f"Unsupported output format: {suffix}. Use .gpkg, .geojson, or .json."
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to save processed geometry to: {path}") from exc

    print(f"Saved processed geometry to: {path}")
