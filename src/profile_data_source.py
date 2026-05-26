from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def _normalize_zip_name(name: str) -> str:
    """Normalize zip member names so matching works across Windows/macOS paths."""
    return name.replace("\\", "/").strip("/")


def _candidate_paths(source: Path, relative_path: str | Path) -> list[Path]:
    """Return likely locations for a file inside an extracted data-profile folder."""
    rel = Path(relative_path)
    return [
        source / rel,
        source / "data profielen" / rel,
        source / rel.name,
    ]


def read_csv_from_source(
    data_source: str | Path,
    relative_path: str | Path,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """
    Read a CSV from either an extracted folder or a zip file.

    Parameters
    ----------
    data_source:
        Path to an extracted ``data profielen`` folder, its parent folder, or
        the original ``data profielen.zip`` file.
    relative_path:
        Path inside the group member data folder, for example
        ``datasets/LOADPROFILES_2024.csv``.
    read_csv_kwargs:
        Extra keyword arguments passed to ``pandas.read_csv``.
    """
    source = Path(data_source).expanduser().resolve()
    rel = _normalize_zip_name(str(relative_path))

    if not source.exists():
        raise FileNotFoundError(f"Data source not found: {source}")

    if source.is_dir():
        for candidate in _candidate_paths(source, rel):
            if candidate.exists():
                return pd.read_csv(candidate, **read_csv_kwargs)
        raise FileNotFoundError(
            f"Could not find '{rel}' inside extracted data source: {source}"
        )

    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            names = [_normalize_zip_name(name) for name in archive.namelist()]
            matches = [name for name in names if name.endswith(rel)]
            if not matches:
                raise FileNotFoundError(f"Could not find '{rel}' inside zip: {source}")
            with archive.open(matches[0]) as handle:
                data = handle.read()
        return pd.read_csv(BytesIO(data), **read_csv_kwargs)

    if source.is_file() and source.name == Path(rel).name:
        return pd.read_csv(source, **read_csv_kwargs)

    raise ValueError(
        "data_source must be an extracted folder, the data profielen zip file, "
        f"or a direct CSV path. Got: {source}"
    )


def source_contains(data_source: str | Path, relative_path: str | Path) -> bool:
    """Return True if a relative file exists in the folder or zip data source."""
    try:
        read_csv_from_source(data_source, relative_path, nrows=0)
    except (FileNotFoundError, ValueError):
        return False
    return True
