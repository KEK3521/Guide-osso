from __future__ import annotations

import pandas as pd


def validate_hourly_profile(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    value_columns: list[str] | None = None,
    allow_leap_year: bool = True,
) -> pd.DataFrame:
    """
    Run basic diagnostics for hourly demand, PV, or net-load profiles.

    The function returns a diagnostics table. An empty table means no issues were
    found by these checks.
    """
    value_columns = value_columns or [
        col for col in ["demand_MW", "pv_generation_MW", "net_load_MW", "import_MW", "export_MW"]
        if col in df.columns
    ]

    diagnostics: list[dict[str, object]] = []

    if timestamp_col not in df.columns:
        return pd.DataFrame(
            [{"severity": "error", "check": "missing_timestamp_column", "message": f"Missing {timestamp_col}."}]
        )

    ts = pd.to_datetime(df[timestamp_col], errors="coerce")
    if ts.isna().any():
        diagnostics.append(
            {
                "severity": "error",
                "check": "invalid_timestamps",
                "message": f"{int(ts.isna().sum())} timestamps could not be parsed.",
            }
        )

    duplicates = ts.duplicated().sum()
    if duplicates:
        diagnostics.append(
            {
                "severity": "error",
                "check": "duplicate_timestamps",
                "message": f"{int(duplicates)} duplicate timestamps found.",
            }
        )

    valid_ts = ts.dropna().sort_values()
    if len(valid_ts) > 1:
        expected = pd.date_range(valid_ts.iloc[0], valid_ts.iloc[-1], freq="h")
        missing = expected.difference(valid_ts)
        if len(missing) > 0:
            diagnostics.append(
                {
                    "severity": "warning",
                    "check": "missing_hourly_timestamps",
                    "message": f"{len(missing)} hourly timestamps are missing.",
                }
            )

    expected_lengths = {8760, 8784} if allow_leap_year else {8760}
    if len(df) not in expected_lengths:
        diagnostics.append(
            {
                "severity": "warning",
                "check": "unexpected_profile_length",
                "message": f"Profile has {len(df)} rows; expected one of {sorted(expected_lengths)}.",
            }
        )

    for col in value_columns:
        if col not in df.columns:
            diagnostics.append(
                {
                    "severity": "error",
                    "check": "missing_value_column",
                    "message": f"Missing value column {col}.",
                }
            )
            continue

        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            diagnostics.append(
                {
                    "severity": "warning",
                    "check": "missing_values",
                    "message": f"{col} has {int(values.isna().sum())} missing values.",
                }
            )

        if col == "demand_MW" and (values < 0).any():
            diagnostics.append(
                {
                    "severity": "error",
                    "check": "negative_demand",
                    "message": f"{col} has {int((values < 0).sum())} negative values.",
                }
            )

        if col == "pv_generation_MW" and (values < 0).any():
            diagnostics.append(
                {
                    "severity": "error",
                    "check": "negative_pv_generation",
                    "message": f"{col} has {int((values < 0).sum())} negative values.",
                }
            )

    return pd.DataFrame.from_records(diagnostics)
