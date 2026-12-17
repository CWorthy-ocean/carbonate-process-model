"""Timeseries forcing loader.

Loads an hourly forcing timeseries from a CSV file into a
`pandas.DataFrame` indexed by integer simulated hour, for use as the
`forcing` argument to `box.CarbonateBoxModel` or `column.CarbonateColumnModel`. Any subset of
`FORCING_COLUMNS` may be present; a column that's absent (or blank for a
given hour) falls back to the matching constant argument passed to
`CarbonateBoxModel.run()`.

Only CSV is read. Any other source works if it gives the same shape (a
DataFrame indexed by integer hour, columns from `FORCING_COLUMNS`).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Columns CarbonateBoxModel.run() knows how to use, in the units of the
#: `run()` argument of the same name (wind m/s, temp degC, dic/alk/po4/sio3
#: and the backgrounds mmol/m^3, atm_co2 ppm, atm_pressure atm). Any other
#: column in the CSV is kept in the returned DataFrame but ignored.
FORCING_COLUMNS = (
    "wind", "temp", "sal", "dic", "alk", "po4", "sio3", "atm_co2", "atm_pressure",
    "dic_background", "alk_background",
)


def load_forcing(path: str | Path) -> pd.DataFrame:
    """Load an hourly forcing timeseries from a CSV file.

    The file must have an `hour` column (integer, 0-based; `CarbonateBoxModel`
    holds each hour's values through every step in it) plus any subset of
    `FORCING_COLUMNS`. Returns a DataFrame indexed by `hour`.
    """
    df = pd.read_csv(path)
    if "hour" not in df.columns:
        raise ValueError(f"forcing file {path!s} must have an 'hour' column")
    twice = sorted(set(df["hour"][df["hour"].duplicated()]))
    if twice:
        raise ValueError(f"forcing file {path!s} has hours {twice} more than once")
    return df.set_index("hour").sort_index()


def hourly_value(row, name, default):
    """`row[name]` if forcing supplies it for this hour, else `default`."""
    if row is None:
        return default
    value = row.get(name)
    return value if pd.notna(value) else default
