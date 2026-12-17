"""Writer for the Grinch attack audit log (`results/grinch_log.csv`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.config import GRINCH_LOG_PATH

GRINCH_LOG_COLUMNS = [
    "id",
    "original",
    "rewrite",
    "tricks",
    "model",
    "score_before",
    "score_after",
    "slipped_through",
]


def write_grinch_log(
    records: Sequence[Mapping[str, Any]],
    path: Path = GRINCH_LOG_PATH,
) -> pd.DataFrame:
    """Persist Grinch attack records to CSV with the required schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=GRINCH_LOG_COLUMNS)
    df.to_csv(path, index=False, encoding="utf-8")
    return df
