"""Which corpus a pipeline run uses.

VARIANT=""   (default) the cleaned corpus, data/processed/judgments_clean.parquet
VARIANT="dt"           the de-templated corpus from detemplate.py, data/processed/judgments_dt.parquet

With a variant set, every derived file name gets a suffix (tokens.parquet -> tokens_dt.parquet,
fig_kmeans_by_province -> fig_kmeans_by_province_dt), so the two runs never overwrite each other.

    VARIANT=dt python src/embed_bge.py
"""
from __future__ import annotations

import os

VARIANT = os.environ.get("VARIANT", "").strip()
SUFFIX = f"_{VARIANT}" if VARIANT else ""
META_FILE = "judgments_dt.parquet" if VARIANT == "dt" else "judgments_clean.parquet"


def v(name: str) -> str:
    """Insert the variant suffix before the extension (or at the end if there is none)."""
    if not SUFFIX:
        return name
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{SUFFIX}.{ext}" if dot else f"{name}{SUFFIX}"
