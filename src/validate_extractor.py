"""Validate the .docx reasoning extractor against the spreadsheet's 本院认为 sections.

Draws ~1,000 judgments whose spreadsheet field already holds the deciding court's reasoning,
extracts the same section from the .docx, and records the character-level similarity
(difflib ratio on the first 1,500 normalized characters).

Output: results/tables/extractor_validation.csv
Usage:  python src/validate_extractor.py
"""
from __future__ import annotations

import difflib
from pathlib import Path

import numpy as np
import pandas as pd

from reasoning import docx_text, normalize, own_reasoning_from_field, own_reasoning_from_text

ROOT = Path(__file__).resolve().parents[1]


def similarity(a: str, b: str | None) -> float:
    if b is None:
        return np.nan
    return difflib.SequenceMatcher(None, normalize(a)[:1500], normalize(b)[:1500], autojunk=False).ratio()


def main() -> None:
    d = pd.read_parquet(ROOT / "data" / "processed" / "cases_metadata.parquet")
    j = d[d["文书类型"] == "判决书"].copy()
    j["own"] = [own_reasoning_from_field(f, p) for f, p in zip(j["法院认为"], j["审理程序"])]
    pool = j[j["own"].notna()]
    sample = pd.concat([pool.sample(500, random_state=s) for s in (0, 1)]).drop_duplicates("doc_id")

    sims = [similarity(r.own, own_reasoning_from_text(docx_text(str(ROOT / r.docx_path))))
            for r in sample.itertuples()]
    v = pd.DataFrame({"doc_id": sample["doc_id"].values, "procedure": sample["审理程序"].values,
                      "similarity": sims})
    v.to_csv(ROOT / "results" / "tables" / "extractor_validation.csv", index=False)

    s = v["similarity"].dropna()
    print(f"n={len(v)}  not found={v['similarity'].isna().sum()}  median={s.median():.3f}  "
          f">=0.9: {(s >= .9).mean():.1%}  >=0.8: {(s >= .8).mean():.1%}  <0.5: {(s < .5).mean():.1%}")


if __name__ == "__main__":
    main()
