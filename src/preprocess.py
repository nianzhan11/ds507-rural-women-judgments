"""Step 2: build the analysis corpus — one row per judgment with the deciding court's own reasoning.

1. keep 判决书 (judgments) only
2. take the deciding court's own reasoning section from the spreadsheet field
   (【一审法院认为】 for first instance, 【二审法院认为】 for appeals, 【再审法院认为】 for retrials)
3. where that section is missing, extract 本院认为 … 判决如下 from the .docx
4. drop documents with no recoverable reasoning, or reasoning under MIN_CHARS characters
5. drop duplicates: same 案号 and the same (or >= 95% similar) reasoning text

Input:  data/processed/cases_metadata.parquet   (from build_manifest.py)
Output: data/processed/judgments_clean.parquet / judgments_clean.xlsx
        results/tables/preprocessing_log.csv     (rows kept at each step)

Usage:  python src/preprocess.py
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

from reasoning import (docx_text, lower_court_reasoning_from_field, normalize,
                       own_reasoning_from_field, own_reasoning_from_text)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
MIN_CHARS = 50
DUP_SIM = 0.95  # reasoning similarity above which two documents with the same 案号 are duplicates

KEEP_COLS = ["doc_id", "案号", "案件名称", "审理法院", "案由", "审理程序", "province", "province_group",
             "court_level", "decision_date", "year", "docx_path"]


def main() -> None:
    meta = pd.read_parquet(PROC / "cases_metadata.parquet")
    log = [("all documents", len(meta))]

    df = meta[meta["文书类型"] == "判决书"].copy()
    log.append(("judgments (判决书) only", len(df)))

    df["reasoning"] = [own_reasoning_from_field(f, p) for f, p in zip(df["法院认为"], df["审理程序"])]
    df["reasoning_source"] = df["reasoning"].notna().map({True: "xlsx", False: None})
    df["lower_court_reasoning"] = [lower_court_reasoning_from_field(f, p)
                                   for f, p in zip(df["法院认为"], df["审理程序"])]

    need = df["reasoning"].isna()
    print(f"extracting 本院认为 from {need.sum()} .docx files ...")
    extracted = {i: own_reasoning_from_text(docx_text(str(ROOT / df.at[i, "docx_path"])))
                 for i in df.index[need]}
    filled = pd.Series(extracted, dtype="object")
    df.loc[filled.index, "reasoning"] = filled
    df.loc[filled.dropna().index, "reasoning_source"] = "docx"
    log.append(("  of which reasoning taken from spreadsheet", int((df["reasoning_source"] == "xlsx").sum())))
    log.append(("  of which reasoning extracted from docx", int((df["reasoning_source"] == "docx").sum())))

    df = df[df["reasoning"].notna()]
    log.append(("with recoverable reasoning", len(df)))

    df["reasoning_chars"] = df["reasoning"].str.len()
    df = df[df["reasoning_chars"] >= MIN_CHARS]
    log.append((f"reasoning >= {MIN_CHARS} characters", len(df)))

    df["_norm"] = df["reasoning"].map(normalize)
    df = df.sort_values("doc_id").drop_duplicates(subset=["案号", "_norm"], keep="first")
    log.append(("after removing exact duplicates (same 案号 + identical reasoning)", len(df)))

    # Near duplicates: the same judgment published twice, typically once anonymized
    # (符某、何某) and once with names (符芳毓、何晨涵). Same 案号 and >= DUP_SIM similarity.
    drop = []
    for _, g in df[df["案号"].duplicated(keep=False)].groupby("案号"):
        kept: list[str] = []
        for idx, text in zip(g.index, g["_norm"]):
            if any(difflib.SequenceMatcher(None, text[:1500], k[:1500], autojunk=False).ratio() >= DUP_SIM
                   for k in kept):
                drop.append(idx)
            else:
                kept.append(text)
    df = df.drop(index=drop)
    log.append((f"after removing near duplicates (same 案号 + similarity >= {DUP_SIM})", len(df)))

    out = df[KEEP_COLS + ["reasoning", "reasoning_source", "reasoning_chars", "lower_court_reasoning"]]
    out = out.reset_index(drop=True)
    out.to_parquet(PROC / "judgments_clean.parquet", index=False)
    out.assign(decision_date=out["decision_date"].dt.date).to_excel(PROC / "judgments_clean.xlsx", index=False)

    TABLES.mkdir(parents=True, exist_ok=True)
    log_df = pd.DataFrame(log, columns=["step", "documents"])
    log_df.to_csv(TABLES / "preprocessing_log.csv", index=False, encoding="utf-8-sig")
    print(log_df.to_string(index=False))
    print("\nreasoning length (chars):\n", out["reasoning_chars"].describe().round(0).to_string())
    print("\nby 审理程序:", out["审理程序"].value_counts().to_dict())
    print("remaining shared 案号:", int(out["案号"].duplicated(keep=False).sum()))


if __name__ == "__main__":
    main()
