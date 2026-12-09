"""Step 7: remove court-specific template sentences, for a robustness re-run of all models.

Problem: many clusters (lexical and semantic) were one court's standard wording reused across batch
cases. Shared legal language (e.g. the quoted Art. 24 of the Judicial Interpretation, used by 300+
courts) is doctrine and should stay; what we remove is wording a single court repeats.

Method
1. Split each reasoning section into sentences (。；！？).
2. Reduce each sentence to a skeleton: the same jieba tokens as the baseline (names, places,
   numerals, boilerplate stopwords removed), so sentences differing only in party names, village
   names or amounts match.
3. A sentence is a court template if its skeleton occurs in >= MIN_DOCS judgments AND
   >= MIN_COURT_SHARE of those judgments come from one court.
4. Drop template sentences. Judgments with < MIN_CHARS characters left (their whole reasoning is a
   template) are excluded from the re-run; their counts by province are reported.

Outputs
  data/processed/judgments_dt.parquet   judgments_clean columns, reasoning = de-templated text,
                                        plus reasoning_full, template_char_share
  data/interim/tokens_dt.parquet        tokens of the kept sentences (input to TF-IDF / c-TF-IDF)
  results/tables/dt_template_sentences.csv   most frequent removed templates (examples)
  results/tables/dt_summary.csv              how much was removed, by province group
Usage:  python src/detemplate.py   (~1.5 min)
"""
from __future__ import annotations

import re
from pathlib import Path

import jieba
import pandas as pd

from tokenize_text import SRC, load_words, tokenize

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, TAB = ROOT / "data" / "processed", ROOT / "data" / "interim", ROOT / "results" / "tables"
MIN_DOCS = 10
MIN_COURT_SHARE = 0.8
MIN_CHARS = 50
SPLIT = re.compile(r"(?<=[。；！？])")


def main() -> None:
    jieba.setLogLevel(60)
    jieba.load_userdict(str(SRC / "userdict_legal.txt"))
    stop = load_words("stopwords_legal.txt")
    meta = pd.read_parquet(PROC / "judgments_clean.parquet")

    rows = []
    for i, (court, text) in enumerate(zip(meta["审理法院"], meta["reasoning"])):
        for s in (x for x in SPLIT.split(text) if x.strip()):
            rows.append((i, court, s, " ".join(tokenize(s, stop))))
    S = pd.DataFrame(rows, columns=["doc", "court", "sent", "skel"])

    nonempty = S[S["skel"] != ""].drop_duplicates(["skel", "doc"])
    stats = nonempty.groupby("skel").agg(n_docs=("doc", "nunique"), n_courts=("court", "nunique"))
    stats["top_court"] = nonempty.groupby(["skel", "court"]).size().reset_index(name="n") \
        .sort_values("n", ascending=False).drop_duplicates("skel").set_index("skel")["court"]
    stats["top_court_share"] = nonempty.groupby(["skel", "court"]).size().groupby(level=0).max() / stats["n_docs"]
    stats["template"] = (stats["n_docs"] >= MIN_DOCS) & (stats["top_court_share"] >= MIN_COURT_SHARE)
    S = S.join(stats["template"], on="skel")
    S["template"] = S["template"].fillna(False).astype(bool)

    kept = S[~S["template"]]
    text_dt = kept.groupby("doc")["sent"].apply("".join).reindex(range(len(meta)), fill_value="")
    tok_dt = kept.groupby("doc")["skel"].apply(lambda x: " ".join(t for t in x if t)).reindex(
        range(len(meta)), fill_value="")
    meta["reasoning_full"] = meta["reasoning"]
    meta["reasoning"] = text_dt.str.strip().values
    meta["template_char_share"] = 1 - meta["reasoning"].str.len() / meta["reasoning_full"].str.len()
    keep = meta["reasoning"].str.len() >= MIN_CHARS

    dt = meta[keep].reset_index(drop=True)
    dt["reasoning_chars"] = dt["reasoning"].str.len()
    dt.to_parquet(PROC / "judgments_dt.parquet", index=False)
    pd.DataFrame({"doc_id": dt["doc_id"], "tokens": tok_dt[keep.values].values}).to_parquet(
        INTERIM / "tokens_dt.parquet", index=False)

    ex = S[S["template"]].drop_duplicates("skel").join(stats.drop(columns="template"), on="skel")
    ex.sort_values("n_docs", ascending=False).head(300)[
        ["n_docs", "n_courts", "top_court", "top_court_share", "sent"]].round(3).to_csv(
        TAB / "dt_template_sentences.csv", index=False, encoding="utf-8-sig")

    meta["excluded"] = ~keep
    summ = meta.groupby("province_group").agg(
        judgments=("doc_id", "size"), template_char_share=("template_char_share", "mean"),
        excluded=("excluded", "sum"))
    summ.loc["ALL"] = [len(meta), meta["template_char_share"].mean(), int((~keep).sum())]
    summ.round(4).to_csv(TAB / "dt_summary.csv", encoding="utf-8-sig")

    print(f"template skeletons: {int(stats['template'].sum())} | sentences removed {S['template'].mean():.1%} | "
          f"characters removed {meta['template_char_share'].mean():.1%} (mean per judgment)")
    print(f"judgments kept {len(dt)} / {len(meta)}; excluded (all template) {int((~keep).sum())}")
    print(summ.sort_values("template_char_share", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
