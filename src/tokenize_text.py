"""Step 4a: segment the court reasoning with jieba for the TF-IDF baseline.

Tokens dropped, so that clusters reflect legal reasoning rather than who or where:
* person / place / organisation names (jieba POS nr*, ns*, nt*), anonymised names (…某…),
  and words ending in an administrative-unit suffix (…村, …组, …镇, …区, …市, …县, …街道, …);
* numerals, measure words, punctuation, single characters, non-Chinese tokens;
* a stopword list of function words and procedural boilerplate (src/stopwords_legal.txt).

A small user dictionary (src/userdict_legal.txt) keeps domain terms such as 外嫁女 and
集体经济组织成员资格 as single tokens.

Input:  data/processed/judgments_clean.parquet
Output: data/interim/tokens.parquet  (doc_id, tokens = space-joined string)

Usage:  python src/tokenize_text.py
"""
from __future__ import annotations

import re
from pathlib import Path

import jieba
import jieba.posseg as pseg
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

DROP_POS = ("nr", "ns", "nt", "m", "q", "x", "w", "u", "p", "c", "e", "y", "o", "r", "t")
PLACE_SUFFIX = re.compile(r"(?:村|组|镇|乡|区|市|县|省|街道|社区|居委会|村委会|管区|管理处|合作社|联社|大队|小队)$")
CJK_ONLY = re.compile(r"^[一-鿿]+$")


def load_words(name: str) -> set[str]:
    lines = (SRC / name).read_text(encoding="utf-8").splitlines()
    return {w.strip() for w in lines if w.strip() and not w.startswith("#")}


def tokenize(text: str, stop: set[str]) -> list[str]:
    out = []
    for w, flag in pseg.cut(text):
        if (len(w) < 2 or not CJK_ONLY.match(w) or flag.startswith(DROP_POS) or "某" in w
                or w in stop or PLACE_SUFFIX.search(w)):
            continue
        out.append(w)
    return out


def main() -> None:
    jieba.setLogLevel(60)
    jieba.load_userdict(str(SRC / "userdict_legal.txt"))
    stop = load_words("stopwords_legal.txt")
    df = pd.read_parquet(ROOT / "data" / "processed" / "judgments_clean.parquet", columns=["doc_id", "reasoning"])
    df["tokens"] = [" ".join(tokenize(t, stop)) for t in df["reasoning"]]
    out = ROOT / "data" / "interim"
    out.mkdir(parents=True, exist_ok=True)
    df[["doc_id", "tokens"]].to_parquet(out / "tokens.parquet", index=False)
    n = df["tokens"].str.split().str.len()
    print(f"{len(df)} documents, tokens/doc median {n.median():.0f}, empty {int((n == 0).sum())}")


if __name__ == "__main__":
    main()
