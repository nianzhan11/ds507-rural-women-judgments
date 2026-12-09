"""Build a single case-level metadata table from the raw search-record spreadsheets.

Each folder under data/raw/judgments/ holds N judgment .docx files named
``<序号>_<案件名称>.docx`` plus one ``夏天Alpha案例库检索记录表*.xlsx`` whose
rows (keyed by 序号) carry structured fields for those documents.

Output: data/processed/cases_metadata.csv (UTF-8 with BOM, opens in Excel)
        data/processed/cases_metadata.parquet (if pyarrow is installed)

Usage:  python src/build_manifest.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "judgments"
OUT = ROOT / "data" / "processed"

# Province abbreviation used in Chinese case numbers, e.g. （2016）内29民终280号
PROV_ABBR = {
    "京": "北京市", "津": "天津市", "冀": "河北省", "晋": "山西省", "内": "内蒙古自治区",
    "辽": "辽宁省", "吉": "吉林省", "黑": "黑龙江省", "沪": "上海市", "苏": "江苏省",
    "浙": "浙江省", "皖": "安徽省", "闽": "福建省", "赣": "江西省", "鲁": "山东省",
    "豫": "河南省", "鄂": "湖北省", "湘": "湖南省", "粤": "广东省", "桂": "广西壮族自治区",
    "琼": "海南省", "渝": "重庆市", "川": "四川省", "黔": "贵州省", "滇": "云南省",
    "藏": "西藏自治区", "陕": "陕西省", "甘": "甘肃省", "青": "青海省", "宁": "宁夏回族自治区",
    "新": "新疆维吾尔自治区", "兵": "新疆维吾尔自治区",
}
MIN_PROVINCE_CASES = 100  # provinces below this are pooled as 其他 in province_group

# Courts in multi-province folders that only appear with old-style (pre-2016) case numbers
MANUAL_COURT_PROV = {
    "安庆市大观区人民法院": "安徽省",
    "阿鲁科尔沁旗人民法院": "内蒙古自治区",
    "赣州市南康区人民法院": "江西省",
    "安阳市龙安区人民法院": "河南省",
}
CASE_NO_RE =re.compile(r"[（(]\s*(\d{4})\s*[)）]\s*([^\d\s])")
DOCX_RE = re.compile(r"^(\d+)_")


def province_from_case_no(case_no: str) -> str | None:
    m = CASE_NO_RE.search(str(case_no))
    return PROV_ABBR.get(m.group(2)) if m else None


def province_from_court(court: str) -> str | None:
    court = str(court)
    for full in set(PROV_ABBR.values()):
        short = full.rstrip("省市").replace("壮族自治区", "").replace("回族自治区", "") \
            .replace("维吾尔自治区", "").replace("自治区", "")
        if court.startswith(full) or court.startswith(short):
            return full
    return None


def court_level(court: str) -> str:
    court = str(court)
    if "最高人民法院" in court:
        return "最高"
    if "高级人民法院" in court:
        return "高级"
    if "中级人民法院" in court or "知识产权法院" in court:
        return "中级"
    return "基层"


def load_folder(folder: Path) -> pd.DataFrame:
    xlsx = sorted(folder.glob("*.xlsx"))
    if len(xlsx) != 1:
        raise RuntimeError(f"{folder.name}: expected 1 xlsx, found {len(xlsx)}")
    df = pd.read_excel(xlsx[0], header=6).iloc[:, 1:]  # header row is the 7th; col A is blank
    df = df[pd.to_numeric(df["序号"], errors="coerce").notna()].copy()
    df["序号"] = df["序号"].astype(int)

    docx = {int(m.group(1)): p for p in folder.glob("*.docx") if (m := DOCX_RE.match(p.name))}
    df["docx_path"] = df["序号"].map(lambda i: str(docx[i].relative_to(ROOT)) if i in docx else None)
    df["source_folder"] = folder.name
    df["source_xlsx"] = xlsx[0].name
    return df


def summarize(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-group counts: documents, reasoning coverage, procedure, document type, reasoning length."""
    g = df.groupby(key)
    out = pd.DataFrame({
        "cases": g.size(),
        "with_reasoning": g["has_reasoning"].sum(),
        "first_instance": g["审理程序"].apply(lambda s: (s == "一审").sum()),
        "second_instance": g["审理程序"].apply(lambda s: (s == "二审").sum()),
        "judgments": g["文书类型"].apply(lambda s: (s == "判决书").sum()),
        "median_reasoning_chars": g["法院认为"].apply(lambda s: s.dropna().astype(str).str.len().median()),
        "first_year": g["year"].min(),
        "last_year": g["year"].max(),
    }).sort_values("cases", ascending=False)
    if "其他" in out.index:  # keep the pooled group last
        out = pd.concat([out.drop(index="其他"), out.loc[["其他"]]])
    return out


def main() -> None:
    folders = sorted(p for p in RAW.iterdir() if p.is_dir())
    df = pd.concat([load_folder(f) for f in folders], ignore_index=True)

    df = df.drop(columns=[c for c in ["链接"] if c in df.columns])
    df.insert(0, "doc_id", [f"{i:05d}" for i in range(1, len(df) + 1)])
    # Province, in order of reliability:
    # 1) case-number prefix (post-2016 numbering), 2) court name starting with a province,
    # 3) the province that court resolved to in other cases, 4) the folder, if it holds one province.
    df["province"] = df["案号"].map(province_from_case_no).fillna(df["审理法院"].map(province_from_court))
    court_prov = df.dropna(subset=["province"]).groupby("审理法院")["province"].agg(lambda s: s.mode().iat[0])
    df["province"] = df["province"].fillna(df["审理法院"].map(court_prov))
    folder_prov = df.groupby("source_folder")["province"].agg(lambda s: s.dropna().unique())
    single = {f: p[0] for f, p in folder_prov.items() if len(p) == 1}
    df["province"] = df["province"].fillna(df["source_folder"].map(single))
    df["province"] = df["province"].fillna(df["审理法院"].map(MANUAL_COURT_PROV))
    # Analysis unit: provinces with >= MIN_PROVINCE_CASES documents stand alone; the rest pool into 其他.
    counts = df["province"].value_counts()
    big = set(counts[counts >= MIN_PROVINCE_CASES].index)
    df["province_group"] = df["province"].where(df["province"].isin(big), "其他")
    df["court_level"] =df["审理法院"].map(court_level)
    df["decision_date"] = pd.to_datetime(df["裁判时间"], errors="coerce")
    df["year"] = df["decision_date"].dt.year.astype("Int64")
    df["has_reasoning"] = df["法院认为"].notna() & (df["法院认为"].astype(str).str.strip() != "")
    df["dup_case_no"] = df.duplicated("案号", keep=False) & df["案号"].notna()

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cases_metadata.csv", index=False, encoding="utf-8-sig")
    try:
        df.to_parquet(OUT / "cases_metadata.parquet", index=False)
    except ImportError:
        pass

    # Excel-friendly copies: a light index for browsing (no long text) and a full version.
    long_text = ["当事人", "案件概述", "当事人诉请", "法院查明", "争议焦点", "法院认为", "裁判结果", "审判人员"]
    xl = df.assign(decision_date=df["decision_date"].dt.date)
    index = xl.drop(columns=long_text).assign(
        reasoning_chars=df["法院认为"].fillna("").astype(str).str.len())
    index.to_excel(OUT / "cases_index.xlsx", index=False)
    xl.to_excel(OUT / "cases_full.xlsx", index=False)

    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for key, name in [("province", "province_summary.csv"), ("province_group", "province_group_summary.csv")]:
        summarize(df, key).to_csv(tables / name, encoding="utf-8-sig")

    print(f"documents: {len(df)}  | missing docx: {df['docx_path'].isna().sum()}")
    print(f"unique 案号: {df['案号'].nunique()}  | rows sharing a 案号: {df['dup_case_no'].sum()}")
    print(f"has 法院认为: {df['has_reasoning'].sum()}  | province unresolved: {df['province'].isna().sum()}")
    print("\nby province_group:\n", df["province_group"].value_counts().to_string())
    print("其他 =", ", ".join(sorted(set(df.loc[df["province_group"] == "其他", "province"]))))
    print("\nby year:\n", df["year"].value_counts().sort_index().to_string())
    print("\nby 审理程序:\n", df["审理程序"].value_counts().to_string())
    print("\nby court_level:\n", df["court_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
