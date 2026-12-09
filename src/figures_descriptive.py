"""Step 3: descriptive-statistics figures for the cleaned corpus (for the report's Data section).

Input:  data/processed/judgments_clean.parquet   (from preprocess.py)
Output: results/figures/fig_*.png (300 dpi) and .pdf, sized for one IEEE column (3.5 in)
        results/tables/descriptive_*.csv (the numbers behind each figure)

Usage:  python src/figures_descriptive.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

# Reference palette: first three categorical slots (validated all-pairs for colour-vision deficiency).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
COL_W = 3.5  # IEEE single-column width, inches

PROVINCE_EN = {
    "海南省": "Hainan", "湖南省": "Hunan", "广东省": "Guangdong", "广西壮族自治区": "Guangxi",
    "福建省": "Fujian", "浙江省": "Zhejiang", "陕西省": "Shaanxi", "安徽省": "Anhui",
    "江西省": "Jiangxi", "贵州省": "Guizhou", "河南省": "Henan", "内蒙古自治区": "Inner Mongolia",
    "山东省": "Shandong", "江苏省": "Jiangsu", "甘肃省": "Gansu", "河北省": "Hebei",
    "四川省": "Sichuan", "其他": "Other (12 prov.)",
}
PROCEDURE_EN = {"一审": "First instance", "二审": "Second instance", "再审": "Retrial & other"}
LEVEL_EN = {"基层": "Basic", "中级": "Intermediate", "高级": "High"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def fig_province(df: pd.DataFrame) -> None:
    s = df["province_group"].value_counts()  # descending
    s = pd.concat([s.drop("其他"), s[["其他"]]])  # top-to-bottom order, 其他 last
    s.rename(PROVINCE_EN).rename("documents").to_csv(TAB / "descriptive_province_group.csv")
    s = s.iloc[::-1]  # barh draws bottom-up

    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    ax.barh([PROVINCE_EN[p] for p in s.index], s.values, height=0.7, color=BLUE)
    for y, v in enumerate(s.values):
        ax.text(v + 60, y, f"{v:,}", va="center", fontsize=6.5, color=TEXT)
    ax.set_xlabel("Number of judgments")
    ax.set_xlim(0, s.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_province_group")


def fig_year_procedure(df: pd.DataFrame) -> None:
    proc = df["审理程序"].where(df["审理程序"].isin(["一审", "二审"]), "再审")
    t = pd.crosstab(df["year"], proc)[["一审", "二审", "再审"]]
    t.rename(columns=PROCEDURE_EN).to_csv(TAB / "descriptive_year_procedure.csv")

    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    bottom = pd.Series(0, index=t.index)
    for col, color in zip(t.columns, [BLUE, ORANGE, AQUA]):
        label = PROCEDURE_EN[col] + (f" (n={t[col].sum()})" if col == "再审" else "")
        ax.bar(t.index, t[col], bottom=bottom, width=0.7, color=color, label=label,
               edgecolor="white", linewidth=1)  # 2px-equivalent surface gap between segments
        bottom += t[col]
    for x, total in bottom.items():
        ax.text(x, total + 50, f"{total:,}", ha="center", fontsize=6.5)
    ax.set_ylabel("Number of judgments")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(-0.02, 1.13), handlelength=1,
              columnspacing=0.8)
    save(fig, "fig_year_procedure")


def fig_reasoning_length(df: pd.DataFrame) -> None:
    n = df["reasoning_chars"]
    n.describe().round(1).rename("reasoning_chars").to_csv(TAB / "descriptive_reasoning_length.csv")
    cap = 3000
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.hist(n.clip(upper=cap), bins=60, range=(0, cap), color=BLUE, edgecolor="white", linewidth=0.3)
    ymax = ax.get_ylim()[1]
    for val, label, ls, dy in [(n.median(), "Median", "-", 0.92), (n.mean(), "Mean", "--", 0.78)]:
        ax.axvline(val, color=TEXT, linewidth=0.8, linestyle=ls)
        ax.text(1150, ymax * dy, f"{label} ({'solid' if ls == '-' else 'dashed'}): {val:,.0f}",
                fontsize=6.5)
    ax.text(cap, ymax * 0.05, f"{(n > cap).sum()} longer than {cap:,}\npooled in last bin",
            fontsize=6, color=TEXT2, ha="right")
    ax.set_xlabel("Length of court reasoning (Chinese characters)")
    ax.set_ylabel("Number of judgments")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_reasoning_length")


def fig_court_level(df: pd.DataFrame) -> None:
    t = pd.crosstab(df["province_group"], df["court_level"], normalize="index")[["基层", "中级", "高级"]]
    counts = df["province_group"].value_counts()
    order = [p for p in counts.index if p != "其他"] + ["其他"]
    t = t.loc[order]
    t.rename(index=PROVINCE_EN, columns=LEVEL_EN).round(4).to_csv(TAB / "descriptive_court_level_share.csv")
    t = t.iloc[::-1]

    fig, ax = plt.subplots(figsize=(COL_W, 3.4))
    left = pd.Series(0.0, index=t.index)
    for col, color in zip(t.columns, [BLUE, ORANGE, AQUA]):
        ax.barh([PROVINCE_EN[p] for p in t.index], t[col], left=left, height=0.7, color=color,
                label=f"{LEVEL_EN[col]} court", edgecolor="white", linewidth=1)
        left += t[col]
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of judgments by court level")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(-0.02, 1.08), handlelength=1)
    save(fig, "fig_court_level")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "data" / "processed" / "judgments_clean.parquet")
    fig_province(df)
    fig_year_procedure(df)
    fig_reasoning_length(df)
    fig_court_level(df)
    print("figures written to", FIG.relative_to(ROOT))


if __name__ == "__main__":
    main()
