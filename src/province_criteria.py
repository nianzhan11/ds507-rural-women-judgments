"""Step 9: which legal criteria do courts in each province mention in their reasoning?

A simple dictionary measure that complements the clusters: for each judgment, does the reasoning
mention a criterion (regular expression below)? Shares are reported per province group.
Full reasoning text is used, since a court's own template still states which criterion it applies.

Input:  data/processed/judgments_clean.parquet
Output: results/tables/province_criteria.csv, results/figures/fig_province_criteria.{png,pdf}

Usage:  python src/province_criteria.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from figures_descriptive import COL_W, PROVINCE_EN, ROOT, TAB, TEXT, save  # noqa: E402

# English label -> pattern in the Chinese reasoning text
CRITERIA = {
    "Household registration": r"户籍|户口",
    "Production & living ties": r"生产、?生活",
    "Basic livelihood security": r"基本生活保障",
    "Plan-date rule (Art. 24)": r"确定时|方案(?:确定|通过)之?日",
    "Village rules / votes": r"村规民约|村民会议|村民代表会议|决议",
    "Villagers' Committee Law": r"村民委员会组织法|村民自治",
    "Women's Rights Law": r"妇女权益保障法",
}


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "judgments_clean.parquet")
    hits = pd.DataFrame({k: df["reasoning"].str.contains(p) for k, p in CRITERIA.items()})
    hits["province_group"] = df["province_group"]
    share = hits.groupby("province_group").mean()
    share.loc["ALL"] = hits.drop(columns="province_group").mean()
    order = df["province_group"].value_counts().drop("其他").index.tolist() + ["其他", "ALL"]
    share = share.loc[order]
    share.index = [PROVINCE_EN.get(p, "All provinces") for p in share.index]
    share.round(3).to_csv(TAB / "province_criteria.csv")
    print(share.round(2).to_string())

    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0d3b75"])
    fig, ax = plt.subplots(figsize=(COL_W, 3.5))
    vals = share.to_numpy() * 100
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(vals.shape[1]), share.columns, rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(vals.shape[0]), share.index, fontsize=6.5)
    ax.axhline(vals.shape[0] - 1.5, color=TEXT, linewidth=0.8)  # separate the "All" row
    ax.grid(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if vals[i, j] > 55 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("% of judgments mentioning", fontsize=6.5)
    save(fig, "fig_province_criteria")
    print("done")


if __name__ == "__main__":
    main()
