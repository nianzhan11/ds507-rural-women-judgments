"""Step 8: original vs de-templated corpus — did removing court templates change the clusters?

Reads the outputs of compare_models.py for both variants (model_comparison.csv and
model_comparison_dt.csv) and adds two checks of its own:
* concentration metrics of the ORIGINAL clusterings recomputed on the 17,500 judgments that survive
  de-templating, so both columns describe the same documents;
* where each original TF-IDF cluster went: share of its judgments excluded as pure template, and the
  de-templated cluster that absorbed most of the rest.

Outputs: results/tables/detemplate_comparison.csv, detemplate_cluster_flow.csv
         results/figures/fig_detemplate_comparison.png/.pdf
Usage:   python src/compare_detemplate.py   (after compare_models.py for both variants)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline_tfidf_kmeans import save
from compare_models import court_concentration, province_concentration
from figures_descriptive import BLUE, COL_W, ORANGE

ROOT = Path(__file__).resolve().parents[1]
TAB, INTERIM, PROC = ROOT / "results" / "tables", ROOT / "data" / "interim", ROOT / "data" / "processed"
MODELS = {"A. TF-IDF + K-means": ("kmeans_labels", "cluster"),
          "B. BGE + K-means": ("bge_kmeans_labels", "cluster"),
          "C. BGE + BERTopic": ("bertopic_labels", "topic")}
METRICS = ["n_clusters", "outlier_share_raw", "npmi_mean", "topic_diversity",
           "share_in_single_province_clusters", "top_court_share"]


def main() -> None:
    orig = pd.read_csv(TAB / "model_comparison.csv").set_index("model")
    dt = pd.read_csv(TAB / "model_comparison_dt.csv").set_index("model")
    meta = pd.read_parquet(PROC / "judgments_clean.parquet")
    kept = set(pd.read_parquet(PROC / "judgments_dt.parquet", columns=["doc_id"])["doc_id"])
    sub = meta[meta["doc_id"].isin(kept)]

    rows = []
    for model, (fname, col) in MODELS.items():
        lab = pd.read_parquet(INTERIM / f"{fname}.parquet").set_index("doc_id")[col]
        lab_sub = lab.loc[sub["doc_id"]].to_numpy()
        _, dom_sub = province_concentration(sub["province_group"].reset_index(drop=True), lab_sub)
        court_sub = court_concentration(sub["审理法院"].reset_index(drop=True), lab_sub)
        for m in METRICS:
            rows.append({"model": model, "metric": m, "original": orig.loc[model, m],
                         "original_same_docs": {"share_in_single_province_clusters": dom_sub,
                                                "top_court_share": court_sub}.get(m, np.nan),
                         "detemplated": dt.loc[model, m]})
    out = pd.DataFrame(rows)
    out["change"] = out["detemplated"] - out["original"]
    out.round(4).to_csv(TAB / "detemplate_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))

    # where did each original TF-IDF cluster go?
    labels = pd.read_csv(TAB / "kmeans_cluster_labels.csv").set_index("cluster")["label"]
    a0 = pd.read_parquet(INTERIM / "kmeans_labels.parquet").set_index("doc_id")["cluster"]
    a1 = pd.read_parquet(INTERIM / "kmeans_labels_dt.parquet").set_index("doc_id")["cluster"]
    flow = []
    for c, ids in a0.groupby(a0).groups.items():
        ids = list(ids)
        surv = a1.reindex(ids).dropna().astype(int)
        top = surv.value_counts(normalize=True)
        flow.append({"original_cluster": c, "label": labels[c], "size": len(ids),
                     "excluded_as_template": 1 - len(surv) / len(ids),
                     "main_dt_cluster": f"C{top.index[0]}" if len(top) else "",
                     "share_in_main_dt_cluster": top.iloc[0] if len(top) else np.nan})
    flow = pd.DataFrame(flow).sort_values("size", ascending=False)
    flow.round(3).to_csv(TAB / "detemplate_cluster_flow.csv", index=False)
    print(flow.round(3).to_string(index=False))

    # figure: two concentration metrics x three models, original vs de-templated (same documents)
    panels = [("share_in_single_province_clusters", "Docs in one-province clusters"),
              ("top_court_share", "Mean share from top court"),
              ("npmi_mean", "Topic coherence (NPMI)")]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2, 1.9))
    x = np.arange(3)
    for ax, (m, title) in zip(axes, panels):
        d = out[out["metric"] == m].set_index("model")
        before = d["original_same_docs"].fillna(d["original"]).to_numpy()
        after = d["detemplated"].to_numpy()
        ax.bar(x - 0.18, before, 0.34, color=BLUE, label="Original", edgecolor="white", linewidth=1)
        ax.bar(x + 0.18, after, 0.34, color=ORANGE, label="De-templated", edgecolor="white", linewidth=1)
        for xi, (b, a) in enumerate(zip(before, after)):
            ax.text(xi - 0.18, b, f"{b:.2f}", ha="center", va="bottom", fontsize=6)
            ax.text(xi + 0.18, a, f"{a:.2f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(x, ["A", "B", "C"])
        ax.set_ylim(0, max(before.max(), after.max()) * 1.3)
        ax.set_title(title, loc="left", fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelsize=6)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1)
    fig.text(0.01, -0.03, "A = TF-IDF + K-means   B = BGE + K-means   C = BGE + BERTopic   "
             "(original values recomputed on the 17,500 judgments kept after de-templating, where applicable)",
             fontsize=6)
    fig.tight_layout()
    save(fig, "fig_detemplate_comparison")


if __name__ == "__main__":
    main()
