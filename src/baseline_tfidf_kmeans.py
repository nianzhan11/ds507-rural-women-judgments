"""Step 4b: baseline — TF-IDF + LSA + K-means on the court reasoning.

Pipeline
  tokens (jieba, tokenize_text.py) -> TF-IDF (unigrams+bigrams, sublinear tf, min_df=5, max_df=0.7,
  30k features) -> LSA (TruncatedSVD, 100 dims, L2-normalised) -> K-means.

k is chosen by scanning K_RANGE on three internal indices (cosine silhouette, Calinski-Harabasz,
Davies-Bouldin) and seed stability (mean pairwise ARI over 5 seeds); see kmeans_k_selection.csv.

Outputs
  data/interim/kmeans_labels.parquet            doc_id -> cluster
  results/tables/kmeans_k_selection.csv         metrics per k
  results/tables/kmeans_clusters.csv            size, top terms, tentative label per cluster
  results/tables/kmeans_representatives.xlsx    5 judgments nearest each centroid (for reading)
  results/tables/kmeans_by_<dim>.csv            cluster share within province_group/year/court/procedure
  results/tables/kmeans_metrics.csv             final-model metrics (for comparison with BERTopic)
  results/figures/fig_kmeans_*.png/.pdf

Cluster labels are read from results/tables/kmeans_cluster_labels.csv if present (edit that file
to rename clusters after reading the representative judgments).

Usage:  python src/baseline_tfidf_kmeans.py            (full run incl. k scan)
        python src/baseline_tfidf_kmeans.py --no-scan  (reuse saved k scan)
"""
from __future__ import annotations

from paths import META_FILE, VARIANT, v  # noqa: F401  (corpus variant switch)

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,  # noqa: E402
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import Normalizer  # noqa: E402

from figures_descriptive import BLUE, GRID, PROVINCE_EN, TEXT, TEXT2, COL_W  # noqa: E402  (shared style)

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG, INTERIM = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "data" / "interim"
K_RANGE = range(4, 21)
K_FINAL = 12
SEED = 0
N_TOP = 10

# Tentative English labels for K_FINAL=12 (cluster id -> label), from top terms and representative
# judgments. They are only defaults: results/tables/kmeans_cluster_labels.csv overrides them.
DEFAULT_LABELS = {
    11: "General membership & equal shares",
    6: "Timing rule: membership when plan is fixed",
    1: "Stable residence & livelihood test",
    4: "Limits of village autonomy",
    10: "Women's Rights Protection Law",
    2: "Appeal affirmed",
    9: "Hainan template: preliminary question",
    0: "Collective income & supplementary liability",
    7: "Recovery of contracted land",
    3: "Administrative handling & shareholding",
    8: "Quoting Interpretation proviso in full",
    5: "Family-planning shares",
}


def build_features(tokens: pd.Series):
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=5,
                          max_df=0.7, ngram_range=(1, 2), sublinear_tf=True, max_features=30000)
    X = vec.fit_transform(tokens)
    lsa = make_pipeline(TruncatedSVD(100, random_state=SEED), Normalizer(copy=False))
    Z = lsa.fit_transform(X)
    return vec, X, lsa, Z


def scan_k(Z: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        labs = [KMeans(k, n_init=10, random_state=s).fit_predict(Z) for s in range(5)]
        lab = labs[0]
        rows.append({
            "k": k,
            "silhouette_cosine": silhouette_score(Z, lab, metric="cosine", sample_size=6000, random_state=SEED),
            "calinski_harabasz": calinski_harabasz_score(Z, lab),
            "davies_bouldin": davies_bouldin_score(Z, lab),
            "stability_ari": np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]),
            "smallest_cluster": int(np.bincount(lab).min()),
        })
        print(rows[-1])
    return pd.DataFrame(rows)


def top_terms(centroids_tfidf: np.ndarray, terms: np.ndarray, n: int, unigram_only: bool = False):
    out = []
    for c in centroids_tfidf:
        idx = [i for i in np.argsort(-c) if not (unigram_only and " " in terms[i])][:n]
        out.append([terms[i] for i in idx])
    return out


def npmi_coherence(topics: list[list[str]], docs: pd.Series) -> list[float]:
    """Mean pairwise NPMI of each topic's top words, using document co-occurrence in the corpus."""
    vocab = sorted({w for t in topics for w in t})
    cv = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, vocabulary=vocab, binary=True)
    B = cv.fit_transform(docs).tocsc()
    n = B.shape[0]
    p = np.asarray(B.sum(0)).ravel() / n
    col = {w: i for i, w in enumerate(vocab)}
    scores = []
    for t in topics:
        vals = []
        for a, b in itertools.combinations(t, 2):
            i, j = col[a], col[b]
            pij = B[:, i].multiply(B[:, j]).sum() / n
            if pij == 0:
                vals.append(-1.0)
                continue
            vals.append(np.log(pij / (p[i] * p[j])) / -np.log(pij))
        scores.append(float(np.mean(vals)))
    return scores


def share_table(meta: pd.DataFrame, dim: str, labels: dict[int, str]) -> pd.DataFrame:
    t = pd.crosstab(meta[dim], meta["cluster"], normalize="index")
    t.columns = [labels[c] for c in t.columns]
    return t


def fig_k_selection(scan: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 1.9), sharex=True)
    for ax, col, title in [(axes[0], "silhouette_cosine", "Silhouette (cosine)"),
                           (axes[1], "stability_ari", "Stability across seeds (mean ARI)")]:
        ax.plot(scan["k"], scan[col], color=BLUE, linewidth=1.5, marker="o", markersize=3)
        ax.axvline(K_FINAL, color=TEXT2, linewidth=0.8, linestyle="--")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Number of clusters k")
        ax.grid(axis="x", visible=False)
    axes[1].text(K_FINAL + 0.3, scan["stability_ari"].min(), f"k = {K_FINAL}", fontsize=6.5, color=TEXT2)
    fig.tight_layout()
    save(fig, "fig_kmeans_k_selection")


def fig_sizes(clusters: pd.DataFrame) -> None:
    c = clusters.sort_values("size")
    fig, ax = plt.subplots(figsize=(COL_W, 2.8))
    ax.barh(c["label"], c["size"], height=0.7, color=BLUE)
    for y, v in enumerate(c["size"]):
        ax.text(v + 40, y, f"{v:,}", va="center", fontsize=6.5)
    ax.set_xlim(0, c["size"].max() * 1.15)
    ax.set_xlabel("Number of judgments")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_kmeans_cluster_sizes")


def fig_heatmap(share: pd.DataFrame, order_cols: list[str], name: str, row_labels: list[str]) -> None:
    share = share[order_cols]
    # Show each cell's deviation from the cluster's corpus-wide share? Keep raw shares: easier to read.
    fig, ax = plt.subplots(figsize=(COL_W * 2, 0.22 * len(share) + 1.6))
    im = ax.imshow(share.values, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]), vmin=0, vmax=max(0.4, share.values.max()))
    ax.set_xticks(range(len(order_cols)), order_cols, rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(share)), row_labels, fontsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if v > 0.25 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    save(fig, name)


def save(fig, name: str) -> None:
    name = v(name)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-scan", action="store_true")
    args = ap.parse_args()

    toks = pd.read_parquet(INTERIM / v("tokens.parquet"))
    meta = pd.read_parquet(ROOT / "data" / "processed" / META_FILE)
    assert (toks["doc_id"].values == meta["doc_id"].values).all()

    vec, X, lsa, Z = build_features(toks["tokens"])
    terms = np.array(vec.get_feature_names_out())
    print(f"TF-IDF {X.shape}, LSA explained variance {lsa[0].explained_variance_ratio_.sum():.3f}")

    if args.no_scan and (TAB / v("kmeans_k_selection.csv")).exists():
        scan = pd.read_csv(TAB / v("kmeans_k_selection.csv"))
    else:
        scan = scan_k(Z)
        scan.round(4).to_csv(TAB / v("kmeans_k_selection.csv"), index=False)
    fig_k_selection(scan)

    km = KMeans(K_FINAL, n_init=10, random_state=SEED).fit(Z)
    meta["cluster"] = km.labels_
    pd.DataFrame({"doc_id": meta["doc_id"], "cluster": km.labels_}).to_parquet(INTERIM / v("kmeans_labels.parquet"))

    label_file = TAB / v("kmeans_cluster_labels.csv")
    # tentative labels were written for the original corpus; other variants get neutral ids
    labels = dict(DEFAULT_LABELS) if not VARIANT else {c: f"C{c}" for c in range(K_FINAL)}
    if label_file.exists():
        labels.update(pd.read_csv(label_file).set_index("cluster")["label"].to_dict())
    else:
        pd.DataFrame({"cluster": list(labels), "label": list(labels.values()), "label_zh": ""}).to_csv(
            label_file, index=False, encoding="utf-8-sig")

    cent = lsa[0].inverse_transform(km.cluster_centers_)  # back to TF-IDF space for term ranking
    tops = top_terms(cent, terms, 15)
    tops_uni = top_terms(cent, terms, N_TOP, unigram_only=True)
    coh = npmi_coherence(tops_uni, toks["tokens"])
    sizes = np.bincount(km.labels_)
    clusters = pd.DataFrame({
        "cluster": range(K_FINAL), "label": [labels[c] for c in range(K_FINAL)], "size": sizes,
        "share": (sizes / sizes.sum()).round(4), "npmi": np.round(coh, 4),
        "top_terms": [" | ".join(t.replace(" ", "+") for t in tt) for tt in tops],
    }).sort_values("size", ascending=False)
    clusters.to_csv(TAB / v("kmeans_clusters.csv"), index=False, encoding="utf-8-sig")
    print(clusters[["cluster", "label", "size", "npmi", "top_terms"]].to_string(index=False))

    # representative judgments: nearest to centroid (cosine in LSA space)
    cn = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    sim = Z @ cn.T
    reps = []
    for c in clusters["cluster"]:
        idx = np.where(km.labels_ == c)[0]
        for rank, i in enumerate(idx[np.argsort(-sim[idx, c])][:5], 1):
            r = meta.iloc[i]
            reps.append({"cluster": c, "label": labels[c], "rank": rank, "similarity": round(float(sim[i, c]), 3),
                         "doc_id": r["doc_id"], "案号": r["案号"], "province": r["province"],
                         "审理程序": r["审理程序"], "reasoning": r["reasoning"]})
    pd.DataFrame(reps).to_excel(TAB / v("kmeans_representatives.xlsx"), index=False)

    # final-model metrics, for the comparison with BERTopic
    uniq = len({w for t in tops_uni for w in t})
    pd.DataFrame([{
        "model": f"TF-IDF + LSA(100) + K-means (k={K_FINAL})",
        "silhouette_cosine": silhouette_score(Z, km.labels_, metric="cosine", sample_size=6000, random_state=SEED),
        "calinski_harabasz": calinski_harabasz_score(Z, km.labels_),
        "davies_bouldin": davies_bouldin_score(Z, km.labels_),
        "stability_ari": float(scan.set_index("k").loc[K_FINAL, "stability_ari"]),
        "npmi_mean": float(np.mean(coh)),
        "topic_diversity": uniq / (N_TOP * K_FINAL),
        "n_topics": K_FINAL, "outliers": 0,
    }]).round(4).to_csv(TAB / v("kmeans_metrics.csv"), index=False)

    # distributions by analysis dimension
    order = list(clusters["label"])
    meta["procedure"] = meta["审理程序"].where(meta["审理程序"].isin(["一审", "二审"]), "再审/其他")
    for dim in ["province_group", "year", "court_level", "procedure"]:
        share_table(meta, dim, labels)[order].round(4).to_csv(TAB / v(f"kmeans_by_{dim}.csv"), encoding="utf-8-sig")

    sp = share_table(meta, "province_group", labels)
    prov_order = [p for p in meta["province_group"].value_counts().index if p != "其他"] + ["其他"]
    sp = sp.loc[prov_order]
    fig_heatmap(sp, order, "fig_kmeans_by_province", [PROVINCE_EN[p] for p in sp.index])
    sy = share_table(meta, "year", labels)
    fig_heatmap(sy, order, "fig_kmeans_by_year", [str(y) for y in sy.index])
    fig_sizes(clusters)
    print("done")


if __name__ == "__main__":
    main()
