"""Step 6: compare the three clusterings on identical metrics.

Models
  A. TF-IDF + LSA + K-means (k=12)          lexical representation, centroid clustering
  B. BGE embeddings + K-means (k=12)        semantic representation, same clustering as A
  C. BGE embeddings + BERTopic (UMAP+HDBSCAN) semantic representation, density clustering
A vs B isolates the representation; B vs C isolates the clustering method.

Metrics (all computed here, in the same way for every model)
  * silhouette (cosine) in BOTH spaces — TF-IDF/LSA and BGE — since each model is favoured in its own
  * NPMI coherence and topic diversity of the top-10 words per cluster, with the words taken from one
    common class-based TF-IDF over the shared jieba tokens
  * province concentration: doc-weighted Jensen-Shannon divergence between each cluster's
    province-group mix and the corpus mix (0 = cluster mirrors the corpus), and the share of documents
    sitting in clusters where a single province group supplies >= 80% of members (local templates)
  * court concentration: doc-weighted mean share of a cluster's members from its single most frequent
    court (corpus baseline: the largest court's share of all judgments)
  * agreement between models: ARI and NMI

Outputs: results/tables/model_comparison.csv, model_agreement.csv, bge_kmeans_clusters.csv
         results/figures/fig_model_comparison.png/.pdf
Usage:   python src/compare_models.py
"""
from __future__ import annotations

from paths import META_FILE, VARIANT, v  # noqa: F401  (corpus variant switch)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from baseline_tfidf_kmeans import build_features, npmi_coherence, save
from figures_descriptive import AQUA, BLUE, COL_W, ORANGE

ROOT = Path(__file__).resolve().parents[1]
TAB, INTERIM = ROOT / "results" / "tables", ROOT / "data" / "interim"
N_TOP = 10
DOMINANCE = 0.8


def ctfidf_top_words(tokens: pd.Series, labels: np.ndarray, n: int = N_TOP) -> dict[int, list[str]]:
    cv = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=5, max_df=0.7)
    X = cv.fit_transform(tokens)
    vocab = np.array(cv.get_feature_names_out())
    ids = sorted(set(labels))
    tf = np.vstack([np.asarray(X[labels == c].sum(0)).ravel() for c in ids]).astype(float)
    avg_words = tf.sum() / len(ids)
    idf = np.log(1 + avg_words / tf.sum(0))
    score = (tf / tf.sum(1, keepdims=True)) * idf
    return {c: list(vocab[np.argsort(-score[i])[:n]]) for i, c in enumerate(ids)}


def province_concentration(prov: pd.Series, labels: np.ndarray) -> tuple[float, float]:
    corpus = prov.value_counts(normalize=True)
    ct = pd.crosstab(labels, prov).reindex(columns=corpus.index, fill_value=0)
    sizes = ct.sum(1)
    mix = ct.div(sizes, axis=0)
    jsd = np.array([jensenshannon(mix.loc[c].values, corpus.values, base=2) for c in ct.index])
    dominated = mix.max(1) >= DOMINANCE
    return float(np.average(jsd, weights=sizes)), float(sizes[dominated].sum() / sizes.sum())


def court_concentration(court: pd.Series, labels: np.ndarray) -> float:
    """Doc-weighted mean share of a cluster's members that come from its single most frequent court."""
    ct = pd.crosstab(labels, court)
    sizes = ct.sum(1)
    return float(np.average(ct.max(1) / sizes, weights=sizes))


def evaluate(name: str, labels: np.ndarray, Z_lsa, emb, tokens, prov, outliers: float,
             court: pd.Series | None = None) -> dict:
    words = ctfidf_top_words(tokens, labels)
    coh = npmi_coherence(list(words.values()), tokens)
    jsd, dom = province_concentration(prov, labels)
    kw = dict(metric="cosine", sample_size=6000, random_state=0)
    return {
        "model": name, "n_clusters": len(set(labels)), "outlier_share_raw": outliers,
        "silhouette_tfidf_space": silhouette_score(Z_lsa, labels, **kw),
        "silhouette_bge_space": silhouette_score(emb, labels, **kw),
        "npmi_mean": float(np.mean(coh)),
        "topic_diversity": len({w for t in words.values() for w in t}) / (N_TOP * len(words)),
        "province_jsd": jsd, "share_in_single_province_clusters": dom,
        "top_court_share": court_concentration(court, labels) if court is not None else np.nan,
    }, words


def main() -> None:
    meta = pd.read_parquet(ROOT / "data" / "processed" / META_FILE)
    tokens = pd.read_parquet(INTERIM / v("tokens.parquet"))["tokens"]
    emb = np.load(INTERIM / v("embeddings_bge.npy"))
    _, _, _, Z_lsa = build_features(tokens)

    A = pd.read_parquet(INTERIM / v("kmeans_labels.parquet"))["cluster"].to_numpy()
    B = pd.read_parquet(INTERIM / v("bge_kmeans_labels.parquet"))["cluster"].to_numpy()
    bt = pd.read_parquet(INTERIM / v("bertopic_labels.parquet"))
    C, C_raw = bt["topic"].to_numpy(), bt["topic_raw"].to_numpy()
    prov = meta["province_group"]

    rows, words = [], {}
    for name, lab, out in [("A. TF-IDF + K-means", A, 0.0), ("B. BGE + K-means", B, 0.0),
                           ("C. BGE + BERTopic", C, float(np.mean(C_raw == -1)))]:
        r, w = evaluate(name, lab, Z_lsa, emb, tokens, prov, out, meta["审理法院"])
        rows.append(r)
        words[name] = w
        print(r, flush=True)
    comp = pd.DataFrame(rows).round(4)
    print("corpus baseline top_court_share:", round(meta["审理法院"].value_counts(normalize=True).iloc[0], 4))
    comp.to_csv(TAB / v("model_comparison.csv"), index=False)

    agree = []
    pairs = [("A", A), ("B", B), ("C", C)]
    for i in range(3):
        for j in range(i + 1, 3):
            agree.append({"pair": f"{pairs[i][0]} vs {pairs[j][0]}",
                          "ARI": adjusted_rand_score(pairs[i][1], pairs[j][1]),
                          "NMI": normalized_mutual_info_score(pairs[i][1], pairs[j][1])})
    pd.DataFrame(agree).round(4).to_csv(TAB / v("model_agreement.csv"), index=False)
    print(pd.DataFrame(agree).round(3).to_string(index=False))

    # describe model B's clusters (A and C have their own tables)
    sizes = pd.Series(B).value_counts()
    mix = pd.crosstab(B, prov, normalize="index")
    pd.DataFrame({"cluster": sizes.index, "size": sizes.values,
                  "top_province_group": [mix.loc[c].idxmax() for c in sizes.index],
                  "top_province_share": [round(mix.loc[c].max(), 3) for c in sizes.index],
                  "top_terms": [" | ".join(words["B. BGE + K-means"][c]) for c in sizes.index]}
                 ).to_csv(TAB / v("bge_kmeans_clusters.csv"), index=False, encoding="utf-8-sig")

    # figure: one small panel per metric (different scales never share an axis)
    panels = [("silhouette_tfidf_space", "Silhouette, TF-IDF space"),
              ("silhouette_bge_space", "Silhouette, BGE space"),
              ("npmi_mean", "Topic coherence (NPMI)"),
              ("topic_diversity", "Topic diversity"),
              ("share_in_single_province_clusters", "Docs in one-province clusters"),
              ("top_court_share", "Mean share from top court")]
    fig, axes = plt.subplots(2, 3, figsize=(COL_W * 2, 3.0))
    colors = [BLUE, ORANGE, AQUA]
    for ax, (col, title) in zip(axes.ravel(), panels):
        vals = comp[col].to_numpy()
        ax.bar(["A", "B", "C"], vals, color=colors, width=0.65, edgecolor="white", linewidth=1)
        lo, hi = min(0, vals.min()), max(0, vals.max())
        pad = (hi - lo) * 0.25 or 0.05
        ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)
        ax.axhline(0, color="#666666", linewidth=0.6)
        for x, y in enumerate(vals):
            ax.text(x, y + (pad * 0.1 if y >= 0 else -pad * 0.1), f"{y:.2f}", ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=6.5)
        ax.set_title(title, loc="left", fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelsize=6)
        ax.spines["bottom"].set_visible(False)
    fig.text(0.01, -0.01, "A = TF-IDF + K-means (k=12)    B = BGE + K-means (k=12)    "
             "C = BGE + BERTopic (25 topics)", fontsize=6.5)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_model_comparison")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
