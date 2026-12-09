"""Step 5b: semantic model — BGE embeddings + BERTopic (UMAP -> HDBSCAN -> c-TF-IDF).

* Embeddings: data/interim/embeddings_bge.npy (embed_bge.py), computed on the raw reasoning text.
* Topic words: c-TF-IDF over the same jieba tokens as the TF-IDF baseline (tokenize_text.py), so
  topic descriptions of both models come from an identical vocabulary.
* UMAP (5 dims, cosine, n_neighbors 15) is fitted once and shared across the HDBSCAN scan over
  min_cluster_size x min_samples. Raw outlier shares stay at 40-55% for every setting that yields
  more than a handful of topics: most reasoning forms one continuous semantic core.
* HDBSCAN leaves some documents unassigned (topic -1). The raw outlier rate is reported; for the
  distribution analysis outliers are re-assigned to the nearest topic by embedding similarity
  (BERTopic.reduce_outliers, strategy="embeddings").
* Also fits K-means (k=12) on the BGE embeddings as a controlled comparison: same clustering
  algorithm and k as the baseline, different representation.

Outputs
  data/interim/bertopic_labels.parquet     doc_id, topic_raw (-1 = outlier), topic (after reassignment)
  data/interim/bge_kmeans_labels.parquet   doc_id, cluster
  results/tables/bertopic_mcs_scan.csv     min_cluster_size scan
  results/tables/bertopic_topics.csv       size, top terms, tentative label
  results/tables/bertopic_representatives.xlsx
  results/tables/bertopic_by_<dim>.csv
  results/figures/fig_bertopic_*.png/.pdf

Usage:  python src/bertopic_bge.py [--no-scan]
"""
from __future__ import annotations

from paths import META_FILE, VARIANT, v  # noqa: F401  (corpus variant switch)

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

from baseline_tfidf_kmeans import fig_heatmap, npmi_coherence, save  # shared helpers & style
from figures_descriptive import BLUE, COL_W, PROVINCE_EN

import matplotlib.pyplot as plt  # noqa: E402  (backend already set by figures_descriptive)

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG, INTERIM = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "data" / "interim"
SEED = 42
MCS_GRID = [50, 100, 150, 200, 300]
MS_GRID = [3, 10]
MCS_FINAL, MS_FINAL = 150, 3
STABILITY_SEEDS = [1, 2, 3, 4]
N_TOP = 10


def reduce(emb: np.ndarray, seed: int = SEED) -> np.ndarray:
    return UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                random_state=seed).fit_transform(emb)


def vectorizer() -> CountVectorizer:
    # BERTopic fits this on one concatenated document per topic, so document-frequency cut-offs
    # (min_df/max_df) would act on topics, not judgments; frequent words are instead down-weighted
    # by ClassTfidfTransformer(reduce_frequent_words=True).
    return CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), max_features=50000)


def fit(docs: list[str], reduced: np.ndarray, mcs: int, ms: int = MS_FINAL) -> tuple[BERTopic, list[int]]:
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),  # reduced embeddings are passed in directly
        hdbscan_model=HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer(),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=40, calculate_probabilities=False, verbose=False,
        language="multilingual",  # default "english" strips every non-ASCII character before c-TF-IDF
    )
    topics, _ = model.fit_transform(docs, embeddings=reduced)
    return model, topics


def topic_words(model: BERTopic, unigram_only: bool, n: int) -> dict[int, list[str]]:
    out = {}
    for t in model.get_topics():
        if t == -1:
            continue
        words = [w for w, _ in model.get_topic(t) if not (unigram_only and " " in w)]
        out[t] = words[:n]
    return out


def reassign_outliers(topics_raw: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Give each HDBSCAN outlier (-1) the topic whose BGE centroid is most cosine-similar."""
    ids = sorted(t for t in set(topics_raw) if t != -1)
    cent = np.stack([emb[topics_raw == t].mean(0) for t in ids])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    out = topics_raw.copy()
    mask = out == -1
    out[mask] = np.array(ids)[np.argmax(emb[mask] @ cent.T, axis=1)]
    return out


def stability(docs, emb, ref_raw: np.ndarray, ref: np.ndarray) -> pd.DataFrame:
    """Refit UMAP+HDBSCAN with other seeds; ARI against the reported model."""
    rows = []
    for seed in STABILITY_SEEDS:
        _, raw = fit(docs, reduce(emb, seed), MCS_FINAL, MS_FINAL)
        raw = np.array(raw)
        both = (raw != -1) & (ref_raw != -1)
        rows.append({"umap_seed": seed, "n_topics": int(raw.max() + 1), "outlier_share": float(np.mean(raw == -1)),
                     "ari_reassigned": adjusted_rand_score(ref, reassign_outliers(raw, emb)),
                     "ari_core_docs": adjusted_rand_score(ref_raw[both], raw[both])})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def scan(docs, reduced) -> pd.DataFrame:
    rows = []
    for mcs, ms in itertools.product(MCS_GRID, MS_GRID):
        model, topics = fit(docs, reduced, mcs, ms)
        tw = topic_words(model, True, N_TOP)
        coh = npmi_coherence(list(tw.values()), pd.Series(docs)) if tw else [np.nan]
        uniq = len({w for t in tw.values() for w in t})
        rows.append({"min_cluster_size": mcs, "min_samples": ms, "n_topics": len(tw),
                     "outlier_share": float(np.mean(np.array(topics) == -1)),
                     "npmi_mean": float(np.mean(coh)), "topic_diversity": uniq / max(1, N_TOP * len(tw))})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--new-umap", action="store_true", help="refit UMAP instead of reusing the cached one")
    args = ap.parse_args()

    meta = pd.read_parquet(ROOT / "data" / "processed" / META_FILE)
    toks = pd.read_parquet(INTERIM / v("tokens.parquet"))
    emb = np.load(INTERIM / v("embeddings_bge.npy"))
    assert len(emb) == len(meta) and (toks["doc_id"].values == meta["doc_id"].values).all()
    docs = toks["tokens"].tolist()

    # controlled comparison: K-means k=12 on BGE embeddings (unit vectors -> cosine geometry)
    km = KMeans(12, n_init=10, random_state=0).fit(emb)
    pd.DataFrame({"doc_id": meta["doc_id"], "cluster": km.labels_}).to_parquet(INTERIM / v("bge_kmeans_labels.parquet"))

    # UMAP is not bit-reproducible across runs even with a fixed seed, so the reduction used for the
    # reported model is cached and reused; run-to-run variation is measured separately below.
    umap_file = INTERIM / v("umap5_bge.npy")
    if umap_file.exists() and not args.new_umap:
        reduced = np.load(umap_file)
    else:
        reduced = reduce(emb)
        np.save(umap_file, reduced)
    if not (args.no_scan and (TAB / v("bertopic_mcs_scan.csv")).exists()):
        scan(docs, reduced).round(4).to_csv(TAB / v("bertopic_mcs_scan.csv"), index=False)

    model, topics_raw = fit(docs, reduced, MCS_FINAL, MS_FINAL)
    topics_raw = np.array(topics_raw)
    topics = reassign_outliers(topics_raw, emb)
    meta["topic"] = topics
    if not args.no_scan:
        stability(docs, emb, topics_raw, topics).round(4).to_csv(TAB / v("bertopic_stability.csv"), index=False)
    pd.DataFrame({"doc_id": meta["doc_id"], "topic_raw": topics_raw, "topic": topics}).to_parquet(
        INTERIM / v("bertopic_labels.parquet"))

    # topic table — words from the fitted c-TF-IDF; labels from file if present
    label_file = TAB / v("bertopic_topic_labels.csv")
    labels = {t: f"T{t}" for t in sorted(set(topics))}
    if label_file.exists():
        labels.update(pd.read_csv(label_file).set_index("topic")["label"].to_dict())
    words15 = topic_words(model, False, 15)
    words_uni = topic_words(model, True, N_TOP)
    coh = dict(zip(words_uni, npmi_coherence(list(words_uni.values()), pd.Series(docs))))
    sizes_raw = pd.Series(topics_raw).value_counts()
    sizes = pd.Series(topics).value_counts()
    tab = pd.DataFrame({
        "topic": sorted(words15), "label": [labels[t] for t in sorted(words15)],
        "size_raw": [int(sizes_raw.get(t, 0)) for t in sorted(words15)],
        "size": [int(sizes.get(t, 0)) for t in sorted(words15)],
        "npmi": [round(coh[t], 4) for t in sorted(words15)],
        "top_terms": [" | ".join(w.replace(" ", "+") for w in words15[t]) for t in sorted(words15)],
    }).sort_values("size", ascending=False)
    tab.to_csv(TAB / v("bertopic_topics.csv"), index=False, encoding="utf-8-sig")
    print(f"topics {len(tab)}, raw outliers {np.mean(topics_raw == -1):.1%}")
    print(tab[["topic", "label", "size_raw", "size", "npmi", "top_terms"]].to_string(index=False))

    # representatives: nearest to topic centroid in embedding space (among raw members)
    reps = []
    for t in tab["topic"]:
        idx = np.where(topics_raw == t)[0]
        c = emb[idx].mean(0)
        c /= np.linalg.norm(c)
        for rank, i in enumerate(idx[np.argsort(-(emb[idx] @ c))][:5], 1):
            r = meta.iloc[i]
            reps.append({"topic": t, "label": labels[t], "rank": rank, "similarity": round(float(emb[i] @ c), 3),
                         "doc_id": r["doc_id"], "案号": r["案号"], "province": r["province"],
                         "审理程序": r["审理程序"], "reasoning": r["reasoning"]})
    pd.DataFrame(reps).to_excel(TAB / v("bertopic_representatives.xlsx"), index=False)

    # distributions & figures
    order = list(tab["label"])
    meta["label"] = meta["topic"].map(labels)
    meta["procedure"] = meta["审理程序"].where(meta["审理程序"].isin(["一审", "二审"]), "再审/其他")
    for dim in ["province_group", "year", "court_level", "procedure"]:
        pd.crosstab(meta[dim], meta["label"], normalize="index")[order].round(4).to_csv(
            TAB / v(f"bertopic_by_{dim}.csv"), encoding="utf-8-sig")
    sp = pd.crosstab(meta["province_group"], meta["label"], normalize="index")
    prov_order = [p for p in meta["province_group"].value_counts().index if p != "其他"] + ["其他"]
    sp = sp.loc[prov_order]
    fig_heatmap(sp, order, "fig_bertopic_by_province", [PROVINCE_EN[p] for p in sp.index])
    sy = pd.crosstab(meta["year"], meta["label"], normalize="index")
    fig_heatmap(sy, order, "fig_bertopic_by_year", [str(y) for y in sy.index])

    c = tab.sort_values("size")
    fig, ax = plt.subplots(figsize=(COL_W, 0.2 * len(c) + 0.8))
    ax.barh(c["label"], c["size"], height=0.7, color=BLUE)
    for y, n in enumerate(c["size"]):
        ax.text(n + 40, y, f"{n:,}", va="center", fontsize=6.5)
    ax.set_xlim(0, c["size"].max() * 1.15)
    ax.set_xlabel("Number of judgments (outliers reassigned)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_bertopic_topic_sizes")
    print("done")


if __name__ == "__main__":
    main()
