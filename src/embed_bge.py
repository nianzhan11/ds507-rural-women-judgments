"""Step 5a: document embeddings of the court reasoning with a pretrained Chinese model (BGE).

Model: BAAI/bge-base-zh-v1.5 (Hugging Face; 768-dim; max 512 tokens). About 1 character = 1 token
for this tokenizer, and 63% of reasoning sections exceed 512 tokens, so texts are not truncated:
each is split at sentence boundaries (。；！？) into chunks of at most CHUNK_CHARS characters,
every chunk is embedded, and the document vector is the length-weighted mean of its chunk
vectors, re-normalised to unit length.

Input:  data/processed/judgments_clean.parquet
Output: data/interim/embeddings_bge.npy  (float32, n_docs x 768, row order = judgments_clean)
        data/interim/embeddings_bge_meta.json

Usage:  python src/embed_bge.py   (~15-20 min on Apple M-series GPU via MPS)
"""
from __future__ import annotations

from paths import META_FILE, VARIANT, v  # noqa: F401  (corpus variant switch)

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "BAAI/bge-base-zh-v1.5"
CHUNK_CHARS = 480  # leaves room for [CLS]/[SEP] and the occasional multi-token character
SENT_END = re.compile(r"(?<=[。；！？])")


def chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Greedy packing of sentences into chunks of <= size chars; over-long sentences are cut."""
    out, cur = [], ""
    for s in (x for x in SENT_END.split(text) if x.strip()):
        while len(s) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.append(s[:size])
            s = s[size:]
        if len(cur) + len(s) > size:
            out.append(cur)
            cur = s
        else:
            cur += s
    if cur.strip():
        out.append(cur)
    return out


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(MODEL, device=device)
    df = pd.read_parquet(ROOT / "data" / "processed" / META_FILE, columns=["doc_id", "reasoning"])

    chunks, owner, weight = [], [], []
    for i, text in enumerate(df["reasoning"]):
        for c in chunk(text):
            chunks.append(c)
            owner.append(i)
            weight.append(len(c))
    owner, weight = np.array(owner), np.array(weight, dtype=np.float32)
    print(f"{len(df)} documents -> {len(chunks)} chunks on {device}", flush=True)

    # sort by length so batches pad little; restore order afterwards
    order = np.argsort([len(c) for c in chunks])
    t0 = time.time()
    emb_sorted = model.encode([chunks[i] for i in order], batch_size=32, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True)
    emb = np.empty_like(emb_sorted)
    emb[order] = emb_sorted
    print(f"encoded in {(time.time() - t0) / 60:.1f} min", flush=True)

    doc = np.zeros((len(df), emb.shape[1]), dtype=np.float32)
    np.add.at(doc, owner, emb * weight[:, None])
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)

    out = ROOT / "data" / "interim"
    np.save(out / v("embeddings_bge.npy"), doc)
    (out / v("embeddings_bge_meta.json")).write_text(json.dumps({
        "model": MODEL, "chunk_chars": CHUNK_CHARS, "n_docs": len(df), "n_chunks": len(chunks),
        "pooling": "length-weighted mean of L2-normalised chunk embeddings, re-normalised",
        "doc_ids_first_last": [df["doc_id"].iloc[0], df["doc_id"].iloc[-1]],
    }, ensure_ascii=False, indent=2))
    print("saved", doc.shape)


if __name__ == "__main__":
    main()
