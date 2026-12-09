# Judicial Reasoning and Rural Women's Property Rights in China

DATASCI 507 final project. I use unsupervised NLP to study how Chinese courts reason in disputes
where women who married outside their village were denied a share of land compensation.

- **Data:** 17,961 court judgments from China Judgments Online, 2016–2021
- **Methods:** TF-IDF + K-means (baseline), BGE embeddings + K-means, BGE + BERTopic

## How to run

Install the packages, then run the scripts in this order from the repository root:

```bash
pip install -r requirements.txt

python src/figures_descriptive.py
python src/tokenize_text.py
python src/baseline_tfidf_kmeans.py
python src/embed_bge.py
python src/bertopic_bge.py
python src/compare_models.py

python src/detemplate.py
VARIANT=dt python src/embed_bge.py
VARIANT=dt python src/baseline_tfidf_kmeans.py
VARIANT=dt python src/bertopic_bge.py
VARIANT=dt python src/compare_models.py
python src/compare_detemplate.py

python src/province_criteria.py
```

## Data

`data/processed/judgments_clean.parquet` has one row per judgment: case number, court, province,
year, procedure, and the court's reasoning section (本院认为).

It was built from 20,520 documents exported from China Judgments Online through the Alpha legal
database. The raw files (576 MB of Word files and spreadsheets) are not included: they are too large.
The cleaned data can be rebuilt with:

```bash
python src/build_manifest.py   # combine the spreadsheets into one table
python src/preprocess.py       # keep judgments only, extract reasoning, remove duplicates
```

## Scripts

What each script does:

| Script | What it does |
|---|---|
| `figures_descriptive.py` | Descriptive figures (judgments by province, year, court level, reasoning length) |
| `tokenize_text.py` | Splits Chinese text into words with jieba |
| `baseline_tfidf_kmeans.py` | Model A: TF-IDF + K-means; chooses k, labels the clusters |
| `embed_bge.py` | Turns each judgment into a vector with the BGE model from Hugging Face |
| `bertopic_bge.py` | Model B: BGE + K-means; Model C: BERTopic |
| `compare_models.py` | Compares the three models |
| `detemplate.py` | Removes sentences that a single court copies into many judgments |
| `compare_detemplate.py` | Compares the results before and after removing those templates |
| `province_criteria.py` | Counts which legal criteria each province's judgments mention |

## Main results

- TF-IDF + K-means finds 12 clear types of reasoning that match known legal tests
  (`fig_kmeans_by_province`).
- Provinces reason differently. For example, 74% of Guizhou judgments are about taking back
  contracted land, and Hunan and Jiangxi courts often discuss the limits of village self-government
  (`fig_province_criteria`).
- 26.9% of the reasoning text is court-specific template wording. On the original text, the BGE
  models group judgments by court more than TF-IDF does. After the templates are removed, they group
  them by court less (`fig_model_comparison`, `detemplate_comparison.csv`).

## Folders

```
data/       cleaned data and UMAP cache
src/        Python scripts
```
