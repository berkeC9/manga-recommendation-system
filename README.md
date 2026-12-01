# Content-Based Manga Recommendation System

Content-based recommendation system developed for the Data Mining course using the MyAnimeList Manga Details with Reviews dataset.

## Files and Folders

- `data/archive/`: Raw Kaggle CSV files (`manga_raw.csv`, `manga_cleaned.csv`, `manga_ratinga.csv`)
- `data/processed/`: Cleaned catalog and rating CSVs, summary stats, and the saved model
- `src/preprocessing.py`: Parses raw fields, cleans synopsis text, filters unrated NSFW items, and deduplicates ratings
- `src/eda.py`: Generates dataset summary tables (CSV and LaTeX) and distribution plots
- `src/model.py`: Builds TF-IDF + One-Hot item vectors and generates top-5 recommendations using Cosine Similarity
- `src/evaluate.py`: Runs 80/20 per-user train/test evaluation with Precision@5, Recall@5, and MAP@5
- `src/architecture_diagram.py`: Draws the system architecture figure for the report
- `app.py`: Streamlit interface for User-ID recommendations, item-to-item lookup, and evaluation results
- `notebooks/manga_recommendation_pipeline.ipynb`: Step-by-step summary notebook
- `outputs/figures/`: Report figures and GUI screenshot
- `outputs/tables/`: Summary and evaluation tables (CSV and LaTeX)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Setup

Large CSV files are excluded from Git. Download the Kaggle dataset (`Manga Details with Reviews`) and place `manga_raw.csv`, `manga_cleaned.csv`, and `manga_ratinga.csv` inside `data/archive/`.

## Usage

Run the scripts in order:

```bash
python src/preprocessing.py
python src/eda.py
python src/model.py
python src/evaluate.py
python src/architecture_diagram.py
```

Start the Streamlit interface:

```bash
streamlit run app.py
```
