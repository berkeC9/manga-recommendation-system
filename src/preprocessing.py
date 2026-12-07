"""Cleaning and text preprocessing for the MyAnimeList manga dataset."""

import ast
import html
import json
import re
from tempfile import TemporaryDirectory
import unicodedata
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "archive"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_MANGA_PATH = RAW_DIR / "manga_raw.csv"
RAW_RATINGS_PATH = RAW_DIR / "manga_ratinga.csv"

PROCESSED_MANGA_PATH = PROCESSED_DIR / "manga_processed.csv"
PROCESSED_RATINGS_PATH = PROCESSED_DIR / "ratings_processed.csv"
SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"

MAL_REWRITE_RE = re.compile(r"\[Written by MAL Rewrite\]", re.IGNORECASE)
SOURCE_TAG_RE = re.compile(r"\(Source:[^)]+\)", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NUMBER_TOKEN_RE = re.compile(r"\b\d+[a-z]*\b", re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def fold_unicode(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def ensure_nltk_resources():
    for path, package in [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.data.find(path + ".zip")
            except LookupError:
                nltk.download(package, quiet=True, raise_on_error=True)


def safe_literal_eval(value):
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def to_token(text, prefix=""):
    folded = fold_unicode(text.strip()).lower()
    cleaned = TOKEN_CLEAN_RE.sub("_", folded).strip("_")
    if not cleaned:
        return ""
    return f"{prefix}{cleaned}" if prefix else cleaned


def parse_genres(raw_value):
    # Keep both readable names for display and underscore tokens for TF-IDF
    items = safe_literal_eval(raw_value)
    names = []
    tokens = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)
                tok = to_token(name)
                if tok:
                    tokens.append(tok)
    return ", ".join(names), " ".join(tokens)


def parse_authors(raw_value):
    items = safe_literal_eval(raw_value)
    names = []
    tokens = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        node = item.get("node", {})
        if not isinstance(node, dict):
            continue
        first = str(node.get("first_name", "")).strip()
        last = str(node.get("last_name", "")).strip()
        full_name = f"{first} {last}".strip()
        if full_name and full_name not in seen:
            seen.add(full_name)
            names.append(full_name)
            tok = to_token(full_name, prefix="author_")
            if tok:
                tokens.append(tok)
    return ", ".join(names), " ".join(tokens)


def parse_serialization(raw_value):
    items = safe_literal_eval(raw_value)
    names = []
    tokens = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        node = item.get("node", {})
        if not isinstance(node, dict):
            continue
        name = str(node.get("name", "")).strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
            tok = to_token(name, prefix="mag_")
            if tok:
                tokens.append(tok)
    return ", ".join(names), " ".join(tokens)


def strip_boilerplate(text):
    # Remove recurring MAL source tags and URLs from synopses
    if pd.isna(text):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = MAL_REWRITE_RE.sub(" ", cleaned)
    cleaned = SOURCE_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class TextPreprocessor:
    """Lowercases text, strips punctuation and stopwords, and lemmatizes tokens."""

    def __init__(self):
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        self._lemma_cache = {}

    def _lemmatize(self, token):
        if token not in self._lemma_cache:
            self._lemma_cache[token] = self.lemmatizer.lemmatize(token)
        return self._lemma_cache[token]

    def clean(self, text):
        if not text:
            return ""
        folded = fold_unicode(text).lower()
        no_numbers = NUMBER_TOKEN_RE.sub(" ", folded)
        alpha_only = NON_ALPHA_RE.sub(" ", no_numbers)
        processed = []
        for tok in alpha_only.split():
            if len(tok) < 2 or tok in self.stop_words:
                continue
            lemma = self._lemmatize(tok)
            if len(lemma) >= 2 and lemma not in self.stop_words:
                processed.append(lemma)
        return " ".join(processed)


def preprocess_manga(raw_df):
    """Clean raw manga records and build normalized text/metadata fields."""
    stats = {
        "raw_manga_rows": int(len(raw_df)),
        "raw_unique_manga_ids": int(raw_df["id"].nunique()),
        "raw_duplicate_manga_ids": int(raw_df["id"].duplicated().sum()),
        "raw_missing_synopsis": int(raw_df["synopsis"].isna().sum()),
        "raw_missing_genres": int(raw_df["genres"].isna().sum()),
        "raw_missing_authors": int(
            (raw_df["authors"].isna() | (raw_df["authors"].astype(str) == "[]")).sum()
        ),
        "raw_missing_serialization": int(
            (
                raw_df["serialization"].isna()
                | (raw_df["serialization"].astype(str) == "[]")
            ).sum()
        ),
        "raw_missing_mean": int(raw_df["mean"].isna().sum()),
        "boilerplate_mal_rewrite_count": int(
            raw_df["synopsis"]
            .dropna()
            .astype(str)
            .str.contains(MAL_REWRITE_RE)
            .sum()
        ),
        "boilerplate_source_tag_count": int(
            raw_df["synopsis"]
            .dropna()
            .astype(str)
            .str.contains(SOURCE_TAG_RE)
            .sum()
        ),
    }

    df = raw_df.drop_duplicates(subset=["id"], keep="first").copy()
    df["id"] = df["id"].astype(int)
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["title_en"] = df["alternative_titles_en"].fillna("").astype(str).str.strip()

    genres_parsed = df["genres"].apply(parse_genres)
    df["genres_display"] = [g[0] for g in genres_parsed]
    df["genres_tokens"] = [g[1] for g in genres_parsed]

    authors_parsed = df["authors"].apply(parse_authors)
    df["authors_display"] = [a[0] for a in authors_parsed]
    df["authors_tokens"] = [a[1] for a in authors_parsed]

    serial_parsed = df["serialization"].apply(parse_serialization)
    df["serialization_display"] = [s[0] for s in serial_parsed]
    df["serialization_tokens"] = [s[1] for s in serial_parsed]

    df["synopsis_display"] = df["synopsis"].apply(strip_boilerplate)
    text_prep = TextPreprocessor()
    df["synopsis_clean"] = df["synopsis_display"].apply(text_prep.clean)

    df["media_type"] = df["media_type"].fillna("unknown").astype(str).str.strip().str.lower()
    df["status"] = df["status"].fillna("unknown").astype(str).str.strip().str.lower()
    df["nsfw"] = df["nsfw"].fillna("unknown").astype(str).str.strip().str.lower()

    df["image_url"] = (
        df["main_picture_medium"]
        .fillna(df["main_picture_large"])
        .fillna("")
        .astype(str)
        .str.strip()
    )

    has_content = (
        (df["genres_tokens"] != "")
        | (df["synopsis_clean"] != "")
        | (df["authors_tokens"] != "")
    )
    dropped_no_content = int((~has_content).sum())
    df = df.loc[has_content].copy()

    # Keep nsfw='white' items and remove explicit hentai records (99.96% of rated manga are white)
    is_safe = (df["nsfw"] == "white") & (
        ~df["genres_tokens"].str.contains(r"\bhentai\b", regex=True)
    )
    dropped_nsfw = int((~is_safe).sum())
    df = df.loc[is_safe].copy()

    keep_cols = [
        "id",
        "title",
        "title_en",
        "media_type",
        "status",
        "nsfw",
        "genres_display",
        "genres_tokens",
        "authors_display",
        "authors_tokens",
        "serialization_display",
        "serialization_tokens",
        "synopsis_display",
        "synopsis_clean",
        "mean",
        "rank",
        "popularity",
        "num_list_users",
        "num_scoring_users",
        "num_volumes",
        "num_chapters",
        "start_date",
        "image_url",
    ]
    df = df[keep_cols].reset_index(drop=True)

    stats["dropped_no_content_manga"] = dropped_no_content
    stats["dropped_nsfw_or_explicit_manga"] = dropped_nsfw
    stats["processed_manga_rows"] = int(len(df))
    stats["processed_with_genres"] = int((df["genres_tokens"] != "").sum())
    stats["processed_with_synopsis"] = int((df["synopsis_clean"] != "").sum())
    stats["processed_with_authors"] = int((df["authors_tokens"] != "").sum())
    stats["processed_with_serialization"] = int((df["serialization_tokens"] != "").sum())

    return df, stats


def preprocess_ratings(raw_ratings, valid_manga_ids):
    """Remove invalid, duplicate, and unmatched user-manga ratings."""
    stats = {
        "raw_rating_rows": int(len(raw_ratings)),
        "raw_unique_users": int(raw_ratings["user"].nunique(dropna=True)),
        "raw_unique_rated_manga": int(raw_ratings["manga_id"].nunique(dropna=True)),
        "raw_missing_user_rows": int(raw_ratings["user"].isna().sum()),
        "raw_missing_score_rows": int(raw_ratings["score"].isna().sum()),
        "raw_duplicate_user_manga_pairs": int(
            raw_ratings.duplicated(subset=["user", "manga_id"]).sum()
        ),
    }

    df = raw_ratings[["user", "manga_id", "score"]].copy()
    df = df.dropna(subset=["user", "manga_id", "score"])
    df["user"] = df["user"].astype(str).str.strip()
    df = df[df["user"] != ""]
    df["manga_id"] = df["manga_id"].astype(int)
    df["score"] = df["score"].astype(int)

    invalid_score_mask = ~df["score"].between(1, 10)
    stats["dropped_invalid_score_rows"] = int(invalid_score_mask.sum())
    df = df.loc[~invalid_score_mask]

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["user", "manga_id"], keep="first")
    stats["dropped_duplicate_rating_rows"] = int(before_dedup - len(df))

    in_catalog_mask = df["manga_id"].isin(valid_manga_ids)
    stats["dropped_orphan_rating_rows"] = int((~in_catalog_mask).sum())
    stats["dropped_orphan_manga_ids"] = int(
        df.loc[~in_catalog_mask, "manga_id"].nunique()
    )
    df = df.loc[in_catalog_mask].reset_index(drop=True)

    n_users = int(df["user"].nunique())
    n_items = int(df["manga_id"].nunique())
    n_ratings = int(len(df))
    sparsity = 1.0 - (n_ratings / (n_users * n_items)) if n_users and n_items else 0.0

    stats["processed_rating_rows"] = n_ratings
    stats["processed_unique_users"] = n_users
    stats["processed_unique_rated_manga"] = n_items
    stats["interaction_sparsity"] = round(float(sparsity), 6)
    stats["rating_mean"] = round(float(df["score"].mean()), 4)
    stats["rating_median"] = float(df["score"].median())
    stats["rating_std"] = round(float(df["score"].std()), 4)
    stats["positive_ratings_ge_7"] = int((df["score"] >= 7).sum())
    stats["positive_ratings_ge_8"] = int((df["score"] >= 8).sum())

    return df, stats


def run_preprocessing():
    """Run preprocessing on raw CSV files and save cleaned datasets."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Read the two related tables from the same dataset directory.
    for directory in (RAW_DIR, PROJECT_ROOT / "data", PROJECT_ROOT):
        manga_path = directory / RAW_MANGA_PATH.name
        ratings_path = directory / RAW_RATINGS_PATH.name
        if manga_path.is_file() and ratings_path.is_file():
            break
    else:
        raise FileNotFoundError(
            "Place manga_raw.csv and manga_ratinga.csv from Kaggle dataset "
            "ddmasterdon/manga-2023-details-with-review (v4) together in data/archive/."
        )
    print(f"Loading raw manga catalog from {manga_path}...")
    raw_manga = pd.read_csv(manga_path, low_memory=False)
    manga_df, manga_stats = preprocess_manga(raw_manga)

    print(f"Loading raw ratings from {ratings_path}...")
    raw_ratings = pd.read_csv(ratings_path, low_memory=False)
    valid_ids = set(manga_df["id"].tolist())
    ratings_df, rating_stats = preprocess_ratings(raw_ratings, valid_ids)

    summary = {"manga": manga_stats, "ratings": rating_stats}
    # Complete serialization before publishing a table that other entry points can open.
    with TemporaryDirectory(dir=PROCESSED_DIR) as tmp:
        staging = Path(tmp)
        manga_df.to_csv(staging / PROCESSED_MANGA_PATH.name, index=False)
        ratings_df.to_csv(staging / PROCESSED_RATINGS_PATH.name, index=False)
        (staging / SUMMARY_PATH.name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for target in (PROCESSED_MANGA_PATH, PROCESSED_RATINGS_PATH, SUMMARY_PATH):
            (staging / target.name).replace(target)

    print(f"Saved cleaned manga catalog: {PROCESSED_MANGA_PATH} ({len(manga_df):,} rows)")
    print(f"Saved cleaned ratings: {PROCESSED_RATINGS_PATH} ({len(ratings_df):,} rows)")
    print(f"Saved summary stats: {SUMMARY_PATH}")
    return summary


if __name__ == "__main__":
    run_preprocessing()
