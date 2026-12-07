"""Content-based manga recommendation model using TF-IDF, One-Hot, and Cosine Similarity."""

import json
import os
import tempfile
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANGA_PATH = PROCESSED_DIR / "manga_processed.csv"
RATINGS_PATH = PROCESSED_DIR / "ratings_processed.csv"
DEFAULT_MODEL_PATH = PROCESSED_DIR / "recommender_model.joblib"

TITLE_CLEAN_RE = re.compile(r"[^a-z0-9\s]+")

SELECTION_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_selection.json"

DEFAULT_WEIGHTS = {
    "synopsis": 1.0,
    "genres": 1.1,
    "authors": 1.5,
    "serialization": 0.8,
    "title": 0.9,
    "categorical": 0.2,
}


def clean_title_series(series):
    def _clean(val):
        if pd.isna(val):
            return ""
        folded = (
            unicodedata.normalize("NFKD", str(val))
            .encode("ascii", "ignore")
            .decode("ascii")
            .lower()
        )
        return TITLE_CLEAN_RE.sub(" ", folded).strip()

    return series.apply(_clean)


class ContentBasedRecommender:
    """Builds manga content vectors and recommends top-k items with Cosine Similarity."""

    def __init__(
        self,
        mode="tfidf_combined",
        aggregation="power_sim",
        gamma=3.0,
        positive_threshold=7,
        max_profile_items=30,
        weights=None,
    ):
        self.mode = mode
        self.aggregation = aggregation
        self.gamma = float(gamma)
        self.positive_threshold = int(positive_threshold)
        self.max_profile_items = int(max_profile_items)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

        self.manga_df = None
        self.item_matrix = None
        self.item_matrix_t = None
        self.id_to_idx = {}
        self.title_lower_to_idx = {}
        self.user_ratings = {}
        self.user_lookup = {}
        self.rated_item_mask = None
        self.vectorizers = {}

    def _build_item_matrix(self, manga_df):
        syn = manga_df["synopsis_clean"].fillna("")
        gen = manga_df["genres_tokens"].fillna("")
        auth = manga_df["authors_tokens"].fillna("")
        ser = manga_df["serialization_tokens"].fillna("")
        title_clean = clean_title_series(manga_df["title"])
        cat_df = manga_df[["media_type", "status"]].fillna("unknown")

        if self.mode == "onehot_categorical":
            gen_ohe = CountVectorizer(binary=True, min_df=2, dtype=np.float32)
            cat_ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
            x_gen = gen_ohe.fit_transform(gen)
            x_cat = cat_ohe.fit_transform(cat_df)
            self.vectorizers = {"genres_ohe": gen_ohe, "cat_ohe": cat_ohe}
            combined = hstack([x_gen, x_cat]).tocsr()
            return normalize(combined, norm="l2").astype(np.float32)

        if self.mode in {"count_combined", "tfidf_pooled"}:
            corpus = gen + " " + auth + " " + ser + " " + title_clean + " " + syn
            encoder = CountVectorizer if self.mode == "count_combined" else TfidfVectorizer
            cv = encoder(max_features=35000, min_df=2, dtype=np.float32)
            x_cv = cv.fit_transform(corpus)
            self.vectorizers = {"count": cv}
            return normalize(x_cv, norm="l2").astype(np.float32)

        if self.mode == "tfidf_genres":
            vec = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32)
            x_gen = vec.fit_transform(gen)
            self.vectorizers = {"genres_tfidf": vec}
            return normalize(x_gen, norm="l2").astype(np.float32)

        if self.mode == "tfidf_synopsis":
            vec = TfidfVectorizer(
                max_features=25000,
                min_df=3,
                max_df=0.8,
                sublinear_tf=True,
                ngram_range=(1, 2),
                dtype=np.float32,
            )
            x_syn = vec.fit_transform(syn)
            self.vectorizers = {"synopsis_tfidf": vec}
            return normalize(x_syn, norm="l2").astype(np.float32)

        if self.mode == "tfidf_combined":
            v_syn = TfidfVectorizer(
                max_features=25000,
                min_df=3,
                max_df=0.8,
                sublinear_tf=True,
                ngram_range=(1, 2),
                dtype=np.float32,
            )
            v_gen = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32)
            v_auth = TfidfVectorizer(min_df=2, dtype=np.float32)
            v_ser = TfidfVectorizer(min_df=2, dtype=np.float32)
            v_title = TfidfVectorizer(
                max_features=20000,
                min_df=2,
                ngram_range=(1, 2),
                dtype=np.float32,
            )
            v_cat = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)

            blocks = [
                v_syn.fit_transform(syn) * self.weights["synopsis"],
                v_gen.fit_transform(gen) * self.weights["genres"],
                v_auth.fit_transform(auth) * self.weights["authors"],
                v_ser.fit_transform(ser) * self.weights["serialization"],
                v_title.fit_transform(title_clean) * self.weights["title"],
                v_cat.fit_transform(cat_df) * self.weights["categorical"],
            ]
            self.vectorizers = {
                "synopsis": v_syn,
                "genres": v_gen,
                "authors": v_auth,
                "serialization": v_ser,
                "title": v_title,
                "categorical": v_cat,
            }
            combined = hstack(blocks).tocsr()
            return normalize(combined, norm="l2").astype(np.float32)

        raise ValueError(f"Unsupported mode: {self.mode}")

    def fit(self, manga_df, ratings_df=None):
        """Fit vectorizers on the manga catalog and store user rating histories."""
        self.manga_df = manga_df.reset_index(drop=True).copy()
        self.id_to_idx = {
            int(mid): idx for idx, mid in enumerate(self.manga_df["id"].values)
        }
        self._index_titles()

        self.item_matrix = self._build_item_matrix(self.manga_df)
        self.item_matrix_t = self.item_matrix.T.tocsr()

        if ratings_df is not None:
            self.set_ratings(ratings_df)

        return self

    def _index_titles(self):
        """Prefer canonical names, then full English names, then short English aliases."""
        self.tie_keys = pd.util.hash_array(self.manga_df["id"].to_numpy(dtype="int64"))
        self.title_lower_to_idx = {}
        ordered = self.manga_df.sort_values("id")
        for column in ("title", "title_en"):
            if column in ordered:
                for idx, title in ordered[column].dropna().items():
                    key = str(title).strip().casefold()
                    if key:
                        self.title_lower_to_idx.setdefault(key, idx)
        # Several adaptations can share a subtitle prefix. Prefer the primary
        # manga, then the smallest catalog ID for a reproducible lookup.
        if "title_en" in ordered:
            aliases = ordered.dropna(subset=["title_en"])
            aliases = aliases.assign(other_format=aliases.media_type.ne("manga"))
            for idx, title in aliases.sort_values(["other_format", "id"]).title_en.items():
                short, separator, _ = title.partition(":")
                if separator and short.strip():
                    self.title_lower_to_idx.setdefault(short.strip().casefold(), idx)

    def _index_users(self):
        self.user_lookup = {}
        for name in self.user_ratings:
            folded = name.casefold()
            self.user_lookup[folded] = None if folded in self.user_lookup else name

    def resolve_user(self, user_id):
        """Keep exact IDs distinct and accept unambiguous case variants."""
        key = str(user_id).strip()
        if key in self.user_ratings:
            return key
        match = self.user_lookup.get(key.casefold())
        if match is None:
            raise ValueError(f"Unknown or ambiguous user ID: '{user_id}'")
        return match

    def set_ratings(self, ratings_df):
        mapped_idx = ratings_df["manga_id"].map(self.id_to_idx)
        valid = mapped_idx.notna()
        clean = pd.DataFrame(
            {
                "user": ratings_df.loc[valid, "user"].values,
                "item_idx": mapped_idx.loc[valid].astype(np.int32).values,
                "score": ratings_df.loc[valid, "score"].astype(np.int16).values,
            }
        )

        self.user_ratings = {}
        for user, grp in clean.groupby("user", sort=False):
            self.user_ratings[str(user)] = (
                grp["item_idx"].values.astype(np.int32),
                grp["score"].values.astype(np.float32),
            )

        self._index_users()
        rated_mask = np.zeros(len(self.manga_df), dtype=bool)
        rated_mask[clean["item_idx"].unique()] = True
        self.rated_item_mask = rated_mask

    def _select_positive_history(self, item_indices, scores):
        pos_mask = scores >= self.positive_threshold
        if np.any(pos_mask):
            p_idx = item_indices[pos_mask]
            p_scores = scores[pos_mask]
            weights = p_scores - (self.positive_threshold - 1.0)
        else:
            # If the user gave no scores >= 7, use items at or above their own average
            cutoff = float(np.mean(scores))
            fallback_mask = scores >= cutoff
            p_idx = item_indices[fallback_mask]
            p_scores = scores[fallback_mask]
            weights = np.ones_like(p_scores, dtype=np.float32)

        # Match profile length across scoring rules to isolate the exponent.
        if len(p_idx) > self.max_profile_items:
            order = np.argsort(p_scores)[::-1][: self.max_profile_items]
            p_idx = p_idx[order]
            weights = weights[order]

        return p_idx, weights.astype(np.float32)

    def score_candidates_for_user(
        self,
        item_indices,
        scores,
        rated_pool_only=False,
        return_explanations=False,
    ):
        """Compute Cosine Similarity scores for all candidate manga for one user."""
        p_idx, weights = self._select_positive_history(item_indices, scores)
        explanation_data = None

        if self.aggregation == "centroid":
            profile = np.asarray(
                self.item_matrix[p_idx].multiply(weights[:, None]).sum(axis=0)
            ).ravel()
            norm = float(np.linalg.norm(profile))
            if norm > 0.0:
                profile = (profile / norm).astype(np.float32)
                cand_scores = np.asarray(self.item_matrix.dot(profile)).ravel()
            else:
                cand_scores = np.zeros(len(self.manga_df), dtype=np.float32)
        elif self.aggregation == "power_sim":
            sim_mat = self.item_matrix[p_idx].dot(self.item_matrix_t)
            if return_explanations:
                explanation_data = (p_idx, sim_mat.copy())
            if self.gamma != 1.0:
                np.maximum(sim_mat.data, 0.0, out=sim_mat.data)
                np.power(sim_mat.data, self.gamma, out=sim_mat.data)
            cand_scores = np.asarray(weights @ sim_mat).ravel() / float(weights.sum())
        else:
            raise ValueError(f"Unsupported aggregation method: {self.aggregation}")

        cand_scores = cand_scores.astype(np.float32, copy=False)
        cand_scores[item_indices] = -np.inf
        if rated_pool_only and self.rated_item_mask is not None:
            cand_scores[~self.rated_item_mask] = -np.inf

        return cand_scores, explanation_data

    def _top_indices(self, scores, top_k):
        """Resolve score ties by a stable item key, independently of catalog row order."""
        available = np.flatnonzero(np.isfinite(scores))
        k = min(top_k, len(available))
        if k <= 0:
            return available[:0]
        cutoff = np.partition(scores[available], -k)[-k]
        higher = available[scores[available] > cutoff]
        tied = available[scores[available] == cutoff]
        ties_needed = k - len(higher)
        chosen = np.concatenate([higher, tied[np.argsort(self.tie_keys[tied])[:ties_needed]]])
        return chosen[np.lexsort((self.tie_keys[chosen], -scores[chosen]))]

    def recommend_indices_for_user(self, user_id, top_k=5, rated_pool_only=False):
        key = self.resolve_user(user_id)
        item_indices, scores = self.user_ratings[key]
        cand_scores, _ = self.score_candidates_for_user(
            item_indices, scores, rated_pool_only=rated_pool_only
        )
        top_idx = self._top_indices(cand_scores, top_k)
        return top_idx, cand_scores[top_idx]

    def recommend_for_user(self, user_id, top_k=5, rated_pool_only=False):
        """Return the top-k unseen manga recommendations for a given user ID."""
        key = self.resolve_user(user_id)

        item_indices, scores = self.user_ratings[key]
        cand_scores, expl_data = self.score_candidates_for_user(
            item_indices,
            scores,
            rated_pool_only=rated_pool_only,
            return_explanations=True,
        )
        top_idx = self._top_indices(cand_scores, top_k)

        p_idx, _ = self._select_positive_history(item_indices, scores)
        if expl_data is not None:
            _, raw_sim = expl_data
            sub_sim = raw_sim[:, top_idx].toarray()
        else:
            sub_sim = self.item_matrix[p_idx].dot(self.item_matrix[top_idx].T).toarray()

        matched_reasons = []
        max_cosines = []
        for col_pos in range(len(top_idx)):
            col_sims = sub_sim[:, col_pos]
            best_rows = np.argsort(col_sims)[::-1][:2]
            reasons = []
            for r in best_rows:
                if col_sims[r] > 0.0:
                    src_title = str(self.manga_df.loc[p_idx[r], "title"])
                    reasons.append(f"{src_title} ({col_sims[r]:.2f})")
            matched_reasons.append(", ".join(reasons) if reasons else "Content match")
            max_cosines.append(float(col_sims[best_rows[0]]) if len(best_rows) else 0.0)

        result = self.manga_df.iloc[top_idx][
            [
                "id",
                "title",
                "media_type",
                "status",
                "genres_display",
                "authors_display",
                "serialization_display",
                "mean",
                "synopsis_display",
                "image_url",
            ]
        ].copy()
        result["similarity_score"] = cand_scores[top_idx]
        result["max_item_cosine"] = max_cosines
        result["matched_from"] = matched_reasons
        result["rank"] = np.arange(1, len(result) + 1)
        return result.reset_index(drop=True)

    def recommend_similar_items(self, query, top_k=5):
        """Return the top-k manga most similar to a given title or MAL ID."""
        q_idx = None
        if isinstance(query, (int, np.integer)):
            q_idx = self.id_to_idx.get(int(query))
        else:
            q_str = str(query).strip()
            if q_str.isdigit():
                q_idx = self.id_to_idx.get(int(q_str))
            if q_idx is None:
                q_idx = self.title_lower_to_idx.get(q_str.casefold())

        if q_idx is None:
            raise ValueError(f"Manga not found in catalog: '{query}'")

        sims = np.asarray(
            self.item_matrix.dot(self.item_matrix[q_idx].T).toarray()
        ).ravel()
        sims[q_idx] = -np.inf
        top_idx = self._top_indices(sims, top_k)

        query_row = self.manga_df.iloc[q_idx]
        result = self.manga_df.iloc[top_idx][
            [
                "id",
                "title",
                "media_type",
                "status",
                "genres_display",
                "authors_display",
                "serialization_display",
                "mean",
                "synopsis_display",
                "image_url",
            ]
        ].copy()
        result["similarity_score"] = sims[top_idx]
        result["rank"] = np.arange(1, len(result) + 1)
        return query_row, result.reset_index(drop=True)

    def get_user_history(self, user_id, top_n=10):
        key = self.resolve_user(user_id)
        item_indices, scores = self.user_ratings[key]
        order = np.argsort(scores)[::-1][:top_n]
        sel_idx = item_indices[order]
        history = self.manga_df.iloc[sel_idx][
            ["id", "title", "media_type", "genres_display", "authors_display", "mean"]
        ].copy()
        history["user_score"] = scores[order].astype(int)
        return history.reset_index(drop=True)

    def save(self, path=DEFAULT_MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            joblib.dump(self, temp_path, compress=3)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        model = joblib.load(path)
        # Rebuild lookup indexes for models saved before English aliases were added.
        model._index_titles()
        model._index_users()
        return model


def selected_config():
    if SELECTION_PATH.exists():
        return json.loads(SELECTION_PATH.read_text(encoding="utf-8"))["selected"]
    return {"gamma": 3.0, "weights": DEFAULT_WEIGHTS.copy()}


def train_and_save_final_model(
    manga_path=MANGA_PATH,
    ratings_path=RATINGS_PATH,
    output_path=DEFAULT_MODEL_PATH,
):
    """Fit the final TF-IDF + One-Hot model on cleaned data and save it to disk."""
    if manga_path == MANGA_PATH and ratings_path == RATINGS_PATH:
        if not manga_path.exists() or not ratings_path.exists():
            if __package__:
                from .preprocessing import run_preprocessing
            else:
                from preprocessing import run_preprocessing
            run_preprocessing()
    manga_df = pd.read_csv(manga_path, low_memory=False)
    ratings_df = pd.read_csv(ratings_path, low_memory=False)
    config = selected_config()
    model = ContentBasedRecommender(
        mode="tfidf_combined",
        aggregation="power_sim",
        gamma=config["gamma"],
        weights=config["weights"],
        positive_threshold=7,
        max_profile_items=30,
    )
    model.fit(manga_df, ratings_df)
    model.save(output_path)
    print(f"Saved model to {output_path}")
    print(f"  Catalog items: {len(manga_df):,}")
    print(f"  Feature count: {model.item_matrix.shape[1]:,}")
    print(f"  Indexed users: {len(model.user_ratings):,}")
    return model


if __name__ == "__main__":
    # Pickle the importable class even when launched as a standalone script.
    from model import train_and_save_final_model as train_model
    rec = train_model()
    sample_user = "wrath"
    print(f"\nTop 5 recommendations for '{sample_user}':")
    recs = rec.recommend_for_user(sample_user, top_k=5)
    print(recs[["rank", "title", "genres_display", "similarity_score", "matched_from"]].to_string(index=False))

    q_row, sim_df = rec.recommend_similar_items("Monster", top_k=5)
    print(f"\nTop 5 manga similar to '{q_row['title']}':")
    print(sim_df[["rank", "title", "genres_display", "similarity_score"]].to_string(index=False))
