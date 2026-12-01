"""Train/test evaluation (80/20 split) using Precision@5, Recall@5, and MAP@5."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from eda import dataframe_to_ieee_latex
from model import ContentBasedRecommender, MANGA_PATH, RATINGS_PATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

RANDOM_SEED = 42
TEST_RATIO = 0.20
MIN_USER_RATINGS = 5
POSITIVE_THRESHOLD = 7
EVAL_SAMPLE_USERS = 2000
TOP_K = 5


def per_user_train_test_split(
    ratings_df,
    test_ratio=TEST_RATIO,
    min_ratings=MIN_USER_RATINGS,
    seed=RANDOM_SEED,
):
    """Split each user's ratings into 80% training and 20% testing."""
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for _, grp in ratings_df.groupby("user", sort=False):
        if len(grp) < min_ratings:
            continue
        idx = grp.index.values.copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_indices.append(idx[:n_test])
        train_indices.append(idx[n_test:])

    train_df = ratings_df.loc[np.concatenate(train_indices)].reset_index(drop=True)
    test_df = ratings_df.loc[np.concatenate(test_indices)].reset_index(drop=True)
    return train_df, test_df


def compute_ranking_metrics(recommended_items, relevant_items, k=TOP_K):
    """Compute Precision@k, Recall@k, AP@k, and Hit@k for one user."""
    top_items = recommended_items[:k]
    hits = 0
    ap_sum = 0.0
    for rank, item_idx in enumerate(top_items, start=1):
        if int(item_idx) in relevant_items:
            hits += 1
            ap_sum += hits / rank

    precision_k = hits / float(k)
    recall_k = hits / float(len(relevant_items))
    ap_k = ap_sum / float(min(k, len(relevant_items)))
    hit_k = 1.0 if hits > 0 else 0.0
    return precision_k, recall_k, ap_k, hit_k


def evaluate_random_baseline(
    n_catalog, eval_users, train_seen_map, test_rel_map, seed=RANDOM_SEED
):
    rng = np.random.default_rng(seed)
    p_list, r_list, ap_list, hr_list = [], [], [], []
    all_items = np.arange(n_catalog)

    for user in eval_users:
        seen = train_seen_map[user]
        rel = test_rel_map[user]
        picks = []
        while len(picks) < TOP_K:
            cand = int(rng.choice(all_items))
            if cand not in seen and cand not in picks:
                picks.append(cand)
        p, r, ap, hr = compute_ranking_metrics(np.array(picks), rel, TOP_K)
        p_list.append(p)
        r_list.append(r)
        ap_list.append(ap)
        hr_list.append(hr)

    return {
        "Precision@5": float(np.mean(p_list)),
        "Recall@5": float(np.mean(r_list)),
        "MAP@5": float(np.mean(ap_list)),
        "HitRate@5": float(np.mean(hr_list)),
    }


def evaluate_model(recommender, eval_users, test_rel_map, rated_pool_only=False):
    p_list, r_list, ap_list, hr_list = [], [], [], []

    for user in eval_users:
        rel = test_rel_map[user]
        top_idx, _ = recommender.recommend_indices_for_user(
            user, top_k=TOP_K, rated_pool_only=rated_pool_only
        )
        p, r, ap, hr = compute_ranking_metrics(top_idx, rel, TOP_K)
        p_list.append(p)
        r_list.append(r)
        ap_list.append(ap)
        hr_list.append(hr)

    return {
        "Precision@5": float(np.mean(p_list)),
        "Recall@5": float(np.mean(r_list)),
        "MAP@5": float(np.mean(ap_list)),
        "HitRate@5": float(np.mean(hr_list)),
    }


def check_cosine_similarity(recommender):
    # Sanity check that dot products on L2-normalized rows match sklearn cosine_similarity
    sample_x = recommender.item_matrix[:50]
    dot_sim = sample_x.dot(sample_x.T).toarray()
    sk_sim = cosine_similarity(sample_x)
    return float(np.max(np.abs(dot_sim - sk_sim)))


def plot_performance_comparison(results_df):
    """Plot Precision@5, Recall@5, and MAP@5 across all compared methods."""
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10})
    plot_df = results_df[results_df["Model"] != "TF-IDF + One-Hot (gamma=3, Rated Only)"].copy()

    short_names = {
        "Random Baseline": "Random\nBaseline",
        "One-Hot (Genres + Type + Status)": "One-Hot\n(Genres+Cat)",
        "CountVectorizer (Combined)": "CountVec\n(Combined)",
        "TF-IDF (Genres Only)": "TF-IDF\n(Genres)",
        "TF-IDF (Synopsis Only)": "TF-IDF\n(Synopsis)",
        "TF-IDF + One-Hot (User Centroid)": "TF-IDF+OHE\nCentroid\n(\u03b3=1)",
        "TF-IDF + One-Hot (Weighted Cos, gamma=2)": "TF-IDF+OHE\nWeighted\n(\u03b3=2)",
        "TF-IDF + One-Hot (Weighted Cos, gamma=3)": "TF-IDF+OHE\nWeighted\n(\u03b3=3)",
    }
    labels = [short_names.get(m, m) for m in plot_df["Model"]]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 4.7), dpi=300)
    b1 = ax.bar(x - width, plot_df["Precision@5"], width, label="Precision@5", color="#2b6cb0", edgecolor="#1a365d", linewidth=0.5)
    b2 = ax.bar(x, plot_df["Recall@5"], width, label="Recall@5", color="#dd6b20", edgecolor="#7b341e", linewidth=0.5)
    b3 = ax.bar(x + width, plot_df["MAP@5"], width, label="MAP@5", color="#2f855a", edgecolor="#1c4532", linewidth=0.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.004:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.0012,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )

    ax.set_title("Comparison of Vectorization and Similarity Methods (Full Catalog)")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(plot_df[["Precision@5", "Recall@5", "MAP@5"]].max()) * 1.24)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left", fontsize=9)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig3_performance_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_evaluation():
    """Run 80/20 train/test evaluation and save results tables and chart."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned catalog and ratings...")
    manga_df = pd.read_csv(MANGA_PATH, low_memory=False)
    ratings_df = pd.read_csv(RATINGS_PATH, low_memory=False)

    # Shuffle catalog order so equal similarity ties do not favor early MAL IDs
    rng = np.random.default_rng(RANDOM_SEED)
    manga_df = manga_df.iloc[rng.permutation(len(manga_df))].reset_index(drop=True)
    id_to_idx = {int(mid): idx for idx, mid in enumerate(manga_df["id"].values)}

    train_df, test_df = per_user_train_test_split(ratings_df)
    print(
        f"80/20 split: users={train_df['user'].nunique():,}, "
        f"train={len(train_df):,}, test={len(test_df):,}"
    )

    train_pos_users = set(train_df.loc[train_df["score"] >= POSITIVE_THRESHOLD, "user"].unique())
    test_pos_df = test_df[test_df["score"] >= POSITIVE_THRESHOLD].copy()
    test_pos_df["item_idx"] = test_pos_df["manga_id"].map(id_to_idx)
    test_pos_users = set(test_pos_df["user"].unique())

    eligible_users = sorted(train_pos_users & test_pos_users)
    rng_users = np.random.default_rng(RANDOM_SEED)
    if len(eligible_users) > EVAL_SAMPLE_USERS:
        eval_users = list(rng_users.choice(eligible_users, size=EVAL_SAMPLE_USERS, replace=False))
    else:
        eval_users = eligible_users

    print(f"Eligible test users: {len(eligible_users):,} | Evaluated sample: {len(eval_users):,}")

    eval_user_set = set(eval_users)
    test_rel_map = {
        str(u): set(g["item_idx"].astype(int).tolist())
        for u, g in test_pos_df[test_pos_df["user"].isin(eval_user_set)].groupby("user", sort=False)
    }
    train_eval_sub = train_df[train_df["user"].isin(eval_user_set)].copy()
    train_eval_sub["item_idx"] = train_eval_sub["manga_id"].map(id_to_idx)
    train_seen_map = {
        str(u): set(g["item_idx"].astype(int).tolist())
        for u, g in train_eval_sub.groupby("user", sort=False)
    }

    records = []

    t0 = time.time()
    rand_res = evaluate_random_baseline(len(manga_df), eval_users, train_seen_map, test_rel_map)
    records.append({"Model": "Random Baseline", **rand_res, "Time (s)": round(time.time() - t0, 1)})
    print(f"Random Baseline                           | P@5={rand_res['Precision@5']:.4f} | R@5={rand_res['Recall@5']:.4f} | MAP@5={rand_res['MAP@5']:.4f}")

    experiments = [
        ("One-Hot (Genres + Type + Status)", "onehot_categorical", "centroid", 1.0, False),
        ("CountVectorizer (Combined)", "count_combined", "centroid", 1.0, False),
        ("TF-IDF (Genres Only)", "tfidf_genres", "centroid", 1.0, False),
        ("TF-IDF (Synopsis Only)", "tfidf_synopsis", "centroid", 1.0, False),
        ("TF-IDF + One-Hot (User Centroid)", "tfidf_combined", "centroid", 1.0, False),
        ("TF-IDF + One-Hot (Weighted Cos, gamma=2)", "tfidf_combined", "power_sim", 2.0, False),
        ("TF-IDF + One-Hot (Weighted Cos, gamma=3)", "tfidf_combined", "power_sim", 3.0, False),
        ("TF-IDF + One-Hot (gamma=3, Rated Only)", "tfidf_combined", "power_sim", 3.0, True),
    ]

    cached_models = {}
    cosine_max_diff = None

    for label, mode, agg, gamma, rated_only in experiments:
        t1 = time.time()
        if mode in cached_models:
            rec = cached_models[mode]
            rec.aggregation = agg
            rec.gamma = gamma
        else:
            rec = ContentBasedRecommender(
                mode=mode,
                aggregation=agg,
                gamma=gamma,
                positive_threshold=POSITIVE_THRESHOLD,
            )
            rec.fit(manga_df, train_df)
            cached_models[mode] = rec
            if mode == "tfidf_combined":
                cosine_max_diff = check_cosine_similarity(rec)

        metrics = evaluate_model(rec, eval_users, test_rel_map, rated_pool_only=rated_only)
        elapsed = round(time.time() - t1, 1)
        records.append({"Model": label, **metrics, "Time (s)": elapsed})
        print(
            f"{label:42s} | P@5={metrics['Precision@5']:.4f} | "
            f"R@5={metrics['Recall@5']:.4f} | MAP@5={metrics['MAP@5']:.4f} | "
            f"HR@5={metrics['HitRate@5']:.4f} ({elapsed:.1f}s)"
        )

    results_df = pd.DataFrame(records)
    results_df.to_csv(TABLES_DIR / "evaluation_results.csv", index=False)

    latex_df = results_df[["Model", "Precision@5", "Recall@5", "MAP@5", "HitRate@5"]].copy()
    for col in ["Precision@5", "Recall@5", "MAP@5", "HitRate@5"]:
        latex_df[col] = latex_df[col].map(lambda v: f"{v:.4f}")
    (TABLES_DIR / "evaluation_results.tex").write_text(
        dataframe_to_ieee_latex(
            latex_df,
            caption="Top-5 Recommendation Performance Comparison (80/20 Split, 2,000 Test Users)",
            label="tab:evaluation_results",
            col_spec="lrrrr",
        ),
        encoding="utf-8",
    )

    fig_path = plot_performance_comparison(results_df)

    eval_meta = {
        "split": "80% train / 20% test per user (min 5 ratings)",
        "random_seed": RANDOM_SEED,
        "positive_threshold": POSITIVE_THRESHOLD,
        "active_users_total": int(train_df["user"].nunique()),
        "eligible_eval_users_total": int(len(eligible_users)),
        "evaluated_users": int(len(eval_users)),
        "train_ratings": int(len(train_df)),
        "test_ratings": int(len(test_df)),
        "catalog_size_full": int(len(manga_df)),
        "catalog_size_rated": int(cached_models["tfidf_combined"].rated_item_mask.sum()),
        "cosine_check_max_diff": cosine_max_diff,
        "results": records,
    }
    with open(TABLES_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_meta, f, indent=2)

    print(f"\nCosine similarity check max diff vs sklearn: {cosine_max_diff:.2e}")
    print(f"Saved evaluation table: {TABLES_DIR / 'evaluation_results.tex'}")
    print(f"Saved performance chart: {fig_path}")
    return results_df


if __name__ == "__main__":
    run_evaluation()
