"""Offline top-five evaluation with training-only model selection."""

import json
import time
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from eda import dataframe_to_ieee_latex
from model import ContentBasedRecommender, DEFAULT_WEIGHTS, MANGA_PATH, RATINGS_PATH, SELECTION_PATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
RANDOM_SEED = 42
TEST_RATIO = 0.20
MIN_USER_RATINGS = 5
POSITIVE_THRESHOLD = 7
EVAL_SAMPLE_USERS = 2000
TOP_K = 5
METRICS = ["Precision@5", "Recall@5", "MAP@5", "HitRate@5"]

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



def evaluation_cohort(train, heldout, id_to_idx, size, seed):
    """Require observed positive preferences and at least one measurable held-out target."""
    known = train.loc[train.score >= POSITIVE_THRESHOLD, "user"].unique()
    positives = heldout.loc[heldout.score >= POSITIVE_THRESHOLD, ["user", "manga_id"]]
    eligible = sorted(set(known).intersection(positives.user))
    rng = np.random.default_rng(seed)
    users = rng.choice(eligible, min(size, len(eligible)), replace=False).tolist()
    if not users:
        raise ValueError("No users have positive ratings in both partitions.")
    targets = positives[positives.user.isin(users)].copy()
    targets["item_idx"] = targets.manga_id.map(id_to_idx)
    return users, targets.groupby("user").item_idx.agg(set).to_dict(), len(eligible)


def score_lists(lists, users, targets):
    return np.array([compute_ranking_metrics(items, targets[u]) for u, items in zip(users, lists)])


def model_lists(model, users, rated_only=False):
    return [model.recommend_indices_for_user(u, rated_pool_only=rated_only)[0] for u in users]


def popular_lists(train, id_to_idx, seen, users):
    """Rank by positive training votes and break equal counts by numeric catalog ID."""
    counts = train[train.score >= POSITIVE_THRESHOLD].groupby("manga_id").size()
    by_count = counts.rename("votes").reset_index().sort_values(
        ["votes", "manga_id"], ascending=[False, True]
    )
    ranked = by_count.manga_id.map(id_to_idx).tolist()
    return [list(islice((i for i in ranked if i not in seen[u]), TOP_K)) for u in users]


def random_lists(n_items, seen, users):
    rng = np.random.default_rng(RANDOM_SEED)
    lists = []
    for user in users:
        items = []
        while len(items) < min(TOP_K, n_items - len(seen[user])):
            item = int(rng.integers(n_items))
            if item not in seen[user] and item not in items:
                items.append(item)
        lists.append(items)
    return lists


def select_configuration(catalog, train, id_to_idx):
    """Select weights and exponent on an inner split before evaluating outer test ratings."""
    inner, validation = per_user_train_test_split(train, min_ratings=2, seed=43)
    users, targets, eligible = evaluation_cohort(inner, validation, id_to_idx, 500, 43)
    candidates = {"uniform": dict.fromkeys(DEFAULT_WEIGHTS, 1.0), "domain": DEFAULT_WEIGHTS}
    rows = []
    for name, weights in candidates.items():
        model = ContentBasedRecommender(weights=weights).fit(catalog, inner)
        for gamma in (1, 2, 3):
            model.gamma = gamma
            values = score_lists(model_lists(model, users), users, targets).mean(axis=0)
            rows.append({"scheme": name, "gamma": gamma, **dict(zip(METRICS, values))})
            print("Validation:", name, gamma, values.round(5), flush=True)
    # Iteration order breaks a validation tie in favor of uniform weights, then smaller gamma.
    best = max(rows, key=lambda row: row["MAP@5"])
    selected = {"scheme": best["scheme"], "gamma": best["gamma"], "weights": candidates[best["scheme"]]}
    report = dict(selected=selected, candidates=rows, users=len(users), eligible=eligible,
                  inner_train_ratings=len(inner), validation_ratings=len(validation), seed=43)
    return report


def check_cosine_similarity(recommender):
    sample = recommender.item_matrix[:50]
    return float(np.max(np.abs((sample @ sample.T).toarray() - cosine_similarity(sample))))


def plot_performance_comparison(results_df):
    full = results_df[results_df["Pool"] == "Full catalog"].set_index("Model")
    labels = {
        "Binary genres and categories": "Binary tags",
        "Combined centroid (cap 30)": "Centroid",
        "Selected model (full catalog)": "Selected",
        "Selected model without authors": "No authors",
    }
    # Keep labels and markers legible at the paper's single-column width.
    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    y = np.arange(len(full))
    for metric, marker in zip(METRICS[:3], ["o", "^", "s"]):
        ax.plot(full[metric], y, linestyle="none", marker=marker, markersize=3.7, label=metric)
    ax.set_yticks(y, [labels.get(name, name) for name in full.index], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", alpha=.25)
    ax.set_xlabel("Mean score over test users", fontsize=8)
    ax.legend(fontsize=6.4, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3,
              frameon=False, handlelength=.8, columnspacing=.8)
    fig.tight_layout(pad=.35)
    fig.savefig(FIGURES_DIR / "fig3_performance_comparison.png", dpi=300)
    plt.close(ax.figure)


def run_evaluation():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_csv(MANGA_PATH, low_memory=False).reset_index(drop=True)
    ratings = pd.read_csv(RATINGS_PATH, low_memory=False)
    id_to_idx = dict(zip(catalog.id, catalog.index))
    train, test = per_user_train_test_split(ratings)
    selection = select_configuration(catalog, train, id_to_idx)
    config = selection["selected"]
    users, targets, eligible = evaluation_cohort(train, test, id_to_idx, EVAL_SAMPLE_USERS, RANDOM_SEED)
    seen_df = train[train.user.isin(users)].assign(item_idx=lambda d: d.manga_id.map(id_to_idx))
    seen = seen_df.groupby("user").item_idx.agg(set).to_dict()
    authors = [set(str(a).split()) if pd.notna(a) else set() for a in catalog.authors_tokens]
    records, individual = [], {}

    def record(label, generate, pool="Full catalog"):
        start = time.perf_counter()
        lists = generate()
        seconds = time.perf_counter() - start
        values = score_lists(lists, users, targets)
        individual[label] = values
        distinct_authors = [len(set().union(*(authors[i] for i in items))) for items in lists]
        coverage = len(set().union(*(set(items) for items in lists)))
        records.append({"Model": label, "Pool": pool, **dict(zip(METRICS, values.mean(axis=0))),
                        "Ranking seconds": round(seconds, 2), "Distinct titles": coverage,
                        "Mean distinct authors": float(np.mean(distinct_authors))})
        print(label, values.mean(axis=0).round(5), flush=True)

    record("Random", lambda: random_lists(len(catalog), seen, users))
    record("Most popular", lambda: popular_lists(train, id_to_idx, seen, users))
    for label, mode in [
        ("Binary genres and categories", "onehot_categorical"),
        ("Pooled counts", "count_combined"), ("Pooled TF-IDF", "tfidf_pooled"),
        ("Genre TF-IDF", "tfidf_genres"), ("Synopsis TF-IDF", "tfidf_synopsis"),
    ]:
        model = ContentBasedRecommender(mode=mode, aggregation="centroid").fit(catalog, train)
        record(label, lambda: model_lists(model, users))

    model = ContentBasedRecommender(weights=config["weights"], gamma=config["gamma"]).fit(catalog, train)
    model.aggregation = "centroid"
    record("Combined centroid (cap 30)", lambda: model_lists(model, users))
    model.aggregation = "power_sim"
    selected_label = "Selected model (full catalog)"
    record(selected_label, lambda: model_lists(model, users))
    record("Selected model (rated only)", lambda: model_lists(model, users, True), "Training-rated")
    # A fixed-field ablation tests the contribution of authors with all other settings held constant.
    ablated = ContentBasedRecommender(weights={**config["weights"], "authors": 0},
                                      gamma=config["gamma"]).fit(catalog, train)
    record("Selected model without authors", lambda: model_lists(ablated, users))

    delta = individual[selected_label] - individual["Most popular"]
    rng = np.random.default_rng(617)
    boot = np.array([delta[rng.integers(len(users), size=len(users))].mean(axis=0) for _ in range(5000)])
    bounds = np.quantile(boot, [.025, .975], axis=0)
    rated = model.rated_item_mask
    outside = [sum(not rated[i] for i in targets[u]) for u in users]
    results = pd.DataFrame(records)
    results.to_csv(TABLES_DIR / "evaluation_results.csv", index=False)
    tex = results[["Model", *METRICS]].copy()
    for column in METRICS:
        tex[column] = tex[column].map("{:.4f}".format)
    (TABLES_DIR / "evaluation_results.tex").write_text(dataframe_to_ieee_latex(
        tex, "Top-five performance on held-out positive ratings", "tab:evaluation_results", "lrrrr"),
        encoding="utf-8")
    plot_performance_comparison(results)
    metadata = {
        "split": "80/20 per active user; inner 80/20 of training for selection",
        "random_seed": RANDOM_SEED, "positive_threshold": POSITIVE_THRESHOLD,
        "active_users_total": train.user.nunique(), "eligible_eval_users_total": eligible,
        "evaluated_users": len(users), "train_ratings": len(train), "test_ratings": len(test),
        "catalog_size_full": len(catalog), "catalog_size_rated": int(rated.sum()),
        "cosine_check_max_diff": check_cosine_similarity(model),
        "positive_test_events": sum(map(len, targets.values())),
        "positive_events_outside_train_pool": sum(outside),
        "users_with_positive_outside_train_pool": sum(bool(x) for x in outside),
        "model_minus_popularity_ci95": dict(zip(METRICS, bounds.T.tolist())),
        "results": records,
    }
    (TABLES_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    SELECTION_PATH.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_evaluation()
