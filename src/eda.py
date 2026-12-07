"""Exploratory data analysis, summary tables, and distribution plots."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

MANGA_PATH = PROCESSED_DIR / "manga_processed.csv"
RATINGS_PATH = PROCESSED_DIR / "ratings_processed.csv"
SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"


def escape_latex(text):
    """Escape LaTeX special characters before writing table cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def dataframe_to_ieee_latex(df, caption, label, col_spec):
    """Format a DataFrame as a LaTeX table for the IEEE report."""
    headers = " & ".join(f"\\textbf{{{escape_latex(col)}}}" for col in df.columns)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\hline",
        f"{headers} \\\\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        cells = " & ".join(escape_latex(val) for val in row.values)
        lines.append(f"{cells} \\\\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def build_dataset_summary_table(manga_df, ratings_df, summary):
    """Assemble before/after catalog, rating, sparsity, and content-coverage metrics."""
    m = summary["manga"]
    r = summary["ratings"]
    user_counts = ratings_df.groupby("user").size()
    avg_syn_words = (
        manga_df["synopsis_clean"]
        .fillna("")
        .apply(lambda s: len(s.split()) if s else 0)
    )
    non_empty_syn = avg_syn_words[avg_syn_words > 0]

    rows = [
        ("Dataset Source", "MyAnimeList via Kaggle (v4, July 2023)"),
        ("Raw Manga Catalog Records", f"{m['raw_manga_rows']:,}"),
        ("Cleaned Manga Catalog Records", f"{m['processed_manga_rows']:,}"),
        ("Raw User-Manga Rating Records", f"{r['raw_rating_rows']:,}"),
        ("Cleaned User-Manga Rating Records", f"{r['processed_rating_rows']:,}"),
        ("Unique Users (Cleaned)", f"{r['processed_unique_users']:,}"),
        ("Unique Rated Manga (Cleaned)", f"{r['processed_unique_rated_manga']:,}"),
        ("Sparsity over rated titles", f"{r['interaction_sparsity'] * 100:.2f}%"),
        ("Sparsity over full catalog", f"{100 * (1 - len(ratings_df) / (len(manga_df) * len(user_counts))):.2f}%"),
        ("Rating Scale", "1 to 10 (integer)"),
        ("Mean / Median User Rating", f"{r['rating_mean']:.2f} / {r['rating_median']:.1f}"),
        ("Positive Ratings (Score 7+)", f"{r['positive_ratings_ge_7']:,} ({r['positive_ratings_ge_7'] / r['processed_rating_rows'] * 100:.1f}%)"),
        ("Median / Mean Ratings per User", f"{user_counts.median():.1f} / {user_counts.mean():.2f}"),
        ("Manga with Genre Tags", f"{m['processed_with_genres']:,} ({m['processed_with_genres'] / m['processed_manga_rows'] * 100:.1f}%)"),
        ("Manga with Cleaned Synopsis", f"{m['processed_with_synopsis']:,} ({m['processed_with_synopsis'] / m['processed_manga_rows'] * 100:.1f}%)"),
        ("Mean Tokens per Non-Empty Synopsis", f"{non_empty_syn.mean():.1f}"),
        ("Manga with Author Info", f"{m['processed_with_authors']:,} ({m['processed_with_authors'] / m['processed_manga_rows'] * 100:.1f}%)"),
    ]
    return pd.DataFrame(rows, columns=["Property", "Value"])


def build_preprocessing_impact_table(summary):
    """Summarize record counts removed or cleaned at each preprocessing stage."""
    m = summary["manga"]
    r = summary["ratings"]
    rows = [
        ("Duplicate manga IDs removed", f"{m['raw_duplicate_manga_ids']:,}"),
        ("MAL Rewrite tags stripped", f"{m['boilerplate_mal_rewrite_count']:,}"),
        ("Source attribution tags stripped", f"{m['boilerplate_source_tag_count']:,}"),
        ("Content-less manga items dropped", f"{m['dropped_no_content_manga']:,}"),
        ("NSFW and explicit items filtered", f"{m['dropped_nsfw_or_explicit_manga']:,}"),
        ("Missing user rows removed (ratings)", f"{r['raw_missing_user_rows']:,}"),
        ("Duplicate (user, manga) pairs removed", f"{r['dropped_duplicate_rating_rows']:,}"),
        ("Ratings for excluded manga removed", f"{r['dropped_orphan_rating_rows']:,}"),
    ]
    return pd.DataFrame(rows, columns=["Preprocessing Step", "Affected Records"])


def build_sample_records_table(manga_df):
    """Select the top five most-scored titles to illustrate cleaned catalog fields."""
    top = (
        manga_df.dropna(subset=["mean"])
        .sort_values(by="num_scoring_users", ascending=False)
        .head(5)
        .copy()
    )
    records = []
    for _, row in top.iterrows():
        genres = str(row["genres_display"])
        short_genres = ", ".join(genres.split(", ")[:3])
        if len(genres.split(", ")) > 3:
            short_genres += ", ..."
        authors = str(row["authors_display"]).split(", ")[0]
        records.append(
            {
                "ID": int(row["id"]),
                "Title": str(row["title"])[:24],
                "Type": str(row["media_type"]).replace("_", " ").title(),
                "Genres (Sample)": short_genres,
                "Author": authors[:20],
                "Mean": f"{row['mean']:.2f}",
            }
        )
    return pd.DataFrame(records)


def plot_rating_and_user_distribution(ratings_df):
    """Plot rating frequencies and ratings-per-user distribution."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)

    score_counts = ratings_df["score"].value_counts().sort_index()
    colors = ["#9ebcda" if s < 7 else "#2b6cb0" for s in score_counts.index]
    bars = axes[0].bar(
        score_counts.index,
        score_counts.values / 1000.0,
        color=colors,
        edgecolor="#1a365d",
        linewidth=0.6,
    )
    axes[0].set_title("(a) Distribution of User Rating Scores")
    axes[0].set_xlabel("Rating Score (1-10)")
    axes[0].set_ylabel("Number of Ratings (Thousands)")
    axes[0].set_xticks(range(1, 11))
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].axvline(6.5, color="#c53030", linestyle="--", linewidth=1.1, label="Positive threshold (>=7)")
    axes[0].legend(frameon=True, fontsize=9)
    for bar, val in zip(bars, score_counts.values):
        pct = val / len(ratings_df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    axes[0].set_ylim(0, max(score_counts.values / 1000.0) * 1.15)

    user_counts = ratings_df.groupby("user").size()
    bins = np.unique(np.round(np.logspace(0, np.log10(user_counts.max() + 1), 28))).astype(int)
    axes[1].hist(user_counts, bins=bins, color="#3182ce", edgecolor="#1a365d", linewidth=0.5, alpha=0.85)
    axes[1].set_xscale("log")
    axes[1].set_title("(b) Ratings per User Distribution (Log Scale)")
    axes[1].set_xlabel("Number of Ratings per User (log scale)")
    axes[1].set_ylabel("Number of Users")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    med_val = user_counts.median()
    mean_val = user_counts.mean()
    axes[1].axvline(med_val, color="#dd6b20", linestyle="--", linewidth=1.2, label=f"Median ({med_val:.0f})")
    axes[1].axvline(mean_val, color="#c53030", linestyle=":", linewidth=1.4, label=f"Mean ({mean_val:.1f})")
    axes[1].legend(frameon=True, fontsize=9)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig1_rating_and_user_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_content_features(manga_df):
    """Plot top 15 genres and media type counts."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    genre_counter = Counter()
    for val in manga_df["genres_display"].dropna():
        for g in str(val).split(", "):
            g = g.strip()
            if g:
                genre_counter[g] += 1

    top_genres = genre_counter.most_common(15)[::-1]
    g_labels = [x[0] for x in top_genres]
    g_counts = [x[1] / 1000.0 for x in top_genres]
    axes[0].barh(g_labels, g_counts, color="#2b6cb0", edgecolor="#1a365d", linewidth=0.5)
    axes[0].set_title("(a) Top 15 Manga Genres / Tags")
    axes[0].set_xlabel("Number of Manga (Thousands)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    media_counts = manga_df["media_type"].value_counts()[::-1]
    m_labels = [m.replace("_", " ").title() for m in media_counts.index]
    m_vals = media_counts.values / 1000.0
    bars = axes[1].barh(m_labels, m_vals, color="#4a5568", edgecolor="#1a202c", linewidth=0.5)
    axes[1].set_title("(b) Catalog Distribution by Media Type")
    axes[1].set_xlabel("Number of Manga (Thousands)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, media_counts.values):
        axes[1].text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            fontsize=8,
        )
    axes[1].set_xlim(0, max(m_vals) * 1.18)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig2_content_feature_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_eda():
    """Generate dataset summary tables and EDA plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    manga_df = pd.read_csv(MANGA_PATH, low_memory=False)
    ratings_df = pd.read_csv(RATINGS_PATH, low_memory=False)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    summary_table = build_dataset_summary_table(manga_df, ratings_df, summary)
    summary_table.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)
    (TABLES_DIR / "dataset_summary.tex").write_text(
        dataframe_to_ieee_latex(
            summary_table,
            caption="Summary of the MyAnimeList Manga Dataset Before and After Preprocessing",
            label="tab:dataset_summary",
            col_spec="lr",
        ),
        encoding="utf-8",
    )

    impact_table = build_preprocessing_impact_table(summary)
    impact_table.to_csv(TABLES_DIR / "preprocessing_impact.csv", index=False)
    (TABLES_DIR / "preprocessing_impact.tex").write_text(
        dataframe_to_ieee_latex(
            impact_table,
            caption="Summary of Data Cleaning and Preprocessing Steps",
            label="tab:preprocessing_impact",
            col_spec="lr",
        ),
        encoding="utf-8",
    )

    sample_table = build_sample_records_table(manga_df)
    sample_table.to_csv(TABLES_DIR / "sample_manga_records.csv", index=False)
    (TABLES_DIR / "sample_manga_records.tex").write_text(
        dataframe_to_ieee_latex(
            sample_table,
            caption="Sample Preprocessed Manga Catalog Records",
            label="tab:sample_records",
            col_spec="rllllr",
        ),
        encoding="utf-8",
    )

    fig1 = plot_rating_and_user_distribution(ratings_df)
    fig2 = plot_content_features(manga_df)

    print("Saved EDA tables and plots:")
    print(f"  {TABLES_DIR / 'dataset_summary.csv'}")
    print(f"  {TABLES_DIR / 'preprocessing_impact.csv'}")
    print(f"  {TABLES_DIR / 'sample_manga_records.csv'}")
    print(f"  {fig1}")
    print(f"  {fig2}")


if __name__ == "__main__":
    run_eda()
