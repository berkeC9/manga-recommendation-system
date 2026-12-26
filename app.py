"""Streamlit GUI for the content-based manga recommendation system."""

import difflib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import (
    DEFAULT_MODEL_PATH,
    selected_config,
    ContentBasedRecommender,
    train_and_save_final_model,
)

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

SAMPLE_USERS = ["alixlefifou", "wrath", "William_", "Ginch1ka", "revanthtrip"]
SAMPLE_MANGA = ["Monster", "Berserk", "One Piece", "Death Note", "Shingeki no Kyojin"]

st.set_page_config(
    page_title="Manga Content-Based Recommender",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading recommendation model...")
def load_recommender():
    """Load the persisted model when its hyperparameters match validation selection."""
    if DEFAULT_MODEL_PATH.exists():
        rec = ContentBasedRecommender.load(DEFAULT_MODEL_PATH)
        config = selected_config()
        if rec.gamma == config["gamma"] and rec.weights == config["weights"]:
            return rec
    return train_and_save_final_model()


@st.cache_data
def load_evaluation_results():
    """Read saved offline evaluation metrics and split metadata if available."""
    csv_path = TABLES_DIR / "evaluation_results.csv"
    json_path = TABLES_DIR / "evaluation_summary.json"
    eval_df = pd.read_csv(csv_path) if csv_path.exists() else None
    eval_meta = (
        json.loads(json_path.read_text(encoding="utf-8"))
        if json_path.exists()
        else None
    )
    return eval_df, eval_meta


def format_label(raw):
    return str(raw).replace("_", " ").title()


def render_manga_card(row, show_reason=True):
    """Render a recommendation card with cover image, metadata, score, and synopsis."""
    rank = int(row["rank"])
    title = str(row["title"])
    manga_id = int(row["id"])
    media_type = format_label(row["media_type"])
    status = format_label(row["status"])
    authors = (
        str(row["authors_display"])
        if pd.notna(row["authors_display"]) and str(row["authors_display"]).strip()
        else "Unknown"
    )
    magazine = (
        str(row["serialization_display"])
        if pd.notna(row["serialization_display"])
        and str(row["serialization_display"]).strip()
        else "N/A"
    )
    genres = (
        str(row["genres_display"])
        if pd.notna(row["genres_display"]) and str(row["genres_display"]).strip()
        else "Unspecified"
    )
    mean_score = f"{row['mean']:.2f}" if pd.notna(row["mean"]) else "N/A"
    image_url = str(row["image_url"]).strip() if pd.notna(row["image_url"]) else ""
    synopsis = str(row["synopsis_display"]).strip() if pd.notna(row["synopsis_display"]) else ""

    with st.container(border=True):
        col_img, col_info = st.columns([1, 6.2], gap="medium")
        with col_img:
            if image_url.startswith("http"):
                st.image(image_url, width=100)
            else:
                st.caption("No cover image")

        with col_info:
            head_left, head_right = st.columns([3.8, 2.2])
            with head_left:
                st.markdown(f"#### #{rank}. {title}")
            with head_right:
                if show_reason and "max_item_cosine" in row:
                    st.caption(
                        f"**Score:** {row['similarity_score']:.4f} | **Peak Cosine:** {row['max_item_cosine']:.2f}"
                    )
                else:
                    st.caption(f"**Cosine Similarity:** {row['similarity_score']:.4f}")

            st.caption(
                f"MAL ID: {manga_id} | Type: {media_type} | Status: {status} | MAL Mean: {mean_score}"
            )
            st.caption(f"Author: {authors} | Magazine: {magazine}")
            st.markdown(f"**Genres:** {genres}")

            if show_reason and "matched_from" in row and pd.notna(row["matched_from"]):
                st.markdown(f"**Similar to your rated manga:** {row['matched_from']}")

            if synopsis:
                preview = (
                    synopsis
                    if len(synopsis) <= 420
                    else synopsis[:420].rsplit(" ", 1)[0] + "..."
                )
                with st.expander("Read synopsis", expanded=False):
                    st.write(preview)


def get_user_stats(rec, user_id):
    """Summarize the observed history shown beside the personalized list."""
    item_indices, scores = rec.user_ratings[user_id]
    pos_mask = scores >= rec.positive_threshold
    pos_indices = item_indices[pos_mask] if pos_mask.any() else item_indices

    genre_counts = Counter()
    for val in rec.manga_df.iloc[pos_indices]["genres_display"].dropna():
        for g in str(val).split(","):
            g = g.strip()
            if g:
                genre_counts[g] += 1
    top_genre = genre_counts.most_common(1)[0][0] if genre_counts else "N/A"

    return {
        "total_rated": int(len(scores)),
        "positive_count": int(pos_mask.sum()),
        "mean_score": float(scores.mean()),
        "top_genre": top_genre,
    }


def find_closest_usernames(rec, query, n=5, cutoff=0.6):
    """Return closest known usernames using case-insensitive matching."""
    folded_map = {}
    for uname in rec.user_ratings:
        folded_map.setdefault(uname.casefold(), []).append(uname)
    raw_matches = difflib.get_close_matches(
        query.casefold(), list(folded_map.keys()), n=n, cutoff=cutoff
    )
    suggestions = []
    for match in raw_matches:
        for uname in folded_map[match]:
            suggestions.append(uname)
            if len(suggestions) >= n:
                return suggestions
    return suggestions


def find_other_editions(manga_df, q_row, limit=6):
    """Find other catalog entries sharing the exact same canonical title."""
    title_key = str(q_row["title"]).strip().casefold()
    q_id = int(q_row["id"])
    if not title_key:
        return []
    same_title = manga_df[
        (manga_df["title"].fillna("").astype(str).str.strip().str.casefold() == title_key)
        & (manga_df["id"] != q_id)
    ].sort_values("id")
    editions = [
        f"ID {int(r['id'])} ({format_label(r['media_type'])})"
        for _, r in same_title.head(limit).iterrows()
    ]
    if len(same_title) > limit:
        editions.append(f"+{len(same_title) - limit} more")
    return editions


def select_sample_user(username):
    st.session_state["user_id_input"] = username
    st.session_state["run_user_rec"] = True


def select_sample_manga(title):
    st.session_state["manga_query_input"] = title
    st.session_state["run_item_rec"] = True


def main():
    try:
        rec = load_recommender()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()
    eval_df, eval_meta = load_evaluation_results()

    if "user_id_input" not in st.session_state:
        st.session_state["user_id_input"] = SAMPLE_USERS[0]
    if "run_user_rec" not in st.session_state:
        st.session_state["run_user_rec"] = False
    if "manga_query_input" not in st.session_state:
        st.session_state["manga_query_input"] = SAMPLE_MANGA[0]
    if "run_item_rec" not in st.session_state:
        st.session_state["run_item_rec"] = False

    st.title("Content-Based Manga Recommendation System")
    st.caption(
        f"{len(rec.manga_df):,} manga | {len(rec.user_ratings):,} users | "
        f"{rec.item_matrix.shape[1]:,} TF-IDF + One-Hot features | Cosine Similarity (gamma = {rec.gamma:g})"
    )

    with st.sidebar:
        st.header("Settings")
        scope = st.radio(
            "Candidate pool for user recommendations",
            options=[f"Full Catalog ({len(rec.manga_df):,} manga)",
                     f"Rated Manga Only ({rec.rated_item_mask.sum():,} manga)"],
            index=0,
            help="Full Catalog includes unrated manga as well.",
        )
        rated_pool_only = scope.startswith("Rated")

        st.divider()
        st.subheader("Sample Users")
        st.caption("Select a sample username to test:")
        for uname in SAMPLE_USERS:
            st.button(
                uname,
                key=f"sb_user_{uname}",
                on_click=select_sample_user,
                args=(uname,),
                width="stretch",
            )

    tab_user, tab_item, tab_eval = st.tabs(
        [
            "Recommendations by User ID",
            "Similar Manga (Item-to-Item)",
            "Evaluation Results",
        ]
    )

    with tab_user:
        st.subheader("Top-5 Recommendations by User ID")
        c_in, c_btn = st.columns([3.5, 1.8], vertical_alignment="bottom")
        with c_in:
            user_input = st.text_input(
                "User ID (MyAnimeList Username)",
                key="user_id_input",
                placeholder="Enter a username, e.g., alixlefifou or wrath",
            )
        with c_btn:
            if st.button(
                "Generate Recommendations",
                type="primary",
                width="stretch",
                key="btn_gen_user",
            ):
                st.session_state["run_user_rec"] = True

        if st.session_state["run_user_rec"]:
            cleaned_uid = str(user_input).strip()
            try:
                canonical = rec.resolve_user(cleaned_uid)
            except ValueError:
                canonical = None
            if not cleaned_uid:
                st.warning("Please enter a valid User ID before generating recommendations.")
            elif canonical is None:
                st.error(
                    f"Unknown User ID: '{cleaned_uid}' was not found in the dataset. "
                    "Please check the spelling or try one of the sample users on the left."
                )
                suggestions = find_closest_usernames(rec, cleaned_uid, n=5, cutoff=0.6)
                if suggestions:
                    st.info("Closest usernames: " + ", ".join(f"`{s}`" for s in suggestions))
            else:
                cleaned_uid = canonical
                profile = get_user_stats(rec, cleaned_uid)
                st.success(f"Top 5 recommendations for user '{cleaned_uid}':")

                u1, u2, u3, u4 = st.columns(4)
                u1.metric("Rated Manga", f"{profile['total_rated']:,}")
                u2.metric("Positive Ratings (7+)", f"{profile['positive_count']:,}")
                u3.metric("Mean Score", f"{profile['mean_score']:.2f}")
                u4.metric("Top Genre", profile["top_genre"])

                recs_df = rec.recommend_for_user(
                    cleaned_uid, top_k=5, rated_pool_only=rated_pool_only
                )

                # A compact list allows readers to compare all five titles and key content features before opening details.
                overview = pd.DataFrame(
                    {
                        "Rank": recs_df["rank"],
                        "Recommended title": recs_df["title"],
                        "Format": recs_df["media_type"].map(format_label),
                        "Genres": recs_df["genres_display"].fillna("Unspecified").replace("", "Unspecified"),
                        "Author": recs_df["authors_display"].fillna("Unknown").replace("", "Unknown"),
                        "Score": recs_df["similarity_score"].map("{:.4f}".format),
                    }
                )
                st.table(overview.set_index("Rank"))
                for _, row in recs_df.iterrows():
                    render_manga_card(row, show_reason=True)

                with st.expander("Show user's highest-rated manga", expanded=False):
                    hist_df = rec.get_user_history(cleaned_uid, top_n=10).rename(
                        columns={
                            "id": "MAL ID",
                            "title": "Title",
                            "media_type": "Type",
                            "genres_display": "Genres",
                            "authors_display": "Author",
                            "mean": "MAL Mean",
                            "user_score": "User Score",
                        }
                    )
                    st.dataframe(hist_df, width="stretch", hide_index=True)

    with tab_item:
        st.subheader("Find 5 Similar Manga")
        st.caption("Select an example below or enter any manga title / MAL ID:")

        chip_cols = st.columns(len(SAMPLE_MANGA))
        for col, mtitle in zip(chip_cols, SAMPLE_MANGA):
            col.button(
                mtitle,
                key=f"chip_manga_{mtitle}",
                on_click=select_sample_manga,
                args=(mtitle,),
                width="stretch",
            )

        m_in, m_btn = st.columns([3.5, 1.8], vertical_alignment="bottom")
        with m_in:
            manga_query = st.text_input(
                "Manga Title or MAL ID",
                key="manga_query_input",
                placeholder="e.g., Monster, Berserk, or 1",
            )
        with m_btn:
            if st.button(
                "Find Similar Manga",
                type="primary",
                width="stretch",
                key="btn_gen_item",
            ):
                st.session_state["run_item_rec"] = True

        if st.session_state["run_item_rec"]:
            cleaned_q = str(manga_query).strip()
            if not cleaned_q:
                st.warning("Please enter a manga title or numeric MAL ID.")
            else:
                try:
                    q_row, sim_df = rec.recommend_similar_items(cleaned_q, top_k=5)
                except ValueError:
                    st.error(
                        f"Manga '{cleaned_q}' was not found in the catalog. "
                        "Please check the title or enter a valid MAL ID."
                    )
                    # Suggest closest canonical or English titles (case-insensitive) on lookup failure
                    title_map = {}
                    for col in ("title", "title_en"):
                        if col in rec.manga_df.columns:
                            for t in rec.manga_df[col].dropna().astype(str):
                                t_clean = t.strip()
                                if t_clean:
                                    title_map.setdefault(t_clean.casefold(), t_clean)
                    raw_matches = difflib.get_close_matches(
                        cleaned_q.casefold(), list(title_map.keys()), n=5, cutoff=0.55
                    )
                    matches = [title_map[m] for m in raw_matches]
                    if matches:
                        st.info("Closest titles: " + ", ".join(f"`{m}`" for m in matches))
                else:
                    st.info(
                        f"**Selected Manga:** {q_row['title']} (ID: {int(q_row['id'])}) | "
                        f"**Type:** {format_label(q_row['media_type'])} | "
                        f"**Genres:** {q_row['genres_display'] or 'N/A'} | "
                        f"**Author:** {q_row['authors_display'] or 'Unknown'}"
                    )
                    other_editions = find_other_editions(rec.manga_df, q_row)
                    if other_editions:
                        st.caption(
                            "Other editions with the same title: "
                            + ", ".join(other_editions)
                            + ". Enter a MAL ID above to query a specific edition."
                        )
                    for _, row in sim_df.iterrows():
                        render_manga_card(row, show_reason=False)

    with tab_eval:
        st.subheader("Evaluation Results (80/20 Split)")
        if eval_df is not None:
            if eval_meta:
                st.caption(
                    f"Split: {eval_meta['split']} | "
                    f"Train: {eval_meta['train_ratings']:,} | "
                    f"Test: {eval_meta['test_ratings']:,} | "
                    f"Evaluated users: {eval_meta['evaluated_users']:,}"
                )
            st.dataframe(eval_df, width="stretch", hide_index=True)
        else:
            st.info("Run `python src/evaluate.py` first to generate evaluation results.")

        fig_perf = FIGURES_DIR / "fig3_performance_comparison.png"
        fig_arch = FIGURES_DIR / "fig4_system_architecture.png"
        if fig_perf.exists():
            st.image(str(fig_perf), caption="Model Performance Comparison", width="stretch")
        if fig_arch.exists():
            st.image(str(fig_arch), caption="System Architecture", width="stretch")


if __name__ == "__main__":
    main()
