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
    if DEFAULT_MODEL_PATH.exists():
        return ContentBasedRecommender.load(DEFAULT_MODEL_PATH)
    return train_and_save_final_model()


@st.cache_data
def load_evaluation_results():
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
                f"MAL ID: {manga_id} | Type: {media_type} | Status: {status} | "
                f"Author: {authors} | Magazine: {magazine} | MAL Mean: {mean_score}"
            )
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


def select_sample_user(username):
    st.session_state["user_id_input"] = username
    st.session_state["run_user_rec"] = True


def select_sample_manga(title):
    st.session_state["manga_query_input"] = title
    st.session_state["run_item_rec"] = True


def main():
    rec = load_recommender()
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
        "MyAnimeList Dataset | TF-IDF + One-Hot Encoding | Cosine Similarity (gamma = 3)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Catalog Manga", f"{len(rec.manga_df):,}")
    k2.metric("Users", f"{len(rec.user_ratings):,}")
    k3.metric("Features", f"{rec.item_matrix.shape[1]:,}")
    if eval_df is not None:
        best_row = eval_df[
            eval_df["Model"] == "TF-IDF + One-Hot (Weighted Cos, gamma=3)"
        ]
        if not best_row.empty:
            p5_val = float(best_row["Precision@5"].iloc[0])
            map_val = float(best_row["MAP@5"].iloc[0])
            k4.metric("Test P@5 / MAP@5", f"{p5_val:.4f} / {map_val:.4f}")
        else:
            k4.metric("Similarity Metric", "Cosine")
    else:
        k4.metric("Similarity Metric", "Cosine")

    with st.sidebar:
        st.header("Settings")
        scope = st.radio(
            "Candidate Pool",
            options=["Full Catalog (41,047 manga)", "Rated Manga Only (22,813 manga)"],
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
                use_container_width=True,
            )

        st.divider()
        st.subheader("Method Summary")
        st.markdown(
            "- **Features:** TF-IDF (synopsis, genres, authors, magazine, title) + One-Hot (media type, status)\n"
            "- **Similarity:** Cosine Similarity\n"
            "- **User Profile:** Positive ratings (score 7+), power weight (`gamma = 3`)\n"
            "- **Recommendations:** Top 5 unseen manga"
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
                use_container_width=True,
                key="btn_gen_user",
            ):
                st.session_state["run_user_rec"] = True

        if st.session_state["run_user_rec"]:
            cleaned_uid = str(user_input).strip()
            if not cleaned_uid:
                st.warning("Please enter a valid User ID before generating recommendations.")
            elif cleaned_uid not in rec.user_ratings:
                st.error(
                    f"Unknown User ID: '{cleaned_uid}' was not found in the dataset. "
                    "Please check the spelling or try one of the sample users on the left."
                )
                suggestions = difflib.get_close_matches(
                    cleaned_uid, list(rec.user_ratings.keys()), n=5, cutoff=0.6
                )
                if suggestions:
                    st.info("Closest usernames: " + ", ".join(f"`{s}`" for s in suggestions))
            else:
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
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)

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
                use_container_width=True,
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
                use_container_width=True,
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
                    all_titles = rec.manga_df["title"].dropna().astype(str).tolist()
                    matches = difflib.get_close_matches(cleaned_q, all_titles, n=5, cutoff=0.55)
                    if matches:
                        st.info("Closest titles: " + ", ".join(f"`{m}`" for m in matches))
                else:
                    st.info(
                        f"**Selected Manga:** {q_row['title']} (ID: {int(q_row['id'])}) | "
                        f"**Type:** {format_label(q_row['media_type'])} | "
                        f"**Genres:** {q_row['genres_display'] or 'N/A'} | "
                        f"**Author:** {q_row['authors_display'] or 'Unknown'}"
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
            st.dataframe(eval_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `python src/evaluate.py` first to generate evaluation results.")

        fig_perf = FIGURES_DIR / "fig3_performance_comparison.png"
        fig_arch = FIGURES_DIR / "fig4_system_architecture.png"
        if fig_perf.exists():
            st.image(str(fig_perf), caption="Model Performance Comparison", use_container_width=True)
        if fig_arch.exists():
            st.image(str(fig_arch), caption="System Architecture", use_container_width=True)


if __name__ == "__main__":
    main()
