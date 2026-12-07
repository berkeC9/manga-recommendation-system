"""Draws the system architecture diagram for the IEEE report."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def draw_box(ax, x, y, w, h, title, body, facecolor, edgecolor, title_color="#ffffff"):
    """Render a rounded stage box with a colored header banner and body text."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#ffffff",
        edgecolor=edgecolor,
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(outer)

    header_h = min(0.38, h * 0.24)
    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1,
        zorder=3,
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + (h - header_h) / 2,
        body,
        ha="center",
        va="center",
        fontsize=7.7,
        color="#1a202c",
        linespacing=1.35,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.2",
        color="#2d3748",
        linewidth=1.35,
        zorder=5,
    )
    ax.add_patch(arrow)


def draw_label(ax, x, y, text):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.4,
        color="#2d3748",
        style="italic",
        bbox={
            "facecolor": "#ffffff",
            "edgecolor": "#cbd5e0",
            "boxstyle": "round,pad=0.18",
            "linewidth": 0.6,
        },
        zorder=7,
    )


def generate_architecture_diagram():
    """Draw the six-stage pipeline architecture and save it as a high-DPI PNG."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(
        6.1,
        6.10,
        "Content-Based Manga Recommendation System Architecture",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1a202c",
    )

    draw_box(
        ax,
        0.25,
        3.70,
        2.45,
        2.00,
        "1. Raw Data",
        "MyAnimeList (Kaggle)\n\n"
        "Catalog (manga_raw.csv)\n"
        "71,357 manga records\n\n"
        "User Ratings\n"
        "1,204,816 ratings\n"
        "29,805 users (1-10 scale)",
        facecolor="#2b6cb0",
        edgecolor="#1a365d",
    )

    draw_box(
        ax,
        3.25,
        3.70,
        2.65,
        2.00,
        "2. Data Preprocessing",
        "Parse genres, authors,\n"
        "and magazine names\n\n"
        "Remove MAL/Source tags,\n"
        "lowercase, ASCII fold, stopword\n"
        "removal, WordNet lemmatization\n\n"
        "Clean & align ratings\n"
        "41,047 items | 1,185,255 ratings",
        facecolor="#2b6cb0",
        edgecolor="#1a365d",
    )

    draw_box(
        ax,
        6.45,
        3.70,
        2.65,
        2.00,
        "3. Feature Vectorization",
        "Combined Sparse Vectors\n\n"
        "Field-specific TF-IDF (1-2 grams):\n"
        "Synopsis, Genres, Authors,\n"
        "Serialization, Cleaned Title\n\n"
        "One-Hot Encoding:\n"
        "Media Type, Status\n"
        "L2-Normalized (56,107 features)",
        facecolor="#2c7a7b",
        edgecolor="#234e52",
    )

    draw_box(
        ax,
        9.60,
        3.70,
        2.35,
        2.00,
        "4. Similarity & Ranking",
        "Cosine Similarity\n"
        "cos(v_i, v_j) = v_i \u00b7 v_j\n\n"
        "User Preferences:\n"
        "Positive ratings (score \u2265 7)\n"
        "Validation-selected exponent\n"
        "Exclude already rated manga\n\n"
        "Rank & Return Top 5 Manga",
        facecolor="#2f855a",
        edgecolor="#1c4532",
    )

    draw_arrow(ax, 2.72, 4.70, 3.22, 4.70)
    draw_arrow(ax, 5.92, 4.70, 6.42, 4.70)
    draw_arrow(ax, 9.12, 4.70, 9.57, 4.70)

    draw_box(
        ax,
        0.70,
        0.45,
        5.05,
        2.05,
        "5. Train/Test Evaluation (80/20 Split)",
        "Active Users (\u2265 5 ratings): 21,570 users split per user\n"
        "80% Training (933,995 ratings) \u2192 Build user preferences\n"
        "20% Testing (233,234 ratings) \u2192 Final test (score \u2265 7)\n\n"
        "Training-only validation; compare popularity and content models\n"
        "Evaluation Metrics: Precision@5, Recall@5, MAP@5",
        facecolor="#b7791f",
        edgecolor="#744210",
    )

    draw_box(
        ax,
        6.45,
        0.45,
        5.05,
        2.05,
        "6. Streamlit GUI Application",
        "Loads saved TF-IDF + One-Hot model (recommender_model.joblib)\n"
        "Tab 1: User ID input \u2192 Top 5 personalized manga recommendations\n"
        "Tab 2: Manga title / ID input \u2192 Top 5 similar manga\n\n"
        "Shows cover images, genres, authors, scores, and matched titles\n"
        "Handles empty or unknown inputs with clear warning messages",
        facecolor="#553c9a",
        edgecolor="#322659",
    )

    ax.plot([3.85, 3.85], [3.68, 3.15], color="#2d3748", linewidth=1.35, zorder=5)
    ax.plot([3.85, 2.35], [3.15, 3.15], color="#2d3748", linewidth=1.35, zorder=5)
    draw_arrow(ax, 2.35, 3.15, 2.35, 2.53)
    draw_label(ax, 3.10, 3.15, "Cleaned Ratings")

    ax.plot([10.35, 10.35], [3.68, 3.15], color="#2d3748", linewidth=1.35, zorder=5)
    ax.plot([10.35, 4.75], [3.15, 3.15], color="#2d3748", linewidth=1.35, zorder=5)
    draw_arrow(ax, 4.75, 3.15, 4.75, 2.53)
    draw_label(ax, 7.45, 3.15, "Top-5 Test Predictions")

    draw_arrow(ax, 10.95, 3.68, 10.95, 2.53)
    draw_label(ax, 10.95, 3.15, "Saved Model")

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig4_system_architecture.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_architecture_diagram()
    print(f"Saved diagram: {p}")
