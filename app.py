"""Streamlit GUI for the content-based manga recommendation system."""

import difflib
import html
import json
import random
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

APP_BRAND = "MangaAtlas"

SAMPLE_USERS = ["alixlefifou", "wrath", "William_", "Ginch1ka", "revanthtrip"]
SAMPLE_MANGA = ["Monster", "Berserk", "One Piece", "Death Note", "Shingeki no Kyojin"]

NAV_ITEMS = [
    ("user", "Recommendations", ":material/person_search:"),
    ("item", "Similar Manga", ":material/auto_stories:"),
    ("eval", "Evaluation Results", ":material/bar_chart:"),
]

st.set_page_config(
    page_title=APP_BRAND,
    layout="wide",
    initial_sidebar_state="expanded",
)

BRAND_MARK_HTML = (
    '<div class="brand-mark" aria-hidden="true">'
    '<span class="bm-1"></span>'
    '<span class="bm-2"></span>'
    '<span class="bm-3"></span>'
    '<span class="bm-4"></span>'
    "</div>"
)


def build_styles(dark_mode=False):
    """Return theme CSS variables and component styling with a 1s theme transition."""
    if dark_mode:
        palette = {
            "page_bg": "#121b2e",
            "navbar_bg": "#080d1a",
            "navbar_border": "#1d2c48",
            "navbar_shadow": "0 2px 12px rgba(2, 6, 23, 0.50)",
            "brand_primary": "#f8fafc",
            "brand_accent": "#fb923c",
            "brand_box_bg": "#152138",
            "brand_box_border": "#2a3f66",
            "brand_p1": "#f8fafc",
            "brand_p4": "#475569",
            "bulb_bg": "#152138",
            "bulb_border": "#2a3f66",
            "bulb_color": "#fbbf24",
            "bulb_hover_bg": "#1d2e4d",
            "bulb_hover_border": "#fbbf24",
            "sidebar_bg": "#0d1526",
            "sidebar_border": "#1f3050",
            "sidebar_card_bg": "#15213a",
            "sidebar_card_border": "#24375c",
            "nav_wrap_bg": "#18243d",
            "nav_wrap_border": "#283c63",
            "nav_btn_text": "#94a3b8",
            "nav_btn_hover_bg": "#213152",
            "nav_btn_hover_text": "#f1f5f9",
            "nav_active_bg": "#2563eb",
            "nav_active_text": "#ffffff",
            "surface": "#18243d",
            "surface_alt": "#131d33",
            "border": "#283c63",
            "border_hover": "#60a5fa",
            "text": "#f1f5f9",
            "text_muted": "#94a3b8",
            "heading": "#f8fafc",
            "input_bg": "#0f172a",
            "input_border": "#2c4066",
            "btn_sec_bg": "#16223a",
            "btn_sec_border": "#2b3f63",
            "btn_sec_text": "#e2e8f0",
            "btn_sec_hover_bg": "#1f3052",
            "btn_sec_hover_text": "#93c5fd",
            "rand_bg": "#1b2b4a",
            "rand_border": "#3b5a91",
            "table_head_bg": "#1f2e4d",
            "table_head_text": "#cbd5e1",
            "table_row_hover": "#213152",
            "genre_bg": "#202f4f",
            "genre_border": "#30456e",
            "genre_text": "#cbd5e1",
            "genre_hover_bg": "#283c66",
            "genre_hover_text": "#93c5fd",
            "score_bg": "rgba(59, 130, 246, 0.18)",
            "score_border": "rgba(96, 165, 250, 0.42)",
            "score_text": "#93c5fd",
            "peak_bg": "rgba(249, 115, 22, 0.18)",
            "peak_border": "rgba(251, 146, 60, 0.42)",
            "peak_text": "#fdba74",
            "format_bg": "rgba(20, 184, 166, 0.18)",
            "format_border": "rgba(45, 212, 191, 0.38)",
            "format_text": "#5eead4",
            "match_bg": "#142038",
            "match_border": "#283c63",
            "bar_track": "#223456",
            "bar_fill": "#3b82f6",
            "card_shadow": "0 3px 12px rgba(2, 6, 23, 0.35)",
            "card_hover_shadow": "0 10px 24px rgba(37, 99, 235, 0.24)",
            "alert_success_bg": "rgba(16, 185, 129, 0.15)",
            "alert_success_text": "#a7f3d0",
            "alert_info_bg": "rgba(59, 130, 246, 0.16)",
            "alert_info_border": "rgba(96, 165, 250, 0.38)",
            "alert_info_text": "#dbeafe",
            "alert_warn_bg": "rgba(245, 158, 11, 0.16)",
            "alert_warn_border": "rgba(251, 191, 36, 0.40)",
            "alert_warn_text": "#fde68a",
            "alert_err_bg": "rgba(239, 68, 68, 0.16)",
            "alert_err_border": "rgba(248, 113, 113, 0.40)",
            "alert_err_text": "#fecaca",
            "expander_hover_bg": "#1b2945",
            "code_bg": "#1e2e4d",
            "code_border": "#334b78",
            "code_text": "#93c5fd",
        }
    else:
        palette = {
            "page_bg": "#f9fafc",
            "navbar_bg": "#dce6f4",
            "navbar_border": "#bfd0e6",
            "navbar_shadow": "0 2px 8px rgba(15, 23, 42, 0.06)",
            "brand_primary": "#0f172a",
            "brand_accent": "#2563eb",
            "brand_box_bg": "#ffffff",
            "brand_box_border": "#b9cbe4",
            "brand_p1": "#0f172a",
            "brand_p4": "#94a3b8",
            "bulb_bg": "#ffffff",
            "bulb_border": "#b9cbe4",
            "bulb_color": "#1e293b",
            "bulb_hover_bg": "#fff7ed",
            "bulb_hover_border": "#ea580c",
            "sidebar_bg": "#eaf0f7",
            "sidebar_border": "#ccd9e8",
            "sidebar_card_bg": "#ffffff",
            "sidebar_card_border": "#d2deec",
            "nav_wrap_bg": "#ffffff",
            "nav_wrap_border": "#d8e2ef",
            "nav_btn_text": "#475569",
            "nav_btn_hover_bg": "#eef3f9",
            "nav_btn_hover_text": "#0f172a",
            "nav_active_bg": "#2563eb",
            "nav_active_text": "#ffffff",
            "surface": "#ffffff",
            "surface_alt": "#f4f7fb",
            "border": "#dce4f0",
            "border_hover": "#60a5fa",
            "text": "#1e293b",
            "text_muted": "#5b6b82",
            "heading": "#0f172a",
            "input_bg": "#ffffff",
            "input_border": "#cbd5e1",
            "btn_sec_bg": "#ffffff",
            "btn_sec_border": "#cedae9",
            "btn_sec_text": "#1e293b",
            "btn_sec_hover_bg": "#edf4ff",
            "btn_sec_hover_text": "#1d4ed8",
            "rand_bg": "#e4edfb",
            "rand_border": "#b4cbf0",
            "table_head_bg": "#edf2f8",
            "table_head_text": "#334155",
            "table_row_hover": "#f4f8ff",
            "genre_bg": "#eff3f9",
            "genre_border": "#dae3f0",
            "genre_text": "#334155",
            "genre_hover_bg": "#e6f0fe",
            "genre_hover_text": "#1d4ed8",
            "score_bg": "#eff6ff",
            "score_border": "#bfdbfe",
            "score_text": "#1d4ed8",
            "peak_bg": "#fff7ed",
            "peak_border": "#fed7aa",
            "peak_text": "#c2410c",
            "format_bg": "#f0fdfa",
            "format_border": "#99f6e4",
            "format_text": "#0f766e",
            "match_bg": "#f2f6fc",
            "match_border": "#d8e3f2",
            "bar_track": "#dfe7f2",
            "bar_fill": "#2563eb",
            "card_shadow": "0 2px 8px rgba(15, 23, 42, 0.05)",
            "card_hover_shadow": "0 10px 22px rgba(37, 99, 235, 0.12)",
            "alert_success_bg": "#ecfdf5",
            "alert_success_text": "#065f46",
            "alert_info_bg": "#eff6ff",
            "alert_info_border": "#bfdbfe",
            "alert_info_text": "#1e3a8a",
            "alert_warn_bg": "#fffbeb",
            "alert_warn_border": "#fde68a",
            "alert_warn_text": "#92400e",
            "alert_err_bg": "#fef2f2",
            "alert_err_border": "#fecaca",
            "alert_err_text": "#991b1b",
            "expander_hover_bg": "#e9eff8",
            "code_bg": "#eef2f9",
            "code_border": "#cbd5e1",
            "code_text": "#1d4ed8",
        }

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
    --font-display: 'Bricolage Grotesque', 'Segoe UI', sans-serif;
    --font-body: 'DM Sans', 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, monospace;
    --theme-ease: background-color 1s ease, color 1s ease, border-color 1s ease, box-shadow 1s ease;
}}

@keyframes cardEnter {{
    0% {{
        opacity: 0;
        transform: translateY(8px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: {palette["page_bg"]} !important;
    color: {palette["text"]};
    font-family: var(--font-body);
    transition: var(--theme-ease);
}}

[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"],
[data-testid="stDecoration"],
#MainMenu {{
    display: none !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    pointer-events: none !important;
    z-index: 1000010 !important;
}}

[data-testid="stToolbar"] {{
    background: transparent !important;
    pointer-events: none !important;
}}

[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
    position: fixed !important;
    top: 68px !important;
    left: 0.75rem !important;
    background-color: {palette["surface"]} !important;
    border: 1px solid {palette["border"]} !important;
    border-radius: 9px !important;
    box-shadow: {palette["card_shadow"]} !important;
    color: {palette["text"]} !important;
    z-index: 1000020 !important;
    transition: var(--theme-ease);
}}

[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {{
    pointer-events: auto !important;
    color: {palette["text"]} !important;
}}

[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {{
    color: {palette["text"]} !important;
    fill: {palette["text"]} !important;
}}

[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button {{
    opacity: 1 !important;
    visibility: visible !important;
}}

[data-testid="stExpandSidebarButton"] span,
[data-testid="stSidebarCollapsedControl"] span,
[data-testid="collapsedControl"] span,
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {{
    color: {palette["text"]} !important;
}}

.block-container,
[data-testid="stMainBlockContainer"] {{
    padding: 0 0 2.5rem 0 !important;
    max-width: 100% !important;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] {{
    gap: 0 !important;
}}

[data-testid="stColumn"] {{
    min-width: 0;
}}

[class*="st-key-top_navbar"] {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    width: 100vw !important;
    height: 58px !important;
    z-index: 1000005 !important;
    background-color: {palette["navbar_bg"]} !important;
    border: none !important;
    border-bottom: 1px solid {palette["navbar_border"]} !important;
    border-radius: 0 !important;
    padding: 0 1.4rem !important;
    margin: 0 !important;
    box-shadow: {palette["navbar_shadow"]};
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    transition: var(--theme-ease);
}}

[class*="st-key-top_navbar"] [data-testid="stHorizontalBlock"] {{
    align-items: center !important;
}}

.nav-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
}}

.brand-mark {{
    width: 30px;
    height: 30px;
    flex-shrink: 0;
    padding: 4px;
    border-radius: 8px;
    background-color: {palette["brand_box_bg"]};
    border: 1.5px solid {palette["brand_box_border"]};
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 0.45fr 0.75fr;
    gap: 2.5px;
    transition: var(--theme-ease);
}}

.bm-1 {{
    grid-column: 1;
    grid-row: 1 / span 2;
    background-color: {palette["brand_p1"]};
    border-radius: 2px;
    transition: background-color 1s ease;
}}

.bm-2 {{
    grid-column: 2;
    grid-row: 1;
    background-color: #ea580c;
    border-radius: 2px;
}}

.bm-3 {{
    grid-column: 2;
    grid-row: 2 / span 2;
    background-color: #2563eb;
    border-radius: 2px;
}}

.bm-4 {{
    grid-column: 1;
    grid-row: 3;
    background-color: {palette["brand_p4"]};
    border-radius: 1.5px;
    transition: background-color 1s ease;
}}

.nav-brand-name {{
    font-family: var(--font-display);
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: {palette["brand_primary"]};
    line-height: 1;
    transition: color 1s ease;
}}

.nav-brand-accent {{
    color: {palette["brand_accent"]};
    transition: color 1s ease;
}}

.nav-brand-sep {{
    color: {palette["text_muted"]};
    opacity: 0.38;
    font-size: 0.95rem;
    font-weight: 400;
    margin: 0 0.05rem;
    transition: color 1s ease;
}}

.nav-brand-sub {{
    font-family: var(--font-body);
    font-size: 0.84rem;
    font-weight: 500;
    color: {palette["text_muted"]};
    opacity: 0.72;
    letter-spacing: 0.01em;
    transition: color 1s ease;
}}

[data-testid="stSidebar"] {{
    top: 58px !important;
    height: calc(100vh - 58px) !important;
    z-index: 999 !important;
    background-color: {palette["sidebar_bg"]} !important;
    border-right: 1px solid {palette["sidebar_border"]};
    transition: var(--theme-ease);
}}

[data-testid="stSidebarHeader"] {{
    height: 1.9rem !important;
    min-height: 1.9rem !important;
    padding: 0.25rem 0.65rem 0 0.65rem !important;
    margin-bottom: 0 !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 0 !important;
}}

[data-testid="stSidebarUserContent"] {{
    padding-top: 0.1rem !important;
}}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.34rem !important;
}}

[data-testid="stSidebar"] div.stButton > button {{
    padding-top: 0.24rem !important;
    padding-bottom: 0.24rem !important;
    min-height: 1.9rem !important;
    font-size: 0.83rem !important;
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {{
    color: {palette["text"]};
    transition: color 1s ease;
}}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: {palette["text_muted"]};
}}

[data-testid="stSidebar"] svg,
[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {{
    color: {palette["text_muted"]} !important;
    stroke: {palette["text_muted"]} !important;
}}

[data-testid="stSidebar"] hr {{
    border-color: {palette["sidebar_border"]};
    margin: 0.32rem 0;
    transition: border-color 1s ease;
}}

.sb-section-title {{
    font-family: var(--font-display);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {palette["text_muted"]};
    margin: 0.05rem 0 0.28rem 0;
    transition: color 1s ease;
}}

.sb-spec-card {{
    background-color: {palette["sidebar_card_bg"]};
    border: 1px solid {palette["sidebar_card_border"]};
    border-radius: 11px;
    padding: 0.62rem 0.78rem;
    margin-top: 0.1rem;
    box-shadow: {palette["card_shadow"]};
    transition: var(--theme-ease);
}}

.sb-spec-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.4rem 0.6rem;
    margin-bottom: 0.5rem;
}}

.sb-spec-item {{
    display: flex;
    flex-direction: column;
}}

.sb-spec-k {{
    font-size: 0.68rem;
    font-weight: 600;
    color: {palette["text_muted"]};
    text-transform: uppercase;
    letter-spacing: 0.03em;
    transition: color 1s ease;
}}

.sb-spec-v {{
    font-family: var(--font-mono);
    font-size: 0.92rem;
    font-weight: 600;
    color: {palette["heading"]};
    transition: color 1s ease;
}}

.sb-spec-v-accent {{
    color: #2563eb;
}}

.sb-weights-title {{
    font-size: 0.70rem;
    font-weight: 600;
    color: {palette["text_muted"]};
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0.2rem 0 0.45rem 0;
    padding-top: 0.55rem;
    border-top: 1px solid {palette["sidebar_card_border"]};
    transition: color 1s ease, border-color 1s ease;
}}

.sb-weight-row {{
    display: grid;
    grid-template-columns: 64px 1fr 28px;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.34rem;
    font-size: 0.74rem;
}}

.sb-weight-name {{
    color: {palette["text"]};
    font-weight: 500;
    transition: color 1s ease;
}}

.sb-weight-track {{
    height: 6px;
    border-radius: 999px;
    background-color: {palette["bar_track"]};
    overflow: hidden;
    transition: background-color 1s ease;
}}

.sb-weight-fill {{
    height: 100%;
    border-radius: 999px;
    background-color: {palette["bar_fill"]};
    transition: background-color 1s ease;
}}

.sb-weight-val {{
    font-family: var(--font-mono);
    font-size: 0.71rem;
    color: {palette["text_muted"]};
    text-align: right;
    transition: color 1s ease;
}}

[class*="st-key-page_body"] {{
    padding: 74px 1.8rem 1.8rem 1.8rem !important;
}}

[class*="st-key-page_body"] h1,
[class*="st-key-page_body"] h2,
[class*="st-key-page_body"] h3,
[class*="st-key-page_body"] h4 {{
    font-family: var(--font-display);
    color: {palette["heading"]};
    letter-spacing: -0.015em;
    transition: color 1s ease;
}}

[class*="st-key-page_body"] p,
[class*="st-key-page_body"] label {{
    color: {palette["text"]};
    transition: color 1s ease;
}}

[data-testid="stCaptionContainer"] p {{
    color: {palette["text_muted"]} !important;
    transition: color 1s ease;
}}

[class*="st-key-section_nav"] {{
    background-color: {palette["nav_wrap_bg"]} !important;
    border: 1px solid {palette["nav_wrap_border"]} !important;
    border-radius: 13px !important;
    padding: 0.38rem 0.5rem !important;
    margin-bottom: 1.05rem !important;
    box-shadow: {palette["card_shadow"]};
    transition: var(--theme-ease);
}}

div.stButton > button {{
    border-radius: 9px;
    font-weight: 600;
    padding-left: 0.65rem;
    padding-right: 0.65rem;
    transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1),
                background-color 1s ease,
                color 0.4s ease,
                border-color 0.4s ease,
                box-shadow 0.25s ease;
}}

div.stButton > button:hover {{
    transform: translateY(-2px);
}}

div.stButton > button:active {{
    transform: translateY(0) scale(0.98);
}}

div.stButton > button[kind="primary"] {{
    background-color: #2563eb !important;
    border: 1px solid #2563eb !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.26);
}}

div.stButton > button[kind="primary"]:hover {{
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.34);
}}

div.stButton > button[kind="primary"] p {{
    color: #ffffff !important;
}}

div.stButton > button[kind="secondary"] {{
    background-color: {palette["btn_sec_bg"]} !important;
    border: 1px solid {palette["btn_sec_border"]} !important;
    color: {palette["btn_sec_text"]} !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}}

div.stButton > button[kind="secondary"] p {{
    color: {palette["btn_sec_text"]} !important;
}}

div.stButton > button[kind="secondary"]:hover {{
    border-color: {palette["border_hover"]} !important;
    background-color: {palette["btn_sec_hover_bg"]} !important;
    color: {palette["btn_sec_hover_text"]} !important;
    box-shadow: 0 5px 12px rgba(37, 99, 235, 0.12);
}}

div.stButton > button[kind="secondary"]:hover p {{
    color: {palette["btn_sec_hover_text"]} !important;
}}

[class*="st-key-sb_random_user"] div.stButton > button[kind="secondary"] {{
    background-color: {palette["rand_bg"]} !important;
    border-color: {palette["rand_border"]} !important;
}}

[class*="st-key-section_nav"] div.stButton > button,
[class*="st-key-section_nav"] div.stButton > button[kind="secondary"] {{
    background-color: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    box-shadow: none !important;
    padding: 0.42rem 0.65rem !important;
    min-height: 2.3rem !important;
    font-size: 0.87rem !important;
    font-weight: 600 !important;
    transition: transform 0.18s ease,
                background-color 0.25s ease,
                color 0.25s ease,
                box-shadow 0.25s ease !important;
}}

[class*="st-key-section_nav"] div.stButton > button p,
[class*="st-key-section_nav"] div.stButton > button span {{
    color: {palette["nav_btn_text"]} !important;
    white-space: nowrap !important;
}}

[class*="st-key-section_nav"] div.stButton > button:hover,
[class*="st-key-section_nav"] div.stButton > button[kind="secondary"]:hover {{
    background-color: {palette["nav_btn_hover_bg"]} !important;
    border-color: transparent !important;
    transform: translateY(-1px) !important;
    box-shadow: none !important;
}}

[class*="st-key-section_nav"] div.stButton > button:hover p,
[class*="st-key-section_nav"] div.stButton > button:hover span {{
    color: {palette["nav_btn_hover_text"]} !important;
}}

[class*="st-key-section_nav"] [class*="_active"] div.stButton > button,
[class*="st-key-section_nav"] [class*="_active"] div.stButton > button[kind="secondary"] {{
    background-color: {palette["nav_active_bg"]} !important;
    border-color: {palette["nav_active_bg"]} !important;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.28) !important;
}}

[class*="st-key-section_nav"] [class*="_active"] div.stButton > button p,
[class*="st-key-section_nav"] [class*="_active"] div.stButton > button span {{
    color: {palette["nav_active_text"]} !important;
    font-weight: 700 !important;
}}

[class*="st-key-btn_theme_toggle"] {{
    display: flex;
    justify-content: flex-end;
}}

[class*="st-key-btn_theme_toggle"] div.stButton {{
    width: auto !important;
}}

[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button,
[class*="st-key-top_navbar"] [class*="st-key-theme_bulb_btn"] button,
[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:focus,
[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:focus-visible {{
    width: 38px !important;
    min-width: 38px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 !important;
    border-radius: 10px !important;
    background-color: {palette["bulb_bg"]} !important;
    border: 1px solid {palette["bulb_border"]} !important;
    color: {palette["bulb_color"]} !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: none !important;
    outline: none !important;
    transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1),
                background-color 1s ease,
                border-color 0.35s ease,
                color 0.35s ease !important;
}}

[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button span,
[class*="st-key-top_navbar"] [class*="st-key-theme_bulb_btn"] button span,
[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button [data-testid="stIconMaterial"] {{
    color: {palette["bulb_color"]} !important;
    font-size: 1.2rem !important;
    transition: color 0.35s ease !important;
}}

[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:hover,
[class*="st-key-top_navbar"] [class*="st-key-theme_bulb_btn"] button:hover {{
    background-color: {palette["bulb_hover_bg"]} !important;
    border-color: {palette["bulb_hover_border"]} !important;
    transform: translateY(-1px) scale(1.05) !important;
}}

[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:hover span,
[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:hover [data-testid="stIconMaterial"] {{
    color: {palette["bulb_hover_border"]} !important;
}}

[class*="st-key-top_navbar"] [class*="st-key-btn_theme_toggle"] button:active {{
    transform: scale(0.95) !important;
}}

[data-testid="stTextInput"] > div > div {{
    background-color: {palette["input_bg"]} !important;
    border-color: {palette["input_border"]} !important;
    border-radius: 9px !important;
    transition: var(--theme-ease);
}}

[data-testid="stTextInput"] input {{
    background-color: {palette["input_bg"]} !important;
    color: {palette["text"]} !important;
    caret-color: {palette["text"]} !important;
    border-radius: 9px;
    transition: background-color 1s ease, color 1s ease;
}}

[data-testid="stTextInput"] input::placeholder,
[data-testid="InputInstructions"] {{
    color: {palette["text_muted"]} !important;
}}

[data-testid="stTextInput"] > div > div:focus-within {{
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.18);
}}

[data-testid="stMetric"] {{
    background-color: {palette["surface"]};
    border: 1px solid {palette["border"]};
    border-top: 3px solid #2563eb;
    border-radius: 11px;
    padding: 0.72rem 0.92rem;
    box-shadow: {palette["card_shadow"]};
    transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1),
                background-color 1s ease,
                border-color 1s ease,
                box-shadow 0.35s ease;
}}

[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: {palette["border_hover"]};
    box-shadow: {palette["card_hover_shadow"]};
}}

[data-testid="stMetricLabel"] p {{
    font-size: 0.78rem;
    font-weight: 600;
    color: {palette["text_muted"]} !important;
    letter-spacing: 0.01em;
    transition: color 1s ease;
}}

[data-testid="stMetricValue"] {{
    font-family: var(--font-display);
    font-size: 1.62rem;
    font-weight: 700;
    color: {palette["heading"]} !important;
    transition: color 1s ease;
}}

[data-testid="stTable"] {{
    background-color: {palette["surface"]} !important;
    border: 1px solid {palette["border"]} !important;
    border-radius: 11px;
    overflow-x: auto;
    box-shadow: {palette["card_shadow"]};
    margin-top: 0.4rem;
    margin-bottom: 0.9rem;
    transition: var(--theme-ease);
}}

[data-testid="stTable"] table {{
    background-color: {palette["surface"]} !important;
    color: {palette["text"]} !important;
    border-collapse: collapse;
    width: 100%;
}}

[data-testid="stTable"] thead th {{
    background-color: {palette["table_head_bg"]} !important;
    color: {palette["table_head_text"]} !important;
    font-weight: 600;
    border-bottom: 1px solid {palette["border"]} !important;
    transition: background-color 1s ease, color 1s ease, border-color 1s ease;
}}

[data-testid="stTable"] tbody,
[data-testid="stTable"] tbody tr {{
    background-color: {palette["surface"]} !important;
    transition: background-color 0.15s ease;
}}

[data-testid="stTable"] tbody td,
[data-testid="stTable"] tbody th {{
    background-color: transparent !important;
    color: {palette["text"]} !important;
    border-color: {palette["border"]} !important;
    transition: color 1s ease, border-color 1s ease;
}}

[data-testid="stTable"] tbody tr:hover {{
    background-color: {palette["table_row_hover"]} !important;
}}

[class*="st-key-rec_card_"] {{
    background-color: {palette["surface"]} !important;
    border: 1px solid {palette["border"]} !important;
    border-radius: 13px !important;
    box-shadow: {palette["card_shadow"]};
    transition: transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1),
                background-color 1s ease,
                border-color 0.45s ease,
                box-shadow 0.35s ease;
    animation: cardEnter 0.3s cubic-bezier(0.22, 1, 0.36, 1) both;
}}

[class*="st-key-rec_card_"]:hover {{
    transform: translateY(-3px);
    border-color: {palette["border_hover"]} !important;
    box-shadow: {palette["card_hover_shadow"]};
}}

[class*="st-key-rec_card_"] img {{
    border-radius: 9px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
    transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
}}

[class*="st-key-rec_card_"]:hover img {{
    transform: scale(1.04);
}}

[class*="st-key-fig_card_"] {{
    background-color: #ffffff !important;
    border: 1px solid {palette["border"]} !important;
    border-radius: 12px !important;
    box-shadow: {palette["card_shadow"]};
    padding: 0.45rem !important;
    transition: border-color 1s ease, box-shadow 1s ease;
}}

[class*="st-key-fig_card_"] [data-testid="stImageCaption"],
[class*="st-key-fig_card_"] [data-testid="stImageCaption"] p {{
    color: #334155 !important;
}}

.card-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.38rem;
}}

.card-title-group {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}}

.rank-pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background-color: #2563eb;
    color: #ffffff;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.16rem 0.52rem;
    border-radius: 7px;
}}

.rank-pill-top {{
    background-color: #ea580c;
}}

.card-title {{
    font-family: var(--font-display);
    font-size: 1.12rem;
    font-weight: 700;
    color: {palette["heading"]};
    line-height: 1.28;
    transition: color 1s ease;
}}

.score-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
}}

.score-pill {{
    background-color: {palette["score_bg"]};
    border: 1px solid {palette["score_border"]};
    color: {palette["score_text"]};
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    transition: var(--theme-ease);
}}

.peak-pill {{
    background-color: {palette["peak_bg"]};
    border: 1px solid {palette["peak_border"]};
    color: {palette["peak_text"]};
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    transition: var(--theme-ease);
}}

.format-pill {{
    background-color: {palette["format_bg"]};
    border: 1px solid {palette["format_border"]};
    color: {palette["format_text"]};
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.12rem 0.48rem;
    border-radius: 6px;
    transition: var(--theme-ease);
}}

.card-meta {{
    font-size: 0.82rem;
    color: {palette["text_muted"]};
    line-height: 1.55;
    margin-bottom: 0.48rem;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    transition: color 1s ease;
}}

.card-meta-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}}

.genre-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.34rem;
    margin-bottom: 0.52rem;
}}

.genre-pill {{
    background-color: {palette["genre_bg"]};
    border: 1px solid {palette["genre_border"]};
    color: {palette["genre_text"]};
    font-size: 0.75rem;
    font-weight: 500;
    padding: 0.14rem 0.52rem;
    border-radius: 999px;
    transition: background-color 0.25s ease, border-color 0.25s ease, color 0.25s ease, transform 0.16s ease;
}}

.genre-pill:hover {{
    background-color: {palette["genre_hover_bg"]};
    border-color: {palette["border_hover"]};
    color: {palette["genre_hover_text"]};
    transform: translateY(-1px);
}}

.match-box {{
    background-color: {palette["match_bg"]};
    border: 1px solid {palette["match_border"]};
    border-left: 3px solid #2563eb;
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-size: 0.84rem;
    color: {palette["text"]};
    transition: var(--theme-ease);
}}

.selected-banner {{
    background-color: {palette["surface"]};
    border: 1px solid {palette["border"]};
    border-left: 4px solid #ea580c;
    border-radius: 11px;
    padding: 0.8rem 1rem;
    margin: 0.35rem 0 0.6rem 0;
    box-shadow: {palette["card_shadow"]};
    font-size: 0.92rem;
    color: {palette["text"]};
    line-height: 1.55;
    transition: var(--theme-ease);
}}

.selected-banner-meta {{
    font-size: 0.83rem;
    color: {palette["text_muted"]};
    margin-top: 0.18rem;
    transition: color 1s ease;
}}

[data-testid="stExpander"] {{
    border-radius: 9px !important;
    border: 1px solid {palette["border"]} !important;
    background-color: {palette["surface_alt"]} !important;
    overflow: hidden;
    transition: var(--theme-ease);
}}

[data-testid="stExpander"] details {{
    background-color: {palette["surface_alt"]} !important;
    border: none !important;
    border-radius: 9px !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:focus-visible {{
    background-color: {palette["surface_alt"]} !important;
    color: {palette["text"]} !important;
    transition: background-color 0.25s ease, color 0.25s ease;
}}

[data-testid="stExpander"] summary:hover {{
    background-color: {palette["expander_hover_bg"]} !important;
    color: {palette["heading"]} !important;
}}

[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg,
[data-testid="stExpander"] summary [data-testid="stIconMaterial"],
[data-testid="stExpander"] [data-testid="stExpanderDetails"],
[data-testid="stExpander"] [data-testid="stExpanderDetails"] p {{
    color: {palette["text"]} !important;
    fill: {palette["text"]} !important;
    transition: color 1s ease;
}}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
    background-color: {palette["surface_alt"]} !important;
    border-top: 1px solid {palette["border"]} !important;
}}

[data-testid="stAlert"] {{
    border-radius: 10px !important;
    transition: var(--theme-ease);
}}

[data-testid="stAlertContainer"] {{
    border-radius: 10px !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-baseweb="notification"]:has([data-testid="stAlertContentInfo"]) {{
    background-color: {palette["alert_info_bg"]} !important;
    border: 1px solid {palette["alert_info_border"]} !important;
    color: {palette["alert_info_text"]} !important;
}}

[data-testid="stAlertContentInfo"],
[data-testid="stAlertContentInfo"] p,
[data-testid="stAlertContentInfo"] span {{
    color: {palette["alert_info_text"]} !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-baseweb="notification"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: {palette["alert_warn_bg"]} !important;
    border: 1px solid {palette["alert_warn_border"]} !important;
    color: {palette["alert_warn_text"]} !important;
}}

[data-testid="stAlertContentWarning"],
[data-testid="stAlertContentWarning"] p,
[data-testid="stAlertContentWarning"] span {{
    color: {palette["alert_warn_text"]} !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-baseweb="notification"]:has([data-testid="stAlertContentError"]) {{
    background-color: {palette["alert_err_bg"]} !important;
    border: 1px solid {palette["alert_err_border"]} !important;
    color: {palette["alert_err_text"]} !important;
}}

[data-testid="stAlertContentError"],
[data-testid="stAlertContentError"] p,
[data-testid="stAlertContentError"] span {{
    color: {palette["alert_err_text"]} !important;
}}

[class*="st-key-page_body"] code {{
    background-color: {palette["code_bg"]} !important;
    border: 1px solid {palette["code_border"]} !important;
    color: {palette["code_text"]} !important;
    border-radius: 5px !important;
    padding: 0.1rem 0.35rem !important;
}}

[data-testid="stTooltipContent"] {{
    background-color: {palette["surface"]} !important;
    color: {palette["text"]} !important;
    border: 1px solid {palette["border"]} !important;
}}

[data-testid="stRadio"] label:has(input:not(:checked)) > div:first-child {{
    background-color: {palette["input_bg"]} !important;
    border: 1.5px solid {palette["input_border"]} !important;
}}

.sb-pool-note {{
    font-size: 0.73rem;
    color: {palette["text_muted"]};
    margin: -0.1rem 0 0.1rem 0;
    transition: color 1s ease;
}}

.empty-hint {{
    background-color: {palette["surface"]};
    border: 1px dashed {palette["border"]};
    border-radius: 11px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.55rem;
    font-size: 0.88rem;
    color: {palette["text_muted"]};
    transition: var(--theme-ease);
}}

.status-banner {{
    border-radius: 10px;
    padding: 0.68rem 0.95rem;
    font-size: 0.9rem;
    font-weight: 500;
    margin: 0.25rem 0 0.65rem 0;
    background-color: {palette["alert_success_bg"]};
    color: {palette["alert_success_text"]};
    border: 1px solid rgba(16, 185, 129, 0.28);
    transition: var(--theme-ease);
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }}
}}
</style>
"""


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


def toggle_dark_mode():
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def set_active_tab(tab_key):
    st.session_state["active_tab"] = tab_key


def sync_user_input():
    st.session_state["saved_user_id"] = st.session_state.get("user_id_widget", "")


def sync_manga_input():
    st.session_state["saved_manga_query"] = st.session_state.get("manga_query_widget", "")


def select_sample_user(username):
    st.session_state["saved_user_id"] = username
    st.session_state["user_id_widget"] = username
    st.session_state["run_user_rec"] = True
    st.session_state["active_tab"] = "user"


def select_random_user(active_users):
    if active_users:
        choice = random.choice(active_users)
        st.session_state["saved_user_id"] = choice
        st.session_state["user_id_widget"] = choice
        st.session_state["run_user_rec"] = True
        st.session_state["active_tab"] = "user"


def select_sample_manga(title):
    st.session_state["saved_manga_query"] = title
    st.session_state["manga_query_widget"] = title
    st.session_state["run_item_rec"] = True
    st.session_state["active_tab"] = "item"


def render_top_navbar():
    """Render a full-viewport top navbar with only the app name and theme light button."""
    dark_mode = st.session_state["dark_mode"]
    bulb_icon = ":material/light_mode:" if dark_mode else ":material/lightbulb:"

    with st.container(key="top_navbar"):
        left_col, right_col = st.columns([10, 1], vertical_alignment="center")
        with left_col:
            st.html(
                '<div class="nav-brand">'
                f"{BRAND_MARK_HTML}"
                '<span class="nav-brand-name">'
                'Manga<span class="nav-brand-accent">Atlas</span>'
                "</span>"
                '<span class="nav-brand-sep">|</span>'
                '<span class="nav-brand-sub">Recommendation System</span>'
                "</div>"
            )
        with right_col:
            with st.container(key="btn_theme_toggle"):
                st.button(
                    "",
                    icon=bulb_icon,
                    key="theme_bulb_btn",
                    on_click=toggle_dark_mode,
                )


def render_section_nav():
    """Render a dedicated segmented navigation container below the navbar."""
    active_tab = st.session_state["active_tab"]

    with st.container(key="section_nav"):
        cols = st.columns([1.1, 1.0, 1.15], gap="small", vertical_alignment="center")
        for col, (tab_key, tab_label, tab_icon) in zip(cols, NAV_ITEMS):
            suffix = "_active" if active_tab == tab_key else ""
            with col:
                st.button(
                    tab_label,
                    icon=tab_icon,
                    key=f"sec_tab_{tab_key}{suffix}",
                    on_click=set_active_tab,
                    args=(tab_key,),
                    width="stretch",
                )


def render_sidebar_spec_card(rec):
    """Render a compact model snapshot and single-color feature weight bars in the sidebar."""
    weight_labels = [
        ("Authors", rec.weights.get("authors", 0.0)),
        ("Genres", rec.weights.get("genres", 0.0)),
        ("Synopsis", rec.weights.get("synopsis", 0.0)),
        ("Title", rec.weights.get("title", 0.0)),
        ("Magazine", rec.weights.get("serialization", 0.0)),
        ("Format", rec.weights.get("categorical", 0.0)),
    ]
    max_w = max((w for _, w in weight_labels), default=1.0) or 1.0
    weight_rows_html = "".join(
        f'<div class="sb-weight-row">'
        f'<span class="sb-weight-name">{label}</span>'
        f'<div class="sb-weight-track">'
        f'<div class="sb-weight-fill" style="width: {min(100.0, (val / max_w) * 100.0):.0f}%"></div>'
        f"</div>"
        f'<span class="sb-weight-val">{val:.1f}</span>'
        f"</div>"
        for label, val in weight_labels
    )

    st.html(
        '<div class="sb-spec-card">'
        '<div class="sb-spec-grid">'
        '<div class="sb-spec-item">'
        '<span class="sb-spec-k">Catalog</span>'
        f'<span class="sb-spec-v">{len(rec.manga_df):,}</span>'
        "</div>"
        '<div class="sb-spec-item">'
        '<span class="sb-spec-k">Users</span>'
        f'<span class="sb-spec-v">{len(rec.user_ratings):,}</span>'
        "</div>"
        '<div class="sb-spec-item">'
        '<span class="sb-spec-k">Features</span>'
        f'<span class="sb-spec-v sb-spec-v-accent">{rec.item_matrix.shape[1]:,}</span>'
        "</div>"
        '<div class="sb-spec-item">'
        '<span class="sb-spec-k">Gamma</span>'
        f'<span class="sb-spec-v sb-spec-v-accent">{rec.gamma:g}</span>'
        "</div>"
        "</div>"
        '<div class="sb-weights-title">TF-IDF Field Weights</div>'
        f"{weight_rows_html}"
        "</div>"
    )


def render_manga_card(row, show_reason=True, key_prefix="rec"):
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
    genres_raw = (
        str(row["genres_display"])
        if pd.notna(row["genres_display"]) and str(row["genres_display"]).strip()
        else "Unspecified"
    )
    genre_tags = [g.strip() for g in genres_raw.split(",") if g.strip()] or ["Unspecified"]
    mean_score = f"{row['mean']:.2f}" if pd.notna(row["mean"]) else "N/A"
    image_url = str(row["image_url"]).strip() if pd.notna(row["image_url"]) else ""
    synopsis = str(row["synopsis_display"]).strip() if pd.notna(row["synopsis_display"]) else ""

    rank_cls = "rank-pill rank-pill-top" if rank == 1 else "rank-pill"
    if show_reason and "max_item_cosine" in row:
        score_html = (
            f'<span class="score-pill">Score {row["similarity_score"]:.4f}</span>'
            f'<span class="peak-pill">Peak {row["max_item_cosine"]:.2f}</span>'
        )
    else:
        score_html = (
            f'<span class="score-pill">Cosine {row["similarity_score"]:.4f}</span>'
        )

    genres_html = "".join(
        f'<span class="genre-pill">{html.escape(tag)}</span>' for tag in genre_tags
    )
    match_html = ""
    if show_reason and "matched_from" in row and pd.notna(row["matched_from"]):
        match_text = html.escape(str(row["matched_from"]))
        match_html = (
            f'<div class="match-box"><strong>Similar to your rated manga:</strong> '
            f"{match_text}</div>"
        )

    card_body = (
        f'<div class="card-head">'
        f'<div class="card-title-group">'
        f'<span class="{rank_cls}">#{rank}</span>'
        f'<span class="card-title">{html.escape(title)}</span>'
        f"</div>"
        f'<div class="score-group">{score_html}</div>'
        f"</div>"
        f'<div class="card-meta">'
        f'<div class="card-meta-row">'
        f'<span class="format-pill">{html.escape(media_type)}</span>'
        f"<span>MAL ID: {manga_id} | Status: {html.escape(status)} | MAL Mean: {html.escape(mean_score)}</span>"
        f"</div>"
        f"<div>Author: {html.escape(authors)} | Magazine: {html.escape(magazine)}</div>"
        f"</div>"
        f'<div class="genre-list">{genres_html}</div>'
        f"{match_html}"
    )

    with st.container(border=True, key=f"rec_card_{key_prefix}_{rank}_{manga_id}"):
        col_img, col_info = st.columns([1.15, 5.85], gap="medium")
        with col_img:
            if image_url.startswith("http"):
                st.image(image_url, width=100)
            else:
                st.caption("No cover image")

        with col_info:
            st.html(card_body)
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


def main():
    try:
        rec = load_recommender()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()
    eval_df, eval_meta = load_evaluation_results()

    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "user"
    if "saved_user_id" not in st.session_state:
        st.session_state["saved_user_id"] = SAMPLE_USERS[0]
    if "run_user_rec" not in st.session_state:
        st.session_state["run_user_rec"] = False
    if "saved_manga_query" not in st.session_state:
        st.session_state["saved_manga_query"] = SAMPLE_MANGA[0]
    if "run_item_rec" not in st.session_state:
        st.session_state["run_item_rec"] = False

    st.html(build_styles(dark_mode=st.session_state["dark_mode"]))

    active_users = [
        uname
        for uname, (_, scores) in rec.user_ratings.items()
        if len(scores) >= 10
    ]

    with st.sidebar:
        st.html('<div class="sb-section-title">Candidate Pool</div>')
        scope = st.radio(
            "Candidate pool for user recommendations",
            options=[
                f"Full Catalog ({len(rec.manga_df):,} manga)",
                f"Rated Manga Only ({rec.rated_item_mask.sum():,} manga)",
            ],
            index=0,
            label_visibility="collapsed",
            help="Full Catalog includes unrated manga as well.",
        )
        rated_pool_only = scope.startswith("Rated")
        st.html('<div class="sb-pool-note">Applies to User ID recommendations</div>')

        st.divider()
        st.html('<div class="sb-section-title">Quick Demo Profiles</div>')
        for uname in SAMPLE_USERS:
            rated_cnt = len(rec.user_ratings[uname][1]) if uname in rec.user_ratings else 0
            st.button(
                f"{uname} ({rated_cnt})",
                key=f"sb_user_{uname}",
                on_click=select_sample_user,
                args=(uname,),
                width="stretch",
            )
        st.button(
            "Pick Random Active User",
            key="sb_random_user",
            on_click=select_random_user,
            args=(active_users,),
            width="stretch",
        )

        st.divider()
        st.html('<div class="sb-section-title">Model Snapshot</div>')
        render_sidebar_spec_card(rec)

    render_top_navbar()

    active_tab = st.session_state["active_tab"]

    with st.container(key="page_body"):
        render_section_nav()

        if active_tab == "user":
            st.subheader("Top-5 Recommendations by User ID", anchor=False)
            if "user_id_widget" not in st.session_state:
                st.session_state["user_id_widget"] = st.session_state["saved_user_id"]
            c_in, c_btn = st.columns([2.8, 1.7], vertical_alignment="bottom")
            with c_in:
                user_input = st.text_input(
                    "User ID (MyAnimeList Username)",
                    key="user_id_widget",
                    on_change=sync_user_input,
                    placeholder="Enter a username, e.g., alixlefifou or wrath",
                )
            with c_btn:
                if st.button(
                    "Generate Recommendations",
                    type="primary",
                    width="stretch",
                    key="btn_gen_user",
                ):
                    st.session_state["saved_user_id"] = user_input
                    st.session_state["run_user_rec"] = True

            if not st.session_state["run_user_rec"]:
                st.html(
                    '<div class="empty-hint">'
                    "Enter a MyAnimeList username above or pick a profile from the sidebar "
                    "to generate top-5 recommendations."
                    "</div>"
                )
            else:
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
                    st.html(
                        f'<div class="status-banner">'
                        f"Top 5 recommendations for user '{html.escape(cleaned_uid)}'"
                        f"</div>"
                    )

                    u1, u2, u3, u4 = st.columns([0.95, 1.0, 0.9, 1.35])
                    u1.metric("Rated Manga", f"{profile['total_rated']:,}")
                    u2.metric("Positive (7+)", f"{profile['positive_count']:,}")
                    u3.metric("Mean Score", f"{profile['mean_score']:.2f}")
                    u4.metric("Top Genre", profile["top_genre"])

                    recs_df = rec.recommend_for_user(
                        cleaned_uid, top_k=5, rated_pool_only=rated_pool_only
                    )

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
                        render_manga_card(row, show_reason=True, key_prefix="user")

                    with st.expander("Show user's highest-rated manga", expanded=False):
                        hist_df = rec.get_user_history(cleaned_uid, top_n=10).copy()
                        hist_df["media_type"] = hist_df["media_type"].map(format_label)
                        hist_df["mean"] = hist_df["mean"].map(
                            lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
                        )
                        hist_df = hist_df.rename(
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
                        st.table(hist_df.set_index("MAL ID"))

        elif active_tab == "item":
            st.subheader("Find 5 Similar Manga", anchor=False)
            st.caption("Select an example below or enter any manga title / MAL ID:")
            if "manga_query_widget" not in st.session_state:
                st.session_state["manga_query_widget"] = st.session_state["saved_manga_query"]

            chip_cols = st.columns([0.8, 0.8, 0.95, 1.05, 1.55], gap="small")
            for col, mtitle in zip(chip_cols, SAMPLE_MANGA):
                col.button(
                    mtitle,
                    key=f"chip_manga_{mtitle}",
                    on_click=select_sample_manga,
                    args=(mtitle,),
                    width="stretch",
                )

            m_in, m_btn = st.columns([2.8, 1.7], vertical_alignment="bottom")
            with m_in:
                manga_query = st.text_input(
                    "Manga Title or MAL ID",
                    key="manga_query_widget",
                    on_change=sync_manga_input,
                    placeholder="e.g., Monster, Berserk, or 1",
                )
            with m_btn:
                if st.button(
                    "Find Similar Manga",
                    type="primary",
                    width="stretch",
                    key="btn_gen_item",
                ):
                    st.session_state["saved_manga_query"] = manga_query
                    st.session_state["run_item_rec"] = True

            if not st.session_state["run_item_rec"]:
                st.html(
                    '<div class="empty-hint">'
                    "Select a sample title above or enter any manga title / MAL ID "
                    "to find 5 similar works."
                    "</div>"
                )
            else:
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
                        q_genres = (
                            str(q_row["genres_display"]).strip()
                            if pd.notna(q_row["genres_display"]) and str(q_row["genres_display"]).strip()
                            else "N/A"
                        )
                        q_authors = (
                            str(q_row["authors_display"]).strip()
                            if pd.notna(q_row["authors_display"]) and str(q_row["authors_display"]).strip()
                            else "Unknown"
                        )
                        st.html(
                            '<div class="selected-banner">'
                            f'<strong>Selected Manga:</strong> {html.escape(str(q_row["title"]))} '
                            f'(MAL ID: {int(q_row["id"])}) | '
                            f'<strong>Type:</strong> {html.escape(format_label(q_row["media_type"]))}'
                            '<div class="selected-banner-meta">'
                            f'<strong>Genres:</strong> {html.escape(q_genres)} | '
                            f'<strong>Author:</strong> {html.escape(q_authors)}'
                            "</div>"
                            "</div>"
                        )
                        other_editions = find_other_editions(rec.manga_df, q_row)
                        if other_editions:
                            st.caption(
                                "Other editions with the same title: "
                                + ", ".join(other_editions)
                                + ". Enter a MAL ID above to query a specific edition."
                            )
                        for _, row in sim_df.iterrows():
                            render_manga_card(row, show_reason=False, key_prefix="item")

        else:
            st.subheader("Evaluation Results (80/20 Split)", anchor=False)
            if eval_df is not None:
                if eval_meta:
                    st.caption(
                        f"Split: {eval_meta['split']} | "
                        f"Train: {eval_meta['train_ratings']:,} | "
                        f"Test: {eval_meta['test_ratings']:,} | "
                        f"Evaluated users: {eval_meta['evaluated_users']:,}"
                    )
                display_eval = eval_df.copy()
                for col in ("Precision@5", "Recall@5", "MAP@5", "HitRate@5"):
                    if col in display_eval.columns:
                        display_eval[col] = display_eval[col].map("{:.4f}".format)
                if "Ranking seconds" in display_eval.columns:
                    display_eval["Ranking seconds"] = display_eval["Ranking seconds"].map("{:.2f}".format)
                if "Mean distinct authors" in display_eval.columns:
                    display_eval["Mean distinct authors"] = display_eval["Mean distinct authors"].map("{:.2f}".format)
                st.table(display_eval.set_index("Model"))
            else:
                st.info("Run `python src/evaluate.py` first to generate evaluation results.")

            fig_perf = FIGURES_DIR / "fig3_performance_comparison.png"
            if fig_perf.exists():
                with st.container(border=True, key="fig_card_perf"):
                    st.image(str(fig_perf), caption="Model Performance Comparison", width="stretch")


if __name__ == "__main__":
    main()
