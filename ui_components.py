"""Reusable HTML, SVG icon, image encoding, and Plotly chart helpers."""

import base64
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from text_utils import CATEGORIES, CATEGORY_DESCRIPTIONS, TEAM_MAPPING

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

# Consistent light purple & white portal palette
PURPLE = "#7C3AED"
PURPLE_DARK = "#5B21B6"
PURPLE_MID = "#8B5CF6"
PURPLE_SOFT = "#A78BFA"
PURPLE_LIGHT = "#C4B5FD"
LAVENDER = "#EDE9FE"
BORDER_LAV = "#DDD6FE"
TEXT_DARK = "#30243F"
MUTED_TEXT = "#675878"

CATEGORY_COLORS = {
    "Technical": PURPLE_DARK,
    "Attendance": PURPLE,
    "Assessment": PURPLE_MID,
    "Schedule": PURPLE_SOFT,
}

# Minimal, crisp inline SVG icons (no emojis)
SVG_ICONS = {
    "logo": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3L2 8l10 5 10-5-10-5z"/>'
        '<path d="M6 10.5V16c0 1.8 2.7 3 6 3s6-1.2 6-3v-5.5"/>'
        '<path d="M22 10v5"/></svg>'
    ),
    "Technical": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="3" width="20" height="14" rx="2"/>'
        '<line x1="8" y1="21" x2="16" y2="21"/>'
        '<line x1="12" y1="17" x2="12" y2="21"/></svg>'
    ),
    "Attendance": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="18" height="18" rx="2"/>'
        '<line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/>'
        '<line x1="3" y1="10" x2="21" y2="10"/>'
        '<path d="M9 16l2 2 4-4"/></svg>'
    ),
    "Assessment": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="9" y1="13" x2="15" y2="13"/>'
        '<line x1="9" y1="17" x2="13" y2="17"/></svg>'
    ),
    "Schedule": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/>'
        '<polyline points="12 7 12 12 15.5 14"/></svg>'
    ),
    "inbox": (
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#9D8BB6" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/>'
        '<path d="M5.45 5.11L2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89'
        'A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/></svg>'
    ),
}


def load_image_data_uri(filename: str) -> str:
    """Read a local image from assets/ and return a base64 data URI."""
    path = ASSETS_DIR / filename
    suffix = path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def load_css() -> str:
    """Read the portal stylesheet from assets/styles.css."""
    return (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")


def render_category_cards_html() -> str:
    """Build the four support category cards shown on the homepage."""
    cards = []
    for cat in CATEGORIES:
        icon = SVG_ICONS[cat]
        team = escape(TEAM_MAPPING[cat])
        desc = escape(CATEGORY_DESCRIPTIONS[cat])
        cards.append(
            f'<div class="category-card">'
            f'<div class="category-icon">{icon}</div>'
            f'<div class="category-title">{escape(cat)}</div>'
            f'<div class="category-team">{team}</div>'
            f'<p class="category-desc">{desc}</p>'
            f'</div>'
        )
    return f'<div class="category-grid">{"".join(cards)}</div>'


def render_prediction_card_html(
    category: str,
    team: str,
    confidence: float,
    probs: dict[str, float],
    needs_review: bool,
    model_name: str,
    threshold: float,
) -> str:
    """Render the clean prediction result card for the Analyze Ticket page."""
    pct = round(confidence * 100)
    if needs_review:
        badge_html = '<span class="result-badge result-badge-review">Review Needed</span>'
        lead_text = "This ticket may require manual review."
        dest_cls = "result-meta-value-amber"
        bar_cls = "score-bar-fill-review"
        note_cls = "result-note-review"
        note_text = (
            f"The top model score ({pct}%) is below the {int(threshold * 100)}% review threshold. "
            "A coordinator should check this message before forwarding it."
        )
        top_fill_cls = "prob-fill prob-fill-top-review"
    else:
        badge_html = '<span class="result-badge result-badge-ok">Suggested Route</span>'
        lead_text = "Your ticket has been analyzed successfully."
        dest_cls = "result-meta-value"
        bar_cls = "score-bar-fill-ok"
        note_cls = "result-note-ok"
        note_text = "Coordinators confirm the suggested support team before taking action."
        top_fill_cls = "prob-fill prob-fill-top"

    rows = []
    for label, p_val in sorted(probs.items(), key=lambda item: item[1], reverse=True):
        width = max(1.0, p_val * 100.0)
        fill_class = top_fill_cls if label == category else "prob-fill"
        rows.append(
            f'<div class="prob-row">'
            f'<span class="prob-label">{escape(label)}</span>'
            f'<div class="prob-track"><div class="{fill_class}" style="width:{width:.1f}%"></div></div>'
            f'<span class="prob-pct">{p_val * 100:.1f}%</span>'
            f'</div>'
        )

    return (
        f'{badge_html}'
        f'<div class="result-category">{escape(category)}</div>'
        f'<p class="result-lead">{escape(lead_text)}</p>'
        f'<div class="result-meta-row">'
        f'<span class="result-meta-label">Suggested destination</span>'
        f'<span class="{dest_cls}">{escape(team)}</span>'
        f'</div>'
        f'<div class="result-meta-row">'
        f'<span class="result-meta-label">Highest model score</span>'
        f'<span class="result-meta-value">{pct}%</span>'
        f'</div>'
        f'<div class="score-bar-track"><div class="{bar_cls}" style="width:{max(2, pct)}%"></div></div>'
        f'<div class="result-note {note_cls}">{escape(note_text)}</div>'
        f'<div class="prob-breakdown">'
        f'<div class="prob-breakdown-title">Score breakdown ({escape(model_name)})</div>'
        f'{"".join(rows)}'
        f'</div>'
    )


def apply_clean_layout(fig: go.Figure, height: int = 320, title: str = "") -> go.Figure:
    """Apply consistent white and soft-lavender styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="DM Sans, Inter, sans-serif", size=14, color=TEXT_DARK), x=0.0),
        height=height,
        margin=dict(l=42, r=20, t=44 if title else 24, b=42),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, DM Sans, sans-serif", size=12, color=TEXT_DARK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        xaxis=dict(showgrid=False, linecolor=BORDER_LAV, tickfont=dict(color=TEXT_DARK)),
        yaxis=dict(showgrid=True, gridcolor="#F2EEFD", zeroline=False, linecolor=BORDER_LAV, tickfont=dict(color=MUTED_TEXT)),
    )
    return fig


def make_category_bar_chart(counts: pd.Series, title: str = "Tickets by Category") -> go.Figure:
    """Create a vertical bar chart for category counts."""
    ordered = counts.reindex([c for c in CATEGORIES if c in counts.index]).fillna(0)
    # Also include any unexpected label such as Unclassified
    extras = counts.drop(labels=[c for c in CATEGORIES if c in counts.index], errors="ignore")
    if not extras.empty:
        ordered = pd.concat([ordered, extras])
    colors = [CATEGORY_COLORS.get(c, PURPLE_LIGHT) for c in ordered.index]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered.index.tolist(),
                y=ordered.values.tolist(),
                marker_color=colors,
                text=[int(v) for v in ordered.values],
                textposition="outside",
                cliponaxis=False,
                width=0.55,
            )
        ]
    )
    apply_clean_layout(fig, height=300, title=title)
    fig.update_yaxes(title_text="Tickets", rangemode="tozero", range=[0, max(ordered.values.tolist() + [1]) * 1.18])
    return fig


def make_split_category_chart(df: pd.DataFrame) -> go.Figure:
    """Create a stacked bar chart showing train / validation / test counts per category."""
    cross = pd.crosstab(df["category"], df["split"]).reindex(CATEGORIES).fillna(0)
    split_colors = {"train": PURPLE_DARK, "validation": PURPLE, "test": PURPLE_LIGHT}
    fig = go.Figure()
    for split in ["train", "validation", "test"]:
        if split in cross.columns:
            fig.add_trace(
                go.Bar(
                    name=split.capitalize(),
                    x=cross.index.tolist(),
                    y=cross[split].tolist(),
                    marker_color=split_colors[split],
                    width=0.55,
                )
            )
    fig.update_layout(barmode="stack")
    apply_clean_layout(fig, height=300, title="Split Distribution by Category")
    fig.update_yaxes(title_text="Tickets", rangemode="tozero")
    return fig


def make_length_histogram(df: pd.DataFrame) -> go.Figure:
    """Show message word-count distribution across the dataset."""
    lengths = df["message"].astype(str).apply(lambda s: len(s.split()))
    fig = go.Figure(
        data=[
            go.Histogram(
                x=lengths,
                nbinsx=14,
                marker_color=PURPLE_MID,
                marker_line_color="#FFFFFF",
                marker_line_width=1,
            )
        ]
    )
    apply_clean_layout(fig, height=290, title="Message Length Distribution (Words)")
    fig.update_xaxes(title_text="Words per message")
    fig.update_yaxes(title_text="Tickets")
    return fig


def make_model_comparison_chart(metrics: dict, split_name: str = "validation") -> go.Figure:
    """Compare TF-IDF + Logistic Regression vs GRU on accuracy and macro F1."""
    lr = metrics["models"]["logreg"][split_name]
    gru = metrics["models"]["gru"][split_name]
    labels = ["Accuracy", "Macro F1"]
    fig = go.Figure(
        data=[
            go.Bar(
                name="TF-IDF + Logistic Regression",
                x=labels,
                y=[lr["accuracy"] * 100, lr["macro_f1"] * 100],
                marker_color=PURPLE_DARK,
                text=[f"{lr['accuracy']*100:.1f}%", f"{lr['macro_f1']*100:.1f}%"],
                textposition="outside",
                width=0.3,
            ),
            go.Bar(
                name="Embedding + GRU (32 units)",
                x=labels,
                y=[gru["accuracy"] * 100, gru["macro_f1"] * 100],
                marker_color=PURPLE_SOFT,
                text=[f"{gru['accuracy']*100:.1f}%", f"{gru['macro_f1']*100:.1f}%"],
                textposition="outside",
                width=0.3,
            ),
        ]
    )
    fig.update_layout(barmode="group")
    apply_clean_layout(fig, height=310, title=f"{split_name.capitalize()} Split Comparison (%)")
    fig.update_yaxes(range=[0, 114], title_text="Score (%)")
    return fig


def make_training_curve_chart(history: dict, metric: str = "loss") -> go.Figure:
    """Plot GRU training vs validation loss or accuracy across epochs."""
    epochs = history["epoch"]
    if metric == "loss":
        tr_y = history["train_loss"]
        va_y = history["val_loss"]
        title = "GRU Training vs Validation Loss"
        y_title = "Cross-Entropy Loss"
    else:
        tr_y = [v * 100 for v in history["train_acc"]]
        va_y = [v * 100 for v in history["val_acc"]]
        title = "GRU Training vs Validation Accuracy"
        y_title = "Accuracy (%)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=tr_y,
            mode="lines+markers",
            name="Training",
            line=dict(color=PURPLE_DARK, width=2.2),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=va_y,
            mode="lines+markers",
            name="Validation",
            line=dict(color=PURPLE_SOFT, width=2.2),
            marker=dict(size=6),
        )
    )
    apply_clean_layout(fig, height=295, title=title)
    fig.update_xaxes(title_text="Epoch", dtick=1, showgrid=True, gridcolor="#F5F2FD")
    fig.update_yaxes(title_text=y_title, rangemode="tozero")
    if metric == "acc":
        fig.update_yaxes(range=[0, 108])
    return fig


def make_confusion_matrix_chart(cm: list[list[int]], title: str) -> go.Figure:
    """Plot a clean lavender-to-purple confusion matrix heatmap."""
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=CATEGORIES,
            y=CATEGORIES,
            colorscale=[
                [0.0, "#FAF8FF"],
                [0.25, LAVENDER],
                [0.6, PURPLE_SOFT],
                [1.0, PURPLE_DARK],
            ],
            showscale=False,
            text=z,
            texttemplate="%{text}",
            textfont=dict(size=14, family="DM Sans, Inter, sans-serif"),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    apply_clean_layout(fig, height=340, title=title)
    fig.update_xaxes(title_text="Predicted Category", side="bottom")
    fig.update_yaxes(title_text="Actual Category", autorange="reversed")
    fig.update_layout(margin=dict(l=88, r=24, t=48, b=52))
    return fig
