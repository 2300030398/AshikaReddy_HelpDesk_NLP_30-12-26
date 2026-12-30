"""Campus Helpdesk - Student Support Ticket Classification Portal.

Run locally with:
    python -m streamlit run app.py
"""

import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import time
import uuid

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

from gru_classifier import NumpyGRUClassifier
from text_utils import (
    CATEGORIES,
    CATEGORY_DESCRIPTIONS,
    MANUAL_REVIEW_THRESHOLD,
    TEAM_MAPPING,
    clean_text,
    get_suggested_team,
)
from ui_components import (
    SVG_ICONS,
    load_css,
    load_image_data_uri,
    make_category_bar_chart,
    make_confusion_matrix_chart,
    make_length_histogram,
    make_model_comparison_chart,
    make_split_category_chart,
    make_training_curve_chart,
    render_category_cards_html,
    render_prediction_card_html,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Student_Helpdesk_Tickets.csv"
FEEDBACK_PATH = BASE_DIR / "data" / "user_feedback.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

FEEDBACK_COLUMNS = [
    "feedback_id",
    "timestamp",
    "original_query",
    "predicted_category",
    "confidence_pct",
    "model_used",
    "helpful",
    "corrected_category",
    "feedback_text",
]

NAV_PAGES = [
    "Home",
    "Analyze Ticket",
    "Bulk Prediction",
    "Dataset Overview",
    "Model Performance",
    "About",
]

SAMPLE_QUERIES = {
    "Technical": "My Python notebook keeps crashing whenever I run the training cell.",
    "Attendance": "I attended the morning class on Zoom, but my attendance is marked absent.",
    "Assessment": "I need another day to finish and submit my coding assignment.",
    "Schedule": "What time is the next workshop session scheduled for our batch?",
    "Mixed / Ambiguous": "My laptop lost Wi-Fi during the quiz so I missed part of the session and my attendance is missing.",
}

SAMPLE_BULK_CSV = """ticket_id,message
S101,The LMS shows an error whenever I try to upload my notebook.
S102,I attended yesterday's lab but the register still shows absent.
S103,Could I request an extra day to complete the coding assignment?
S104,Will tomorrow's afternoon session be held online or in the classroom?
S105,My internet dropped during the test and I need a retake and attendance update.
S106,Please share the timetable for next week's training sessions.
"""

st.set_page_config(
    page_title="Campus Helpdesk | Student Support Portal",
    page_icon="CH",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        import train_models

        train_models.main()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    try:
        logreg = joblib.load(MODELS_DIR / "tfidf_logreg.joblib")
        gru = NumpyGRUClassifier.load(str(MODELS_DIR / "gru_model.npz"))
    except Exception:
        # Rebuild artifacts automatically if Python/scikit-learn versions differ in cloud deployment.
        import train_models

        train_models.main()
        logreg = joblib.load(MODELS_DIR / "tfidf_logreg.joblib")
        gru = NumpyGRUClassifier.load(str(MODELS_DIR / "gru_model.npz"))
    return {"logreg": logreg, "gru": gru}


@st.cache_data(show_spinner=False)
def load_assets() -> dict[str, str]:
    return {
        "css": load_css(),
        "jacaranda": load_image_data_uri("jacaranda_campus.jpg"),
        "white_library": load_image_data_uri("white_library.jpg"),
        "students_walking": load_image_data_uri("students_walking.jpg"),
        "modern_courtyard": load_image_data_uri("modern_courtyard.jpg"),
        "helpdesk_counter": load_image_data_uri("helpdesk_counter.jpg"),
        "campus_hero": load_image_data_uri("campus_hero.jpg"),
        "services": load_image_data_uri("student_services.jpg"),
        "campus_library": load_image_data_uri("campus_library.jpg"),
    }


def save_user_feedback(
    prediction_id: str,
    original_query: str,
    predicted_category: str,
    confidence: float,
    model_used: str,
    helpful: bool,
    corrected_category: str = "",
    feedback_text: str = "",
) -> tuple[bool, str]:
    """Append one feedback row to data/user_feedback.csv while preventing duplicates.

    User feedback is stored for review only and never retrains the models automatically.
    """
    try:
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing_ids: set[str] = set()
        file_exists = FEEDBACK_PATH.exists()

        if file_exists:
            with open(FEEDBACK_PATH, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("feedback_id"):
                        existing_ids.add(row["feedback_id"])

        if prediction_id in existing_ids:
            return False, "duplicate"

        row_data = {
            "feedback_id": prediction_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "original_query": original_query.strip(),
            "predicted_category": predicted_category,
            "confidence_pct": round(confidence * 100, 1),
            "model_used": model_used,
            "helpful": "Yes" if helpful else "No",
            "corrected_category": corrected_category if not helpful else "",
            "feedback_text": feedback_text.strip(),
        }

        with open(FEEDBACK_PATH, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)

        return True, "saved"
    except Exception:
        return False, "error"


def load_feedback_count() -> int:
    """Count saved feedback entries without failing if the file does not exist yet."""
    if not FEEDBACK_PATH.exists():
        return 0
    try:
        fb_df = pd.read_csv(FEEDBACK_PATH)
        return int(len(fb_df))
    except Exception:
        return 0


def predict_single(message: str, model_key: str, models: dict) -> dict:
    """Run identical preprocessing and probability prediction for a single query."""
    cleaned = clean_text(message)
    probs_arr = models[model_key].predict_proba([cleaned])[0]
    top_idx = int(np.argmax(probs_arr))
    category = CATEGORIES[top_idx]
    confidence = float(probs_arr[top_idx])
    team, needs_review = get_suggested_team(category, confidence, MANUAL_REVIEW_THRESHOLD)
    probs_dict = {CATEGORIES[i]: float(probs_arr[i]) for i in range(len(CATEGORIES))}
    return {
        "prediction_id": uuid.uuid4().hex[:12],
        "message": message.strip(),
        "category": category,
        "confidence": confidence,
        "team": team,
        "needs_review": needs_review,
        "probs": probs_dict,
        "model_key": model_key,
    }


def predict_batch(messages: list[str], model_key: str, models: dict, progress_bar=None) -> pd.DataFrame:
    """Predict categories and suggested routes for a list of ticket messages."""
    model = models[model_key]
    total = len(messages)
    chunk_size = max(1, min(16, total))
    rows = []

    for start in range(0, total, chunk_size):
        chunk = messages[start : start + chunk_size]
        cleaned_chunk = [clean_text(m) for m in chunk]
        probs_batch = model.predict_proba(cleaned_chunk)
        for probs_arr in probs_batch:
            top_idx = int(np.argmax(probs_arr))
            category = CATEGORIES[top_idx]
            confidence = float(probs_arr[top_idx])
            team, needs_review = get_suggested_team(category, confidence, MANUAL_REVIEW_THRESHOLD)
            rows.append(
                {
                    "predicted_category": category,
                    "suggested_team": team,
                    "top_score": round(confidence * 100, 1),
                    "review_status": "Manual review" if needs_review else "Ready to route",
                }
            )
        if progress_bar is not None:
            done = min(start + chunk_size, total)
            progress_bar.progress(done / total, text=f"Analyzing tickets ({done} of {total})...")
        time.sleep(0.03)

    return pd.DataFrame(rows)


def compute_top_keywords(df: pd.DataFrame, top_n: int = 7) -> list[dict]:
    """Compute representative terms per category from the training split only."""
    train_df = df[df["split"] == "train"]
    vec = TfidfVectorizer(stop_words="english", max_features=300)
    tfidf_mat = vec.fit_transform([clean_text(m) for m in train_df["message"]])
    terms = np.array(vec.get_feature_names_out())

    rows = []
    for cat in CATEGORIES:
        mask = (train_df["category"] == cat).values
        mean_weights = np.asarray(tfidf_mat[mask].mean(axis=0)).ravel()
        top_indices = np.argsort(mean_weights)[::-1][:top_n]
        rows.append({"category": cat, "keywords": ", ".join(terms[top_indices])})
    return rows


def go_to(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def render_navbar() -> None:
    current = st.session_state["active_page"]
    with st.container(key="top_navbar"):
        cols = st.columns([2.55, 0.72, 1.15, 1.25, 1.32, 1.42, 0.70])
        with cols[0]:
            st.markdown(
                f'<div class="brand-lockup">'
                f'<span class="brand-icon">{SVG_ICONS["logo"]}</span>'
                f'<span class="brand-text-wrap">'
                f'<span class="brand-title">Campus Helpdesk</span>'
                f'<span class="brand-subtitle">Student Support Portal</span>'
                f'</span></div>',
                unsafe_allow_html=True,
            )
        for idx, page_name in enumerate(NAV_PAGES, start=1):
            with cols[idx]:
                btn_type = "primary" if current == page_name else "secondary"
                st.button(
                    page_name,
                    key=f"nav_btn_{page_name}",
                    type=btn_type,
                    width="stretch",
                    on_click=go_to,
                    args=(page_name,),
                )


def render_footer(metrics: dict) -> None:
    selected_name = escape(metrics["selected_model_name"])
    st.markdown(
        f'<div class="portal-footer">'
        f'<span>Campus Helpdesk Portal &middot; Learning prototype using fictional ticket messages only</span>'
        f'<span>Default model: {selected_name} &middot; Manual review threshold: {int(MANUAL_REVIEW_THRESHOLD * 100)}%</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_home_page(assets: dict, metrics: dict) -> None:
    selected_key = metrics["selected_model_key"]
    selected_test = metrics["models"][selected_key]["test"]
    selected_short = metrics["models"][selected_key]["short_name"]
    ds = metrics["dataset_summary"]

    # Asymmetrical split-screen hero with layered campus, student & library collage
    with st.container(key="split_hero"):
        hero_left, hero_right = st.columns([1.02, 1.18], gap="large")
        with hero_left:
            st.markdown(
                '<div class="split-hero-copy">'
                '<span class="split-hero-eyebrow">University Student Support</span>'
                '<h1 class="split-hero-title">Campus support, <span class="split-hero-accent">made simpler.</span></h1>'
                '<p class="split-hero-desc">Tell us what you need help with, and we will suggest the right support team.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

            btn_left, btn_right = st.columns([1.0, 1.0], gap="small")
            with btn_left:
                st.button(
                    "Analyze a Ticket",
                    key="hero_analyze_btn",
                    type="primary",
                    width="stretch",
                    on_click=go_to,
                    args=("Analyze Ticket",),
                )
            with btn_right:
                st.button(
                    "Upload Dataset",
                    key="hero_upload_btn",
                    type="secondary",
                    width="stretch",
                    on_click=go_to,
                    args=("Bulk Prediction",),
                )

            st.markdown(
                '<div class="split-hero-meta">'
                f'<span class="split-hero-meta-item"><span class="split-hero-meta-dot"></span>{selected_test["accuracy"] * 100:.1f}% test accuracy</span>'
                f'<span class="split-hero-meta-item"><span class="split-hero-meta-dot"></span>{len(CATEGORIES)} campus teams</span>'
                f'<span class="split-hero-meta-item"><span class="split-hero-meta-dot"></span>Manual review below {int(MANUAL_REVIEW_THRESHOLD * 100)}%</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        with hero_right:
            st.markdown(
                '<div class="hero-collage" aria-label="University campus, students, and library photography collage">'
                '<div class="collage-backdrop"></div>'
                '<div class="collage-main-arch">'
                f'<img class="collage-slide collage-slide-1" src="{assets["jacaranda"]}" alt="University courtyard with blooming purple jacaranda tree">'
                f'<img class="collage-slide collage-slide-2" src="{assets["modern_courtyard"]}" alt="Modern glass academic courtyard with lavender flowerbeds">'
                f'<img class="collage-slide collage-slide-3" src="{assets["campus_hero"]}" alt="Modern university academic building surrounded by lawn">'
                '</div>'
                '<div class="collage-float-students">'
                f'<img src="{assets["students_walking"]}" alt="University students walking together on campus walkway">'
                '</div>'
                '<div class="collage-float-library">'
                f'<img src="{assets["white_library"]}" alt="Bright modern white university library interior">'
                '</div>'
                '<div class="collage-info-chip">'
                '<div class="collage-chip-label">Selected Model</div>'
                f'<div class="collage-chip-value">{escape(selected_short)}</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div class="stat-strip section-fade-on-scroll">'
        f'<div class="stat-item">'
        f'<div class="stat-value">{ds["total_tickets"]}</div>'
        f'<div class="stat-label">Labelled sample tickets</div>'
        f'<div class="stat-meta">{ds["split_counts"]["train"]} train &middot; {ds["split_counts"]["validation"]} val &middot; {ds["split_counts"]["test"]} test</div>'
        f'</div>'
        f'<div class="stat-item">'
        f'<div class="stat-value">{len(CATEGORIES)}</div>'
        f'<div class="stat-label">Support categories</div>'
        f'<div class="stat-meta">Balanced (60 per category)</div>'
        f'</div>'
        f'<div class="stat-item">'
        f'<div class="stat-value">{selected_test["accuracy"] * 100:.1f}%</div>'
        f'<div class="stat-label">Test set accuracy</div>'
        f'<div class="stat-meta">{escape(selected_short)}</div>'
        f'</div>'
        f'<div class="stat-item">'
        f'<div class="stat-value">{selected_test["macro_f1"] * 100:.1f}%</div>'
        f'<div class="stat-label">Test macro F1-score</div>'
        f'<div class="stat-meta">Selected by val macro F1</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">Support Teams</div>'
        '<div class="section-heading">Four departments covered by the portal</div>'
        '<p class="section-sub">Each student message is matched to one of the four campus support categories below.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(render_category_cards_html(), unsafe_allow_html=True)

    st.markdown(
        '<div class="steps-band">'
        '<div class="eyebrow">How It Works</div>'
        '<div class="section-heading" style="margin-top:0;">From question to the right coordinator in three steps</div>'
        '<div class="steps-grid">'
        '<div class="step-item">'
        '<div class="step-number">Step 01</div>'
        '<div class="step-title">Share your query</div>'
        '<p class="step-desc">Enter a single student message or upload a CSV file with multiple requests to review at once.</p>'
        '</div>'
        '<div class="step-item">'
        '<div class="step-number">Step 02</div>'
        '<div class="step-title">Check the suggested category</div>'
        '<p class="step-desc">The trained model predicts the most likely category and shows the score for all four departments.</p>'
        '</div>'
        '<div class="step-item">'
        '<div class="step-number">Step 03</div>'
        '<div class="step-title">Route or review manually</div>'
        '<p class="step-desc">Clear queries point to the suggested team. Messages scoring below 60% are flagged for a closer look.</p>'
        '</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="margin-top:1.55rem;">'
        '<div class="eyebrow">Around Campus</div>'
        '<div class="section-heading" style="margin-top:0;">Supporting students across academic spaces</div>'
        '<p class="section-sub">Built to help students and coordinators handle everyday campus queries more clearly.</p>'
        '</div>'
        '<div class="campus-gallery-grid">'
        '<div class="gallery-card">'
        f'<img src="{assets["students_walking"]}" alt="Students walking together on campus walkway">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">Student Community</div>'
        '<p class="gallery-card-desc">Quick routing for timetable, attendance, and coursework questions between classes.</p>'
        '</div></div>'
        '<div class="gallery-card">'
        f'<img src="{assets["modern_courtyard"]}" alt="Modern glass campus courtyard with lavender flowerbeds">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">Academic Courtyard</div>'
        '<p class="gallery-card-desc">Coordinated support across departments so requests reach the right desk sooner.</p>'
        '</div></div>'
        '<div class="gallery-card">'
        f'<img src="{assets["campus_hero"]}" alt="Sandstone academic building surrounded by green lawn">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">Campus Facilities</div>'
        '<p class="gallery-card-desc">One portal for lab computer issues, portal logins, assessments, and schedules.</p>'
        '</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_feedback_section(pred: dict, model_label: str) -> None:
    """Display the user feedback widget after a prediction and save responses to CSV."""
    pred_id = pred["prediction_id"]
    submitted_ids: set[str] = st.session_state.setdefault("submitted_feedback_ids", set())
    fb_choice_key = f"fb_choice_{pred_id}"

    with st.container(key="feedback_panel"):
        st.markdown(
            '<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.96rem;font-weight:700;color:#30243F;margin-bottom:0.2rem;">'
            'Was this prediction helpful?'
            '</div>'
            '<div style="font-size:0.8rem;color:#675878;margin-bottom:0.55rem;">'
            'Your feedback is saved locally for review and does not retrain the model automatically.'
            '</div>',
            unsafe_allow_html=True,
        )

        if pred_id in submitted_ids:
            st.markdown(
                '<div class="success-callout">Thank you for helping us improve. Feedback for this prediction has already been recorded.</div>',
                unsafe_allow_html=True,
            )
            return

        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            if st.button("Yes, helpful", key=f"fb_yes_{pred_id}", type="secondary", width="stretch"):
                ok, status = save_user_feedback(
                    prediction_id=pred_id,
                    original_query=pred["message"],
                    predicted_category=pred["category"],
                    confidence=pred["confidence"],
                    model_used=model_label,
                    helpful=True,
                )
                if ok or status == "duplicate":
                    submitted_ids.add(pred_id)
                    st.rerun()
                else:
                    st.markdown(
                        '<div class="amber-callout" style="margin-top:0.5rem;">Something went wrong. Please try again.</div>',
                        unsafe_allow_html=True,
                    )

        with fb_col2:
            if st.button("No, needs improvement", key=f"fb_no_{pred_id}", type="secondary", width="stretch"):
                st.session_state[fb_choice_key] = "no"

        if st.session_state.get(fb_choice_key) == "no":
            other_default = 0
            if pred["category"] == CATEGORIES[0]:
                other_default = 1
            corrected_cat = st.selectbox(
                "Select the correct category",
                options=CATEGORIES,
                index=other_default,
                key=f"fb_correct_cat_{pred_id}",
            )
            fb_note = st.text_area(
                "Optional feedback",
                key=f"fb_note_{pred_id}",
                height=72,
                placeholder="Share what the right support team or context should be...",
            )
            if st.button("Submit Feedback", key=f"fb_submit_{pred_id}", type="primary", width="stretch"):
                ok, status = save_user_feedback(
                    prediction_id=pred_id,
                    original_query=pred["message"],
                    predicted_category=pred["category"],
                    confidence=pred["confidence"],
                    model_used=model_label,
                    helpful=False,
                    corrected_category=corrected_cat,
                    feedback_text=fb_note,
                )
                if ok or status == "duplicate":
                    submitted_ids.add(pred_id)
                    st.session_state.pop(fb_choice_key, None)
                    st.rerun()
                else:
                    st.markdown(
                        '<div class="amber-callout" style="margin-top:0.5rem;">Something went wrong. Please try again.</div>',
                        unsafe_allow_html=True,
                    )


def render_analyze_page(assets: dict, metrics: dict, models: dict) -> None:
    st.markdown(
        f'<div class="page-banner" style="background-image: url(\'{assets["services"]}\'); background-position: center 32%;">'
        f'<div class="page-banner-overlay"></div>'
        f'<div class="page-banner-content">'
        f'<h1 class="page-banner-title">Analyze a Support Ticket</h1>'
        f'<p class="page-banner-sub">Enter a student query to see the predicted category, model score, and recommended campus team.</p>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("ticket_input", "")
    st.session_state.setdefault("last_prediction", None)
    st.session_state.setdefault("analyze_error", "")
    st.session_state.setdefault("analyze_notice", "")

    model_options = {
        "logreg": "TF-IDF + Logistic Regression" + (" (Selected)" if metrics["selected_model_key"] == "logreg" else ""),
        "gru": "Embedding + GRU (32 units)" + (" (Selected)" if metrics["selected_model_key"] == "gru" else ""),
    }

    col_left, col_right = st.columns([1.12, 0.88], gap="large")

    with col_left:
        with st.container(key="query_panel"):
            st.markdown(
                '<div class="section-heading" style="font-size:1.2rem;margin-top:0;">How can we help you today?</div>'
                '<p class="section-sub" style="margin-bottom:0.8rem;font-size:0.88rem;">Describe your issue in a few words. Please use fictional messages for demonstration.</p>',
                unsafe_allow_html=True,
            )

            st.text_area(
                "Student query",
                key="ticket_input",
                height=145,
                placeholder="For example: I attended class today, but my attendance is marked absent.",
                label_visibility="collapsed",
            )

            selected_model_key = st.selectbox(
                "Classification model",
                options=["logreg", "gru"],
                index=0 if metrics["selected_model_key"] == "logreg" else 1,
                format_func=lambda k: model_options[k],
            )

            btn_col1, btn_col2 = st.columns([1.4, 0.7])
            with btn_col1:
                analyze_clicked = st.button("Analyze Ticket", type="primary", width="stretch")
            with btn_col2:
                def clear_form() -> None:
                    st.session_state["ticket_input"] = ""
                    st.session_state["last_prediction"] = None
                    st.session_state["analyze_error"] = ""
                    st.session_state["analyze_notice"] = ""

                st.button("Clear", type="secondary", width="stretch", on_click=clear_form)

            if analyze_clicked:
                text = st.session_state["ticket_input"].strip()
                if not text:
                    st.session_state["analyze_error"] = "Please enter your query."
                    st.session_state["analyze_notice"] = ""
                    st.session_state["last_prediction"] = None
                else:
                    st.session_state["analyze_error"] = ""
                    try:
                        with st.spinner("Analyzing your ticket..."):
                            time.sleep(0.25)
                            result = predict_single(text, selected_model_key, models)
                        st.session_state["last_prediction"] = result
                        if result["needs_review"]:
                            st.session_state["analyze_notice"] = "review"
                        else:
                            st.session_state["analyze_notice"] = "success"
                    except Exception:
                        st.session_state["analyze_error"] = "Something went wrong. Please try again."
                        st.session_state["analyze_notice"] = ""

            if st.session_state["analyze_error"]:
                st.markdown(
                    f'<div class="amber-callout" style="margin-top:0.5rem;">{escape(st.session_state["analyze_error"])}</div>',
                    unsafe_allow_html=True,
                )
            elif st.session_state["analyze_notice"] == "success":
                st.markdown(
                    '<div class="success-callout" style="margin-top:0.5rem;">Your ticket has been analyzed successfully.</div>',
                    unsafe_allow_html=True,
                )
            elif st.session_state["analyze_notice"] == "review":
                st.markdown(
                    '<div class="amber-callout" style="margin-top:0.5rem;">This ticket may require manual review.</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div style="font-size:0.77rem;font-weight:600;color:#675878;text-transform:uppercase;letter-spacing:0.06em;margin-top:0.9rem;margin-bottom:0.25rem;">Try a sample message</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="sample_chips"):
                row1 = st.columns(3)
                row2 = st.columns(2)
                sample_items = list(SAMPLE_QUERIES.items())

                def load_sample(sample_text: str) -> None:
                    st.session_state["ticket_input"] = sample_text
                    st.session_state["analyze_error"] = ""
                    st.session_state["analyze_notice"] = ""

                for i, (label, text) in enumerate(sample_items[:3]):
                    with row1[i]:
                        st.button(label, key=f"sample_{label}", width="stretch", on_click=load_sample, args=(text,))
                for i, (label, text) in enumerate(sample_items[3:]):
                    with row2[i]:
                        st.button(label, key=f"sample_{label}", width="stretch", on_click=load_sample, args=(text,))

    with col_right:
        with st.container(key="result_panel"):
            st.markdown(
                '<div class="section-heading" style="font-size:1.2rem;margin-top:0;">Prediction result</div>',
                unsafe_allow_html=True,
            )
            pred = st.session_state["last_prediction"]
            if pred is None:
                st.markdown(
                    f'<div class="empty-state">'
                    f'{SVG_ICONS["inbox"]}'
                    f'<div class="empty-state-title">Waiting for a student message</div>'
                    f'<p class="empty-state-desc">Write a query on the left or pick a sample message, then select Analyze Ticket to see the recommended team.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                model_label = metrics["models"][pred["model_key"]]["short_name"]
                st.markdown(
                    render_prediction_card_html(
                        category=pred["category"],
                        team=pred["team"],
                        confidence=pred["confidence"],
                        probs=pred["probs"],
                        needs_review=pred["needs_review"],
                        model_name=model_label,
                        threshold=MANUAL_REVIEW_THRESHOLD,
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div style="margin-top:0.85rem;font-size:0.79rem;color:#675878;">'
                    f'<strong>Reviewed message:</strong> "{escape(pred["message"])}"</div>',
                    unsafe_allow_html=True,
                )

        if pred is not None:
            model_label = metrics["models"][pred["model_key"]]["short_name"]
            render_feedback_section(pred, model_label)

    st.markdown(
        '<div class="support-strip-card">'
        f'<img src="{assets["helpdesk_counter"]}" alt="Student speaking with a campus helpdesk coordinator">'
        '<div class="support-strip-body">'
        '<div class="eyebrow" style="margin-bottom:0.2rem;">Need Help Writing Your Query?</div>'
        '<div class="support-strip-title">Clear details help coordinators route your request faster</div>'
        '<p class="support-strip-desc">'
        'Include what went wrong, which class or portal is affected, and what you need help with. '
        'If a message mixes two topics (such as a laptop failure during a quiz), the portal marks it for manual review so a coordinator can double-check it.'
        '</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_bulk_page(assets: dict, metrics: dict, models: dict) -> None:
    st.markdown(
        f'<div class="page-banner" style="background-image: url(\'{assets["modern_courtyard"]}\'); background-position: center 48%;">'
        '<div class="page-banner-overlay"></div>'
        '<div class="page-banner-content">'
        '<h1 class="page-banner-title">Bulk Prediction</h1>'
        '<p class="page-banner-sub">Upload a CSV file containing multiple student messages to classify them together and export the routing report.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    with st.container(key="upload_panel"):
        info_col, dl_col = st.columns([3.2, 1.0])
        with info_col:
            st.markdown(
                '<div style="font-size:0.9rem;color:#30243F;line-height:1.55;">'
                '<strong>File requirements:</strong> Upload a valid UTF-8 CSV file containing a <code>message</code> column. '
                'Any additional columns such as <code>ticket_id</code> are kept in the downloadable report.'
                '</div>',
                unsafe_allow_html=True,
            )
        with dl_col:
            st.download_button(
                "Download Sample CSV",
                data=SAMPLE_BULK_CSV.encode("utf-8"),
                file_name="sample_helpdesk_tickets.csv",
                mime="text/csv",
                width="stretch",
            )

        uploaded_file = st.file_uploader(
            "Drag and drop a CSV file here, or browse from your computer",
            type=["csv"],
            label_visibility="visible",
        )

    if uploaded_file is None:
        st.markdown(
            f'<div class="empty-state" style="margin-top:0.75rem;">'
            f'{SVG_ICONS["inbox"]}'
            f'<div class="empty-state-title">No file uploaded yet</div>'
            f'<p class="empty-state-desc">Upload your own CSV file or download the sample template above to try batch ticket routing.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    if not uploaded_file.name.lower().endswith(".csv"):
        st.markdown(
            '<div class="amber-callout">Please upload a valid CSV file.</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        upload_df = pd.read_csv(uploaded_file)
    except Exception:
        st.markdown(
            '<div class="amber-callout">Please upload a valid CSV file.</div>',
            unsafe_allow_html=True,
        )
        return

    if upload_df.empty:
        st.markdown(
            '<div class="amber-callout">Please upload a valid CSV file.</div>',
            unsafe_allow_html=True,
        )
        return

    # Require a 'message' column (case-insensitive check)
    message_col = None
    for col in upload_df.columns:
        if str(col).strip().lower() == "message":
            message_col = col
            break

    if message_col is None:
        st.markdown(
            '<div class="amber-callout">Your dataset must contain a message column.</div>',
            unsafe_allow_html=True,
        )
        return

    missing_mask = upload_df[message_col].isna() | (upload_df[message_col].astype(str).str.strip() == "")
    invalid_count = int(missing_mask.sum())
    valid_count = int(len(upload_df) - invalid_count)

    st.markdown(
        f'<div class="success-callout">Your dataset is ready for analysis. Found <strong>{valid_count}</strong> valid messages'
        + (f' and <strong>{invalid_count}</strong> missing or blank rows.' if invalid_count else '.')
        + '</div>',
        unsafe_allow_html=True,
    )

    with st.container(key="chart_panel"):
        st.markdown('<div style="font-weight:600;color:#30243F;margin-bottom:0.4rem;">Preview uploaded data</div>', unsafe_allow_html=True)
        st.dataframe(upload_df.head(5), width="stretch", hide_index=True)

        c1, c2 = st.columns([2.2, 1.0])
        with c1:
            model_key = st.selectbox(
                "Model to use",
                options=["logreg", "gru"],
                index=0 if metrics["selected_model_key"] == "logreg" else 1,
                format_func=lambda k: metrics["models"][k]["display_name"],
            )
        with c2:
            st.markdown('<div style="height:1.72rem;"></div>', unsafe_allow_html=True)
            run_clicked = st.button("Run Bulk Analysis", type="primary", width="stretch")

    file_sig = f"{uploaded_file.name}:{len(upload_df)}:{message_col}:{model_key}"
    if run_clicked:
        try:
            raw_messages = upload_df[message_col].fillna("").astype(str).tolist()
            progress_bar = st.progress(0.0, text="Preparing tickets for analysis...")
            pred_df = predict_batch(raw_messages, model_key, models, progress_bar=progress_bar)
            progress_bar.empty()

            result_df = pd.concat([upload_df.reset_index(drop=True), pred_df], axis=1)
            if invalid_count > 0:
                blank_idx = missing_mask.reset_index(drop=True)
                result_df.loc[blank_idx, "predicted_category"] = "Invalid / Missing"
                result_df.loc[blank_idx, "suggested_team"] = "Manual review"
                result_df.loc[blank_idx, "top_score"] = 0.0
                result_df.loc[blank_idx, "review_status"] = "Manual review"

            st.session_state["bulk_result_df"] = result_df
            st.session_state["bulk_file_sig"] = file_sig
            st.session_state["bulk_invalid_count"] = invalid_count
        except Exception:
            st.markdown(
                '<div class="amber-callout">Something went wrong. Please try again.</div>',
                unsafe_allow_html=True,
            )

    if "bulk_result_df" in st.session_state and st.session_state.get("bulk_file_sig") == file_sig:
        result_df = st.session_state["bulk_result_df"]
        total = len(result_df)
        review_count = int((result_df["review_status"] == "Manual review").sum())
        routed_count = total - review_count
        valid_scores = result_df.loc[result_df["predicted_category"] != "Invalid / Missing", "top_score"]
        avg_score = float(valid_scores.mean()) if not valid_scores.empty else 0.0

        st.markdown(
            f'<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">Tickets processed</div><div class="kpi-value">{total}</div><div class="kpi-note">{st.session_state.get("bulk_invalid_count", 0)} missing/invalid rows</div></div>'
            f'<div class="kpi-card kpi-card-highlight"><div class="kpi-label">Ready to route</div><div class="kpi-value">{routed_count}</div><div class="kpi-note">Score at or above {int(MANUAL_REVIEW_THRESHOLD * 100)}%</div></div>'
            f'<div class="kpi-card kpi-card-amber"><div class="kpi-label">Manual review needed</div><div class="kpi-value">{review_count}</div><div class="kpi-note">Below threshold or blank</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Average top score</div><div class="kpi-value">{avg_score:.1f}%</div><div class="kpi-note">{escape(metrics["models"][model_key]["short_name"])}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if review_count > 0:
            st.markdown(
                f'<div class="amber-callout" style="margin-bottom:0.85rem;">This ticket may require manual review. <strong>{review_count}</strong> of {total} rows scored below {int(MANUAL_REVIEW_THRESHOLD * 100)}% or contained missing text.</div>',
                unsafe_allow_html=True,
            )

        res_col, chart_col = st.columns([1.45, 0.95], gap="medium")
        with res_col:
            f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
            with f1:
                search_q = st.text_input("Search results", placeholder="Filter by keyword or ticket ID...")
            with f2:
                cat_filter = st.selectbox("Category", options=["All"] + sorted(result_df["predicted_category"].unique().tolist()))
            with f3:
                status_filter = st.selectbox("Review status", options=["All", "Ready to route", "Manual review"])

            filtered = result_df.copy()
            if search_q.strip():
                mask = filtered.astype(str).apply(lambda col: col.str.contains(search_q.strip(), case=False, na=False)).any(axis=1)
                filtered = filtered[mask]
            if cat_filter != "All":
                filtered = filtered[filtered["predicted_category"] == cat_filter]
            if status_filter != "All":
                filtered = filtered[filtered["review_status"] == status_filter]

            st.dataframe(filtered, width="stretch", hide_index=True, height=300)

        with chart_col:
            fig = make_category_bar_chart(result_df["predicted_category"].value_counts(), title="Predicted Categories")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown(
            '<div class="success-callout" style="margin-top:0.5rem;">Your prediction results are ready to download.</div>',
            unsafe_allow_html=True,
        )
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction Report (CSV)",
            data=csv_bytes,
            file_name="campus_helpdesk_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def render_dataset_page(df: pd.DataFrame, metrics: dict) -> None:
    ds = metrics["dataset_summary"]
    total_missing = sum(ds["missing_values"].values())

    st.markdown(
        '<div class="clean-page-header">'
        '<h1 class="clean-page-title">Dataset Overview</h1>'
        '<p class="clean-page-sub">Summary of the fictional student helpdesk dataset used to train and evaluate the ticket classifiers.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card kpi-card-highlight"><div class="kpi-label">Total tickets</div><div class="kpi-value">{ds["total_tickets"]}</div><div class="kpi-note">Fictional labelled messages</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Missing values</div><div class="kpi-value">{total_missing}</div><div class="kpi-note">Across all 4 columns</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Duplicate messages</div><div class="kpi-value">{ds["duplicate_messages"]}</div><div class="kpi-note">Unique text per row</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Data split</div><div class="kpi-value">{ds["split_counts"]["train"]} / {ds["split_counts"]["validation"]} / {ds["split_counts"]["test"]}</div><div class="kpi-note">Train / Validation / Test</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(
            make_category_bar_chart(df["category"].value_counts(), title="Category Balance"),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            make_split_category_chart(df),
            width="stretch",
            config={"displayModeBar": False},
        )

    c3, c4 = st.columns([1.05, 1.0], gap="medium")
    with c3:
        st.plotly_chart(
            make_length_histogram(df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c4:
        kw_rows = compute_top_keywords(df, top_n=7)
        html_rows = "".join(
            f'<tr><td style="font-weight:600;color:#30243F;">{escape(r["category"])}</td>'
            f'<td style="color:#5B21B6;">{escape(TEAM_MAPPING[r["category"]])}</td>'
            f'<td style="color:#675878;">{escape(r["keywords"])}</td></tr>'
            for r in kw_rows
        )
        st.markdown(
            '<div class="surface-card" style="height:100%;">'
            '<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.92rem;font-weight:700;color:#30243F;margin-bottom:0.65rem;">Frequent terms in training messages</div>'
            '<table class="clean-table">'
            '<thead><tr><th>Category</th><th>Team</th><th>Top TF-IDF terms</th></tr></thead>'
            f'<tbody>{html_rows}</tbody></table>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-heading" style="font-size:1.15rem;margin-top:0.85rem;">Browse ticket records</div>',
        unsafe_allow_html=True,
    )
    f1, f2, f3 = st.columns([1.6, 1.0, 1.0])
    with f1:
        query = st.text_input("Search messages", placeholder="Search ticket ID or wording...")
    with f2:
        sel_cat = st.selectbox("Filter by category", options=["All"] + CATEGORIES)
    with f3:
        sel_split = st.selectbox("Filter by split", options=["All", "train", "validation", "test"])

    view_df = df.copy()
    if query.strip():
        mask = (
            view_df["ticket_id"].str.contains(query.strip(), case=False, na=False)
            | view_df["message"].str.contains(query.strip(), case=False, na=False)
        )
        view_df = view_df[mask]
    if sel_cat != "All":
        view_df = view_df[view_df["category"] == sel_cat]
    if sel_split != "All":
        view_df = view_df[view_df["split"] == sel_split]

    st.caption(f"Showing {len(view_df)} of {len(df)} records.")
    st.dataframe(view_df, width="stretch", hide_index=True, height=320)


def render_performance_page(metrics: dict) -> None:
    selected_key = metrics["selected_model_key"]
    selected_info = metrics["models"][selected_key]
    other_key = "gru" if selected_key == "logreg" else "logreg"
    other_info = metrics["models"][other_key]

    st.markdown(
        '<div class="clean-page-header">'
        '<h1 class="clean-page-title">Model Performance</h1>'
        '<p class="clean-page-sub">Evaluation of the TF-IDF + Logistic Regression baseline and the Embedding + GRU deep learning model using the provided train, validation, and test splits.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="selected-model-banner">'
        f'<div>'
        f'<div class="selected-model-label">Selected Model (By Validation Macro F1)</div>'
        f'<div class="selected-model-name">{escape(selected_info["display_name"])}</div>'
        f'<p class="selected-model-reason">Scored {selected_info["validation"]["macro_f1"]*100:.2f}% validation macro F1 vs {other_info["validation"]["macro_f1"]*100:.2f}% for {escape(other_info["short_name"])}.</p>'
        f'</div>'
        f'<div class="selected-model-scores">'
        f'<div class="selected-score-box">'
        f'<div class="selected-score-val">{selected_info["test"]["accuracy"]*100:.1f}%</div>'
        f'<div class="selected-score-lbl">Test Accuracy</div>'
        f'</div>'
        f'<div class="selected-score-box">'
        f'<div class="selected-score-val">{selected_info["test"]["macro_f1"]*100:.1f}%</div>'
        f'<div class="selected-score-lbl">Test Macro F1</div>'
        f'</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    lr = metrics["models"]["logreg"]
    gru = metrics["models"]["gru"]
    st.markdown(
        '<div class="surface-card" style="margin-bottom:0.85rem;">'
        '<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.95rem;font-weight:700;color:#30243F;margin-bottom:0.65rem;">Validation and test comparison</div>'
        '<table class="clean-table">'
        '<thead><tr><th>Model</th><th>Type</th><th>Val Accuracy</th><th>Val Macro F1</th><th>Test Accuracy</th><th>Test Macro F1</th><th>Test Flagged (&lt;60%)</th></tr></thead>'
        '<tbody>'
        f'<tr><td style="font-weight:600;color:#30243F;">{escape(lr["display_name"])}</td><td>{escape(lr["type"])}</td>'
        f'<td>{lr["validation"]["accuracy"]*100:.2f}%</td><td>{lr["validation"]["macro_f1"]*100:.2f}%</td>'
        f'<td>{lr["test"]["accuracy"]*100:.2f}%</td><td>{lr["test"]["macro_f1"]*100:.2f}%</td>'
        f'<td>{lr["test"]["flagged_for_review"]} / {lr["test"]["total_samples"]}</td></tr>'
        f'<tr><td style="font-weight:600;color:#30243F;">{escape(gru["display_name"])}</td><td>{escape(gru["type"])}</td>'
        f'<td>{gru["validation"]["accuracy"]*100:.2f}%</td><td>{gru["validation"]["macro_f1"]*100:.2f}%</td>'
        f'<td>{gru["test"]["accuracy"]*100:.2f}%</td><td>{gru["test"]["macro_f1"]*100:.2f}%</td>'
        f'<td>{gru["test"]["flagged_for_review"]} / {gru["test"]["total_samples"]}</td></tr>'
        '</tbody></table>'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(
            make_model_comparison_chart(metrics, split_name="validation"),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            make_model_comparison_chart(metrics, split_name="test"),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.markdown(
        '<div class="section-heading" style="font-size:1.15rem;margin-top:0.5rem;">Confusion matrix and error analysis</div>',
        unsafe_allow_html=True,
    )
    cm_ctrl1, cm_ctrl2, _ = st.columns([1.3, 1.0, 2.0])
    with cm_ctrl1:
        cm_model_key = st.selectbox(
            "Model",
            options=["logreg", "gru"],
            index=0 if selected_key == "logreg" else 1,
            format_func=lambda k: metrics["models"][k]["display_name"] + (" (Selected)" if k == selected_key else ""),
            key="cm_model_select",
        )
    with cm_ctrl2:
        cm_split = st.selectbox("Split", options=["test", "validation"], index=0, key="cm_split_select")

    cm_data = metrics["models"][cm_model_key][cm_split]
    cm_left, cm_right = st.columns([1.05, 1.0], gap="medium")
    with cm_left:
        st.plotly_chart(
            make_confusion_matrix_chart(
                cm_data["confusion_matrix"],
                title=f"{metrics['models'][cm_model_key]['short_name']} — {cm_split.capitalize()} Set",
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
    with cm_right:
        report = cm_data["classification_report"]
        rep_rows = "".join(
            f'<tr><td style="font-weight:600;color:#30243F;">{escape(cat)}</td>'
            f'<td>{report[cat]["precision"]*100:.1f}%</td>'
            f'<td>{report[cat]["recall"]*100:.1f}%</td>'
            f'<td>{report[cat]["f1-score"]*100:.1f}%</td>'
            f'<td>{int(report[cat]["support"])}</td></tr>'
            for cat in CATEGORIES
        )
        conf_pairs = []
        cm_mat = cm_data["confusion_matrix"]
        for i, actual in enumerate(CATEGORIES):
            for j, pred in enumerate(CATEGORIES):
                if i != j and cm_mat[i][j] > 0:
                    conf_pairs.append(f"<strong>{actual}</strong> predicted as <strong>{pred}</strong> ({cm_mat[i][j]})")

        conf_summary = (
            "Confused pairs: " + "; ".join(conf_pairs) + "."
            if conf_pairs
            else "No misclassifications occurred on this split."
        )

        st.markdown(
            '<div class="surface-card">'
            '<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.95rem;font-weight:700;color:#30243F;margin-bottom:0.65rem;">Per-class report</div>'
            '<table class="clean-table">'
            '<thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>'
            f'<tbody>{rep_rows}</tbody></table>'
            f'<div class="info-callout" style="margin-top:0.85rem;">{conf_summary}</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    test_errors = metrics["models"][cm_model_key]["test_errors"]
    if test_errors:
        err_rows = "".join(
            f'<tr><td style="font-weight:600;">{escape(e["ticket_id"])}</td>'
            f'<td>{escape(e["message"])}</td>'
            f'<td>{escape(e["actual"])}</td>'
            f'<td>{escape(e["predicted"])}</td>'
            f'<td>{e["confidence"]*100:.1f}%</td></tr>'
            for e in test_errors
        )
        st.markdown(
            '<div class="surface-card" style="margin-top:0.65rem;">'
            f'<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.92rem;font-weight:700;color:#30243F;margin-bottom:0.55rem;">Misclassified test tickets ({escape(metrics["models"][cm_model_key]["short_name"])})</div>'
            '<table class="clean-table">'
            '<thead><tr><th>ID</th><th>Message</th><th>Actual</th><th>Predicted</th><th>Top Score</th></tr></thead>'
            f'<tbody>{err_rows}</tbody></table>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-heading" style="font-size:1.15rem;margin-top:0.9rem;">GRU training history</div>'
        '<p class="section-sub" style="margin-bottom:0.65rem;">Training and validation curves across 10 epochs for Embedding &rarr; GRU (32 units) &rarr; Dense (4, softmax) trained with sparse categorical cross-entropy.</p>',
        unsafe_allow_html=True,
    )
    h1, h2 = st.columns(2, gap="medium")
    with h1:
        st.plotly_chart(
            make_training_curve_chart(gru["history"], metric="loss"),
            width="stretch",
            config={"displayModeBar": False},
        )
    with h2:
        st.plotly_chart(
            make_training_curve_chart(gru["history"], metric="acc"),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.markdown(
        '<div class="info-callout" style="margin-top:0.5rem;">'
        '<strong>Model limitations and threshold note:</strong> Predictions scoring below 60% are flagged for manual review as an illustrative routing rule, not a calibrated measure of certainty. '
        'Because the training set contains only 160 short messages, TF-IDF + Logistic Regression generalizes more consistently than the randomly-initialized GRU network. '
        'User feedback saved in <code>data/user_feedback.csv</code> is logged for human review and does not retrain the model automatically.'
        '</div>',
        unsafe_allow_html=True,
    )


def render_about_page(assets: dict, metrics: dict) -> None:
    feedback_count = load_feedback_count()

    st.markdown(
        '<div class="clean-page-header">'
        '<h1 class="clean-page-title">About Campus Helpdesk</h1>'
        '<p class="clean-page-sub">Background, methodology, technologies used, and known limitations of this student support ticket classifier.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_text, col_img = st.columns([1.22, 0.92], gap="large")
    with col_text:
        with st.container(key="about_text_panel"):
            st.markdown(
                '<div class="section-heading" style="font-size:1.25rem;margin-top:0;">Project purpose</div>'
                '<p style="font-size:0.93rem;line-height:1.65;color:#30243F;">'
                'Universities receive student questions about technical glitches, attendance records, assessments, and class timetables every day. '
                'Reading and forwarding each message manually takes staff time and slows down responses. '
                'This portal demonstrates how a straightforward text classifier can suggest the right support team while keeping coordinators in charge of the final decision.'
                '</p>'
                '<div class="section-heading" style="font-size:1.12rem;margin-top:1.1rem;">Why TF-IDF + Logistic Regression was selected</div>'
                f'<p style="font-size:0.92rem;line-height:1.65;color:#30243F;">'
                f'Both a TF-IDF + Logistic Regression baseline and an Embedding &rarr; GRU (32 units) &rarr; Dense(4, softmax) model were trained on the 160 training messages and compared on the 32-message validation split. '
                f'Logistic Regression achieved higher validation macro F1 ({metrics["models"]["logreg"]["validation"]["macro_f1"]*100:.2f}% vs {metrics["models"]["gru"]["validation"]["macro_f1"]*100:.2f}%), so it was selected as the default model. '
                f'On small text datasets, word-frequency models often generalize more reliably than neural networks trained from scratch.'
                '</p>'
                '<div class="section-heading" style="font-size:1.12rem;margin-top:1.1rem;">Support team directory</div>',
                unsafe_allow_html=True,
            )

            dir_rows = "".join(
                f'<tr><td style="font-weight:600;color:#30243F;">{escape(cat)}</td>'
                f'<td style="color:#5B21B6;">{escape(TEAM_MAPPING[cat])}</td>'
                f'<td style="color:#675878;">{escape(CATEGORY_DESCRIPTIONS[cat])}</td></tr>'
                for cat in CATEGORIES
            )
            st.markdown(
                '<table class="clean-table">'
                '<thead><tr><th>Category</th><th>Suggested Team</th><th>Typical Queries</th></tr></thead>'
                f'<tbody>{dir_rows}</tbody></table>',
                unsafe_allow_html=True,
            )

    with col_img:
        st.markdown(
            f'<div class="about-photo-frame">'
            f'<img src="{assets["white_library"]}" alt="Bright modern white university library">'
            f'<div class="about-photo-caption">Modern university library &mdash; bright, distraction-free study environment.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="surface-card" style="margin-top:0.9rem;">'
            '<div style="font-family:DM Sans,Inter,sans-serif;font-size:0.95rem;font-weight:700;color:#30243F;margin-bottom:0.5rem;">Technologies used</div>'
            '<ul style="margin:0;padding-left:1.15rem;font-size:0.89rem;line-height:1.7;color:#30243F;">'
            '<li><strong>Interface:</strong> Streamlit with custom HTML and CSS</li>'
            '<li><strong>Data handling:</strong> Python, pandas, NumPy</li>'
            '<li><strong>ML baseline:</strong> scikit-learn (TF-IDF + Logistic Regression)</li>'
            '<li><strong>Deep learning:</strong> Embedding &rarr; GRU (32 units) &rarr; Dense(4, softmax) implemented with NumPy BPTT and Adam</li>'
            '<li><strong>Charts:</strong> Plotly styled in soft purple and white</li>'
            f'<li><strong>Feedback log:</strong> Local CSV (<code>data/user_feedback.csv</code>, {feedback_count} recorded)</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="surface-card" style="margin-top:1rem;">'
        '<div style="font-family:DM Sans,Inter,sans-serif;font-size:1.05rem;font-weight:700;color:#30243F;margin-bottom:0.45rem;">Limitations to keep in mind</div>'
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1.25rem;font-size:0.88rem;line-height:1.6;color:#30243F;">'
        '<div><strong>Small fictional dataset:</strong> Only 240 balanced, synthetic messages are included. Real student emails are longer, noisier, and contain typos or mixed topics.</div>'
        '<div><strong>Single-label routing:</strong> A message covering two issues (such as a laptop failure during a quiz) can only receive one category, which is why the 60% manual review flag is helpful.</div>'
        '<div><strong>Prototype only:</strong> This application does not connect to a university email server, database, or live ticketing system. Feedback is never used to retrain automatically.</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="margin-top:1.35rem;">'
        '<div class="eyebrow">Campus Spaces</div>'
        '<div class="section-heading" style="margin-top:0;">Designed around everyday university life</div>'
        '</div>'
        '<div class="campus-gallery-grid">'
        '<div class="gallery-card">'
        f'<img src="{assets["campus_library"]}" alt="Students studying in a sunlit wooden-beam library">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">Reading &amp; Study Hall</div>'
        '<p class="gallery-card-desc">Students checking assignment deadlines, feedback, and lab schedules.</p>'
        '</div></div>'
        '<div class="gallery-card">'
        f'<img src="{assets["services"]}" alt="University student services helpdesk counter">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">Student Services Desk</div>'
        '<p class="gallery-card-desc">Human coordinators remain the final decision-makers for every routed ticket.</p>'
        '</div></div>'
        '<div class="gallery-card">'
        f'<img src="{assets["jacaranda"]}" alt="University courtyard with blooming purple jacaranda tree">'
        '<div class="gallery-card-body">'
        '<div class="gallery-card-title">University Courtyard</div>'
        '<p class="gallery-card-desc">A calm, welcoming campus portal built with light lavender and white surfaces.</p>'
        '</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    assets = load_assets()
    st.markdown(f"<style>{assets['css']}</style>", unsafe_allow_html=True)

    df = load_dataset()
    metrics = load_metrics()
    models = load_models()

    render_navbar()

    page = st.session_state["active_page"]
    if page == "Home":
        render_home_page(assets, metrics)
    elif page == "Analyze Ticket":
        render_analyze_page(assets, metrics, models)
    elif page == "Bulk Prediction":
        render_bulk_page(assets, metrics, models)
    elif page == "Dataset Overview":
        render_dataset_page(df, metrics)
    elif page == "Model Performance":
        render_performance_page(metrics)
    elif page == "About":
        render_about_page(assets, metrics)

    render_footer(metrics)


if __name__ == "__main__":
    main()
