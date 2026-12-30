"""Shared text preprocessing, category mappings, and prediction helpers."""

import re

# Fixed class ordering used consistently during training and inference.
CATEGORIES = ["Assessment", "Attendance", "Schedule", "Technical"]
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(CATEGORIES)}
INDEX_TO_LABEL = {idx: label for idx, label in enumerate(CATEGORIES)}

# Support team mapping from the assignment specification.
TEAM_MAPPING = {
    "Technical": "IT Support",
    "Attendance": "Attendance Coordinator",
    "Assessment": "Assessment Team",
    "Schedule": "Academic Coordinator",
}

CATEGORY_DESCRIPTIONS = {
    "Technical": "Portal logins, lab computers, Python environments, Wi-Fi, video playback, and upload errors.",
    "Attendance": "Leave applications, marked absences, late entries, session records, and attendance policy.",
    "Assessment": "Assignment deadlines, quiz scores, grading feedback, resubmissions, and test clarifications.",
    "Schedule": "Class timings, timetables, venue details, online/offline modes, and rescheduled sessions.",
}

# Example threshold suggested in the assignment brief for flagging uncertain tickets.
MANUAL_REVIEW_THRESHOLD = 0.60
MAX_SEQUENCE_LENGTH = 40


def clean_text(text: str) -> str:
    """Lowercase text, keep apostrophes/hyphens inside words, and normalize spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Keep letters, numbers, spaces, apostrophes, and hyphens for tokens like "wi-fi" or "tomorrow's"
    text = re.sub(r"[^a-z0-9'\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Split cleaned text into simple whitespace tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split()


def get_suggested_team(category: str, confidence: float, threshold: float = MANUAL_REVIEW_THRESHOLD) -> tuple[str, bool]:
    """Return the suggested destination team and whether manual review is required."""
    needs_review = confidence < threshold
    if needs_review:
        return "Manual review", True
    return TEAM_MAPPING.get(category, "Academic Coordinator"), False
