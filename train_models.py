"""Train and evaluate the ML baseline and GRU deep learning classifiers.

Usage:
    python train_models.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

from gru_classifier import NumpyGRUClassifier, build_vocabulary
from text_utils import (
    CATEGORIES,
    LABEL_TO_INDEX,
    MANUAL_REVIEW_THRESHOLD,
    MAX_SEQUENCE_LENGTH,
    TEAM_MAPPING,
    clean_text,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Student_Helpdesk_Tickets.csv"
MODELS_DIR = BASE_DIR / "models"


def summarize_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute accuracy, macro F1, per-class report, confusion matrix, and review counts."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CATEGORIES))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )
    max_probs = np.max(y_proba, axis=1)
    flagged = int(np.sum(max_probs < MANUAL_REVIEW_THRESHOLD))

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "flagged_for_review": flagged,
        "total_samples": int(len(y_true)),
    }


def find_confusions(cm: list[list[int]]) -> list[dict]:
    """Extract off-diagonal confusion pairs from a confusion matrix."""
    pairs = []
    for i, actual in enumerate(CATEGORIES):
        for j, predicted in enumerate(CATEGORIES):
            count = cm[i][j]
            if i != j and count > 0:
                pairs.append(
                    {
                        "actual": actual,
                        "predicted": predicted,
                        "count": int(count),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # 1. Data preparation checks
    missing_values = {col: int(val) for col, val in df.isna().sum().items()}
    duplicate_messages = int(df["message"].duplicated().sum())
    category_counts = {k: int(v) for k, v in df["category"].value_counts().sort_index().items()}
    split_counts = {k: int(v) for k, v in df["split"].value_counts().items()}

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    train_texts = [clean_text(m) for m in train_df["message"]]
    val_texts = [clean_text(m) for m in val_df["message"]]
    test_texts = [clean_text(m) for m in test_df["message"]]

    y_train = np.array([LABEL_TO_INDEX[c] for c in train_df["category"]], dtype=np.int32)
    y_val = np.array([LABEL_TO_INDEX[c] for c in val_df["category"]], dtype=np.int32)
    y_test = np.array([LABEL_TO_INDEX[c] for c in test_df["category"]], dtype=np.int32)

    print(f"Dataset loaded: {len(df)} tickets | missing={sum(missing_values.values())} | duplicates={duplicate_messages}")
    print(f"Splits: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")

    # 2. ML Baseline: TF-IDF + Logistic Regression (fit on training split only)
    baseline_model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=8.0, random_state=42)),
        ]
    )
    baseline_model.fit(train_texts, y_train)

    lr_val_proba = baseline_model.predict_proba(val_texts)
    lr_val_pred = np.argmax(lr_val_proba, axis=1)
    lr_val_metrics = summarize_predictions(y_val, lr_val_pred, lr_val_proba)

    lr_test_proba = baseline_model.predict_proba(test_texts)
    lr_test_pred = np.argmax(lr_test_proba, axis=1)
    lr_test_metrics = summarize_predictions(y_test, lr_test_pred, lr_test_proba)

    joblib.dump(baseline_model, MODELS_DIR / "tfidf_logreg.joblib")
    print(
        f"[TF-IDF + Logistic Regression] Val Acc={lr_val_metrics['accuracy']:.4f}, "
        f"Val Macro F1={lr_val_metrics['macro_f1']:.4f} | "
        f"Test Acc={lr_test_metrics['accuracy']:.4f}, Test Macro F1={lr_test_metrics['macro_f1']:.4f}"
    )

    # 3. Deep Learning Model: Embedding -> GRU (32 units) -> Dense(4, softmax)
    vocab = build_vocabulary(train_texts)
    gru_model = NumpyGRUClassifier(
        vocab_size=len(vocab),
        embed_dim=32,
        hidden_dim=32,
        num_classes=len(CATEGORIES),
        max_len=MAX_SEQUENCE_LENGTH,
        seed=42,
    )
    gru_model.vocab = vocab

    history = gru_model.fit(
        train_texts=train_texts,
        y_train=y_train,
        val_texts=val_texts,
        y_val=y_val,
        epochs=10,
        batch_size=16,
        lr=0.005,
        seed=42,
    )

    gru_val_proba = gru_model.predict_proba(val_texts)
    gru_val_pred = np.argmax(gru_val_proba, axis=1)
    gru_val_metrics = summarize_predictions(y_val, gru_val_pred, gru_val_proba)

    gru_test_proba = gru_model.predict_proba(test_texts)
    gru_test_pred = np.argmax(gru_test_proba, axis=1)
    gru_test_metrics = summarize_predictions(y_test, gru_test_pred, gru_test_proba)

    gru_model.save(str(MODELS_DIR / "gru_model.npz"))
    print(
        f"[Embedding + GRU (32 units)]  Val Acc={gru_val_metrics['accuracy']:.4f}, "
        f"Val Macro F1={gru_val_metrics['macro_f1']:.4f} | "
        f"Test Acc={gru_test_metrics['accuracy']:.4f}, Test Macro F1={gru_test_metrics['macro_f1']:.4f}"
    )

    # 4. Select the better model by validation macro F1 (tie-break by validation accuracy)
    lr_key = (lr_val_metrics["macro_f1"], lr_val_metrics["accuracy"])
    gru_key = (gru_val_metrics["macro_f1"], gru_val_metrics["accuracy"])

    if gru_key > lr_key:
        selected_model_key = "gru"
        selected_model_name = "Embedding + GRU (32 units)"
        selected_confusions = find_confusions(gru_test_metrics["confusion_matrix"])
    else:
        selected_model_key = "logreg"
        selected_model_name = "TF-IDF + Logistic Regression"
        selected_confusions = find_confusions(lr_test_metrics["confusion_matrix"])

    print(f"Selected model (by validation macro F1): {selected_model_name}")

    # Collect misclassified test tickets for transparency on Model Performance page
    def build_test_errors(y_pred: np.ndarray, y_proba: np.ndarray) -> list[dict]:
        errors = []
        for idx in range(len(test_df)):
            if int(y_pred[idx]) != int(y_test[idx]):
                errors.append(
                    {
                        "ticket_id": str(test_df.loc[idx, "ticket_id"]),
                        "message": str(test_df.loc[idx, "message"]),
                        "actual": CATEGORIES[int(y_test[idx])],
                        "predicted": CATEGORIES[int(y_pred[idx])],
                        "confidence": round(float(np.max(y_proba[idx])), 4),
                    }
                )
        return errors

    payload = {
        "categories": CATEGORIES,
        "team_mapping": TEAM_MAPPING,
        "manual_review_threshold": MANUAL_REVIEW_THRESHOLD,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "vocab_size": len(vocab),
        "dataset_summary": {
            "total_tickets": int(len(df)),
            "missing_values": missing_values,
            "duplicate_messages": duplicate_messages,
            "category_counts": category_counts,
            "split_counts": split_counts,
        },
        "selected_model_key": selected_model_key,
        "selected_model_name": selected_model_name,
        "selected_test_confusions": selected_confusions,
        "models": {
            "logreg": {
                "display_name": "TF-IDF + Logistic Regression",
                "short_name": "Logistic Regression",
                "type": "Classical ML Baseline",
                "validation": lr_val_metrics,
                "test": lr_test_metrics,
                "test_errors": build_test_errors(lr_test_pred, lr_test_proba),
            },
            "gru": {
                "display_name": "Embedding + GRU (32 units)",
                "short_name": "GRU (32 units)",
                "type": "Deep Learning (NumPy BPTT)",
                "validation": gru_val_metrics,
                "test": gru_test_metrics,
                "history": history,
                "epochs": len(history["epoch"]),
                "test_errors": build_test_errors(gru_test_pred, gru_test_proba),
            },
        },
    }

    metrics_path = MODELS_DIR / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved evaluation metrics to {metrics_path}")


if __name__ == "__main__":
    main()
