from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="binary", zero_division=0),
        "recall": recall_score(y_test, predictions, average="binary", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="binary", zero_division=0),
        "roc_auc": float("nan"),
    }

    # ROC-AUC requires binary labels and a score/probability for the positive class.
    try:
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
        else:
            scores = None
        if scores is not None and len(set(y_test)) == 2:
            results["roc_auc"] = roc_auc_score(y_test, scores)
    except (ValueError, IndexError):
        pass

    return results, predictions


def save_evaluation_plots(model, X_test, y_test, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
        ax.set_title("ROC Curve")
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=160)
        plt.close(fig)
    except (ValueError, AttributeError):
        pass
