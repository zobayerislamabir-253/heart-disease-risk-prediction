import argparse
import joblib
import pandas as pd

from src.config import DATA_PATH, ARTIFACTS_DIR, RANDOM_STATE
from src.data_utils import load_dataset, split_dataset
from src.modeling import get_models, make_pipeline
from src.evaluation import evaluate_model, save_evaluation_plots


def main():
    parser = argparse.ArgumentParser(description="Train and compare heart-risk classifiers.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to heart CSV file.")
    parser.add_argument("--target", default=None, help="Target column (default: auto-detect).")
    args = parser.parse_args()

    X, y, target_name = load_dataset(args.data, args.target)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print(f"Dataset shape: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Target column: {target_name}")
    print("Class distribution:")
    print(y.value_counts(dropna=False).to_string())

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    trained_models = {}

    for model_name, estimator in get_models().items():
        print(f"\nTraining {model_name}...")
        pipeline = make_pipeline(X_train, estimator)
        try:
            pipeline.fit(X_train, y_train)
            metrics, _ = evaluate_model(pipeline, X_test, y_test)
            rows.append({"model": model_name, **metrics})
            trained_models[model_name] = pipeline
            print("  " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        except Exception as exc:
            print(f"  Skipped {model_name}: {exc}")

    if not rows:
        raise RuntimeError("No models could be trained. Check your dataset and target labels.")

    results = pd.DataFrame(rows)
    sort_metric = "roc_auc" if results["roc_auc"].notna().any() else "f1_score"
    results = results.sort_values(sort_metric, ascending=False, na_position="last")
    results.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)

    best_name = results.iloc[0]["model"]
    best_model = trained_models[best_name]
    joblib.dump(
        {
            "model": best_model,
            "feature_columns": X.columns.tolist(),
            "target_column": target_name,
            "best_model_name": best_name,
            "class_labels": list(best_model.classes_),
        },
        ARTIFACTS_DIR / "best_model.joblib",
    )
    save_evaluation_plots(best_model, X_test, y_test, ARTIFACTS_DIR)

    print("\nModel comparison:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model: {best_name} (selected by {sort_metric})")
    print(f"Saved model and evaluation outputs to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
