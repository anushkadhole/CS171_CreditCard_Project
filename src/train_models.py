"""Train, evaluate, and save all project models.
import argparse



Run from the project root:
    python src/train_models.py --data data/cleaned_credit_default.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from models import build_models
from preprocessing import load_cleaned_data

# compare_models.py is the main script for training and evaluating models. 
# It loads the cleaned data, splits it into training, validation, and test sets, trains each model, 
# evaluates them on the test set, and saves the results to CSV files. It also saves the trained models to disk.

# choose the best threshold for binary classification based on F1 score on the validation set
def choose_threshold(y_true, probabilities):
    thresholds = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])

# evaluate the model on the test set using the chosen threshold and return a dictionary of metrics
def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }

# save the coefficients of the logistic regression model to a CSV file, including odds ratios and absolute values
def save_logistic_coefficients(model, output_dir):
    preprocessor = model.named_steps["preprocess"]
    fitted_model = model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = fitted_model.coef_[0]
    table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients),
    })
    table["absolute_coefficient"] = table["coefficient"].abs()
    table.sort_values("absolute_coefficient", ascending=False).to_csv(
output_dir / "logistic_regression_coefficients.csv", index=False
    )

# main function to load data, train models, evaluate them, and save results
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to cleaned CSV")
    args = parser.parse_args()

    X, y = load_cleaned_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    model_dir = Path("models")
    result_dir = Path("results")
    model_dir.mkdir(exist_ok=True)
    result_dir.mkdir(exist_ok=True)

    models = build_models(X_fit)
    rows = []
    predictions = pd.DataFrame({"actual_default": y_test.to_numpy()})

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_fit, y_fit)
        joblib.dump(model, model_dir / f"{name}.joblib")

        validation_probabilities = model.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val, validation_probabilities)
        test_probabilities = model.predict_proba(X_test)[:, 1]
        predictions[f"{name}_probability"] = test_probabilities
        rows.append({"model": name, **evaluate(y_test, test_probabilities, threshold)})

        permutation = permutation_importance(
            model, X_test, y_test, scoring="roc_auc", n_repeats=5,
            random_state=42, n_jobs=-1
        )
        importance = pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": permutation.importances_mean,
        }).sort_values("importance_mean", ascending=False)
        importance.to_csv(result_dir / f"{name}_permutation_importance.csv", index=False)

        if name == "logistic_regression":
            save_logistic_coefficients(model, result_dir)

    pd.DataFrame(rows).set_index("model").to_csv(result_dir / "model_comparison.csv")
    predictions.to_csv(result_dir / "test_predictions.csv", index=False)

    print("\nModel comparison:")
    print(pd.DataFrame(rows).set_index("model").round(4).to_string())
    print(f"\nSaved trained models to: {model_dir.resolve()}")
    print(f"Saved evaluation results to: {result_dir.resolve()}")

# run the main function if this script is executed directly
if __name__ == "__main__":
    main()
