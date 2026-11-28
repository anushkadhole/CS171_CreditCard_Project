"""Definitions of the models used in the project."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from preprocessing import make_preprocessor

# 3 models: logistic regression, random forest, and neural network. Each model is wrapped in a pipeline that includes preprocessing.
# will be used in compare_models.py to compare the performance of the models on the cleaned data.
# main focus is random forest, and check accuracy, precision, recall, f1 score, and AUC. Also check feature importance for random forest and logistic regression.
def build_models(X):
    """Return all models with preprocessing included in each pipeline."""
    return {
        "logistic_regression": Pipeline([
            ("preprocess", make_preprocessor(X)),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "random_forest": Pipeline([
            ("preprocess", make_preprocessor(X)),
            ("model", RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "neural_network": Pipeline([
            ("preprocess", make_preprocessor(X)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.0005,
                early_stopping=True,
                validation_fraction=0.15,
                max_iter=300,
                random_state=42,
            )),
        ]),
    }
