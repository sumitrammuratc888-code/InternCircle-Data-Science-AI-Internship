"""
Project 4: First Machine Learning Classifier (Decision Tree on Titanic)
------------------------------------------------------------------------
Trains a Scikit-Learn DecisionTreeClassifier pipeline on the Titanic dataset,
evaluates Accuracy, Precision, Recall, F1-Score, and Confusion Matrix (saved as
a heatmap PNG), and exports the trained pipeline as `model.pkl` using joblib.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET_COLUMN = "survived"


def build_pipeline() -> Pipeline:
    """Create a preprocessing + DecisionTreeClassifier pipeline."""
    numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical_features = ["sex", "embarked"]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]
    )


def train_and_evaluate(save_artifacts: bool = True) -> Pipeline:
    """Load Titanic data, train model, print metrics, and save model.pkl."""
    df = sns.load_dataset("titanic")
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 55)
    print("DECISION TREE CLASSIFIER - EVALUATION METRICS")
    print("=" * 55)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    if save_artifacts:
        out_dir = Path(__file__).resolve().parent
        model_path = out_dir / "model.pkl"
        joblib.dump(model, model_path)
        print(f"Saved trained model -> {model_path}")

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Did Not Survive", "Survived"],
            yticklabels=["Did Not Survive", "Survived"],
        )
        plt.title("Confusion Matrix - Decision Tree Classifier")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        cm_path = out_dir / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=300)
        plt.close()
        print(f"Saved confusion matrix heatmap -> {cm_path}")

    return model


if __name__ == "__main__":
    train_and_evaluate(save_artifacts=True)
