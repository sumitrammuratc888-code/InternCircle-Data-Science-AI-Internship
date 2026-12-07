"""
Project 5: Streamlit Interactive ML Web App
-------------------------------------------
Loads the trained Decision Tree model from Project 4 (`../04_ML_Classifier/model.pkl`),
or trains it automatically if the file is missing (e.g., on standalone cloud deploy).
Provides an interactive UI to predict Titanic passenger survival probabilities.
"""

from pathlib import Path
import joblib
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "04_ML_Classifier" / "model.pkl"


def train_fallback_model() -> Pipeline:
    """Train the Decision Tree pipeline if model.pkl is not found."""
    df = sns.load_dataset("titanic")
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X = df[features].copy()
    y = df["survived"].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), ["pclass", "age", "sibsp", "parch", "fare"]),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["sex", "embarked"],
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


@st.cache_resource
def load_model() -> tuple[Pipeline, str]:
    """Load model.pkl from Project 4, or train a fallback model if missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), f"Loaded pre-trained model from `{MODEL_PATH.name}`"
    return train_fallback_model(), "Pre-trained `model.pkl` not found — trained fallback model automatically."


def main() -> None:
    st.title("🚢 Titanic Survival Prediction App")
    st.markdown(
        "Enter passenger details below to predict survival using the **Decision Tree Classifier** built in Project 4."
    )

    model, status_msg = load_model()
    st.caption(status_msg)

    st.divider()
    st.subheader("Passenger Details")

    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Passenger Class (Pclass)", options=[1, 2, 3], index=0)
        sex = st.selectbox("Sex", options=["female", "male"], index=0)
        age = st.slider("Age (years)", min_value=1, max_value=80, value=28)
        embarked = st.selectbox(
            "Port of Embarkation",
            options=["S", "C", "Q"],
            format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
        )

    with col2:
        sibsp = st.slider("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=8, value=0)
        parch = st.slider("Parents / Children Aboard (Parch)", min_value=0, max_value=6, value=0)
        fare = st.slider("Ticket Fare ($)", min_value=0.0, max_value=512.0, value=32.0, step=1.0)

    input_df = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": sex,
                "age": float(age),
                "sibsp": sibsp,
                "parch": parch,
                "fare": float(fare),
                "embarked": embarked,
            }
        ]
    )

    st.divider()
    if st.button("Predict Survival", type="primary", use_container_width=True):
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        survival_prob = float(probabilities[1]) * 100
        non_survival_prob = float(probabilities[0]) * 100

        if prediction == 1:
            st.success(f"### Prediction: **Survived** (Probability: {survival_prob:.1f}%)")
        else:
            st.error(f"### Prediction: **Did Not Survive** (Survival Probability: {survival_prob:.1f}%)")

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Survival Probability", f"{survival_prob:.1f}%")
        metric_col2.metric("Non-Survival Probability", f"{non_survival_prob:.1f}%")
        st.progress(survival_prob / 100.0)


if __name__ == "__main__":
    main()
