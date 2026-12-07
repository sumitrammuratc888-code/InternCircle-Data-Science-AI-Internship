"""
Project 1: Exploratory Data Analysis (EDA) on the Titanic Dataset
-----------------------------------------------------------------
This script loads the Titanic dataset from Seaborn, performs data inspection
and cleaning, and explicitly answers three key questions:
1. Did women survive more than men?
2. Did ticket class matter?
3. Was age related to survival?
"""

import io
import pandas as pd
import seaborn as sns


def load_and_inspect_data() -> pd.DataFrame:
    """Load the Titanic dataset and print basic structure and summary statistics."""
    df = sns.load_dataset("titanic")
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    buffer = io.StringIO()
    df.info(buf=buffer)
    print("--- DataFrame Info ---")
    print(buffer.getvalue())

    print("--- Summary Statistics (Numerical) ---")
    print(df.describe().round(2))
    print("\n--- Summary Statistics (Categorical) ---")
    print(df.describe(include=["object", "category", "bool"]))

    print("\n--- Missing Values Per Column ---")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values and return a copy of the cleaned DataFrame."""
    cleaned = df.copy()

    # Drop 'deck' because >77% of values are missing
    if "deck" in cleaned.columns:
        cleaned = cleaned.drop(columns=["deck"])

    # Fill missing 'age' with median age grouped by sex and pclass for accuracy
    cleaned["age"] = cleaned["age"].fillna(
        cleaned.groupby(["sex", "pclass"])["age"].transform("median")
    )

    # Fill missing 'embarked' and 'embark_town' with their mode
    for col in ["embarked", "embark_town"]:
        if col in cleaned.columns and cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])

    print("\n" + "=" * 60)
    print("2. DATA CLEANING SUMMARY")
    print("=" * 60)
    print("Remaining missing values:", int(cleaned.isnull().sum().sum()))
    return cleaned


def answer_key_questions(df: pd.DataFrame) -> None:
    """Answer the three core EDA questions using summary statistics."""
    print("\n" + "=" * 60)
    print("3. ANSWERING KEY QUESTIONS")
    print("=" * 60)

    # Question 1: Did women survive more than men?
    print("\n[Q1] Did women survive more than men?")
    gender_survival = df.groupby("sex")["survived"].agg(["count", "sum", "mean"])
    gender_survival["survival_rate_%"] = (gender_survival["mean"] * 100).round(2)
    print(gender_survival[["count", "sum", "survival_rate_%"]])

    # Question 2: Did ticket class matter?
    print("\n[Q2] Did ticket class matter?")
    class_survival = df.groupby("pclass")["survived"].agg(["count", "sum", "mean"])
    class_survival["survival_rate_%"] = (class_survival["mean"] * 100).round(2)
    print(class_survival[["count", "sum", "survival_rate_%"]])

    # Question 3: Was age related to survival?
    print("\n[Q3] Was age related to survival?")
    age_stats = df.groupby("survived")["age"].agg(["count", "mean", "median", "std"]).round(2)
    age_stats.index = ["Did Not Survive (0)", "Survived (1)"]
    print(age_stats)

    age_bins = pd.cut(
        df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child (0-12)", "Teen (13-18)", "Young Adult (19-35)", "Adult (36-60)", "Senior (60+)"],
    )
    age_group_survival = df.groupby(age_bins, observed=False)["survived"].agg(["count", "mean"])
    age_group_survival["survival_rate_%"] = (age_group_survival["mean"] * 100).round(2)
    print("\nSurvival by Age Group:")
    print(age_group_survival[["count", "survival_rate_%"]])


def main() -> None:
    raw_df = load_and_inspect_data()
    cleaned_df = clean_data(raw_df)
    answer_key_questions(cleaned_df)


if __name__ == "__main__":
    main()
