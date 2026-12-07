"""
Project 2: Data Visualization with Matplotlib & Seaborn
-------------------------------------------------------
Loads the Seaborn 'tips' dataset and generates publication-quality charts:
1. Histograms (Total Bill & Tip distributions)
2. Box Plots (Total Bill by Day and Smoker status)
3. Heatmap (Average Tip by Day and Meal Time)
4. Correlation Matrix (Numerical features)

All charts are saved as high-resolution PNGs in the `charts/` subfolder.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def setup_charts_dir() -> Path:
    """Create and return the output directory for saved PNG charts."""
    charts_dir = Path(__file__).resolve().parent / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    return charts_dir


def generate_charts() -> None:
    """Load the tips dataset and export all 4 publication-quality charts."""
    sns.set_theme(style="whitegrid", context="talk")
    tips = sns.load_dataset("tips")
    charts_dir = setup_charts_dir()

    # 1. Histograms: Total Bill & Tip Distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.histplot(tips["total_bill"], bins=20, kde=True, color="#2b7bba", ax=axes[0])
    axes[0].set_title("Distribution of Total Bill ($)")
    axes[0].set_xlabel("Total Bill ($)")
    axes[0].set_ylabel("Frequency")

    sns.histplot(tips["tip"], bins=20, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].set_title("Distribution of Tip Amount ($)")
    axes[1].set_xlabel("Tip ($)")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(charts_dir / "01_histograms_bill_and_tip.png", dpi=300)
    plt.close()

    # 2. Box Plot: Total Bill by Day and Smoker Status
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=tips, x="day", y="total_bill", hue="smoker", palette="Set2")
    plt.title("Total Bill Distribution by Day and Smoker Status")
    plt.xlabel("Day of the Week")
    plt.ylabel("Total Bill ($)")
    plt.legend(title="Smoker")
    plt.tight_layout()
    plt.savefig(charts_dir / "02_boxplot_bill_by_day_smoker.png", dpi=300)
    plt.close()

    # 3. Heatmap: Average Tip by Day and Meal Time
    pivot_tip = tips.pivot_table(index="day", columns="time", values="tip", aggfunc="mean", observed=False)
    plt.figure(figsize=(8, 5.5))
    sns.heatmap(pivot_tip, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5)
    plt.title("Average Tip ($) by Day and Meal Time")
    plt.xlabel("Meal Time")
    plt.ylabel("Day of the Week")
    plt.tight_layout()
    plt.savefig(charts_dir / "03_heatmap_avg_tip_day_time.png", dpi=300)
    plt.close()

    # 4. Correlation Matrix: Numerical Features
    corr = tips.select_dtypes(include="number").corr()
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, linewidths=0.5)
    plt.title("Correlation Matrix of Numerical Features")
    plt.tight_layout()
    plt.savefig(charts_dir / "04_correlation_matrix.png", dpi=300)
    plt.close()

    print(f"All 4 high-resolution charts saved to: {charts_dir}")


if __name__ == "__main__":
    generate_charts()
