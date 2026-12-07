# Data Science & AI Internship Portfolio

A complete, end-to-end portfolio repository showcasing five foundational Data Science, Analytics, Machine Learning, and Deployment projects built in Python.

## Repository Structure

```text
Data-Science-AI-Internship/
├── README.md
├── requirements.txt
├── 01_EDA_Titanic/
│   ├── titanic_eda.ipynb
│   └── titanic_eda.py
├── 02_Data_Visualization_Tips/
│   ├── data_visualization.ipynb
│   ├── visualizations.py
│   └── charts/
├── 03_Sales_Trend_Analysis/
│   ├── generate_sales_data.py
│   ├── ecommerce_sales.csv
│   ├── sales_analysis.ipynb
│   └── One_Page_Business_Brief.md
├── 04_ML_Classifier/
│   ├── ml_classifier.ipynb
│   ├── train_model.py
│   ├── model.pkl
│   └── confusion_matrix.png
└── 05_Streamlit_ML_WebApp/
    ├── app.py
    └── requirements.txt
```

## Projects Overview

1. **Project 1: Exploratory Data Analysis (EDA) on Titanic (`01_EDA_Titanic/`)**
   - Investigates survival patterns on the Titanic dataset (`seaborn.load_dataset('titanic')`).
   - Explicitly answers key questions on survival by gender, passenger class, and age with summary statistics and data cleaning.
2. **Project 2: Data Visualization with Matplotlib & Seaborn (`02_Data_Visualization_Tips/`)**
   - Produces publication-quality charts (histograms, box plots, heatmaps, and correlation matrix) using the `tips` dataset.
   - Exports high-resolution PNG charts into `02_Data_Visualization_Tips/charts/`.
3. **Project 3: E-Commerce Sales Trend Analysis (`03_Sales_Trend_Analysis/`)**
   - Generates a synthetic, realistic e-commerce dataset (`ecommerce_sales.csv`).
   - Performs segment, monthly revenue, and category analysis using Pandas `groupby` and `pivot_table`.
   - Includes a structured executive summary in `One_Page_Business_Brief.md`.
4. **Project 4: First Machine Learning Classifier (`04_ML_Classifier/`)**
   - Trains and evaluates a Scikit-Learn `DecisionTreeClassifier` on the Titanic dataset.
   - Reports Accuracy, Precision, Recall, F1-Score, and plots a Confusion Matrix heatmap.
   - Saves the trained pipeline/model as `model.pkl` with `joblib`.
5. **Project 5: Streamlit Interactive ML Web App (`05_Streamlit_ML_WebApp/`)**
   - Interactive web application that loads `model.pkl` from Project 4 (with an automatic training fallback if missing).
   - Provides sliders, dropdowns, and real-time survival predictions with probabilities.
   - Includes a standalone `requirements.txt` for one-click deployment to Streamlit Community Cloud.

## Setup Instructions

1. **Clone or open the repository** in your terminal:
   ```bash
   cd Data-Science-AI-Internship
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run Each Project

- **Project 1 (Titanic EDA):**
  ```bash
  python 01_EDA_Titanic/titanic_eda.py
  # Or open the notebook:
  jupyter notebook 01_EDA_Titanic/titanic_eda.ipynb
  ```
- **Project 2 (Data Visualization):**
  ```bash
  python 02_Data_Visualization_Tips/visualizations.py
  # Or open the notebook:
  jupyter notebook 02_Data_Visualization_Tips/data_visualization.ipynb
  ```
- **Project 3 (Sales Trend Analysis):**
  ```bash
  python 03_Sales_Trend_Analysis/generate_sales_data.py
  jupyter notebook 03_Sales_Trend_Analysis/sales_analysis.ipynb
  ```
- **Project 4 (ML Classifier):**
  ```bash
  python 04_ML_Classifier/train_model.py
  # Or open the notebook:
  jupyter notebook 04_ML_Classifier/ml_classifier.ipynb
  ```
- **Project 5 (Streamlit Web App):**
  ```bash
  streamlit run 05_Streamlit_ML_WebApp/app.py
  ```
