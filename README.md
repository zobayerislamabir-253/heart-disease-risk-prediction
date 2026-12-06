# Heart Disease Risk Prediction System

A reconstructed machine-learning project for estimating **10-year coronary heart disease (CHD) risk** from a tabular CSV dataset. It includes data inspection, preprocessing, seven model comparisons, evaluation plots, a saved best-performing pipeline, and a Streamlit demo.

## Dataset

Place your dataset at `data/heart.csv`. The default configuration expects the Framingham-style target column `TenYearCHD` and commonly used columns such as `age`, `male`, `currentSmoker`, `totChol`, `sysBP`, `BMI`, `heartRate`, and `glucose`.

The code automatically detects `TenYearCHD` or `target` as the label. If your target has another name, pass it with `--target` during training or change `TARGET_COLUMN` in `src/config.py`.

**Important:** This dataset is for educational demonstration, not clinical diagnosis. The model's output is a statistical estimate and must not be used to make medical decisions.

## Project structure

```text
heart_disease_prediction_system/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── heart.csv                 # Add your own dataset; do not upload private data
├── artifacts/                    # Generated model and evaluation files
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_utils.py
    ├── modeling.py
    └── evaluation.py
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Copy your dataset to `data/heart.csv`.

## Train and compare models

```bash
python train.py
```

If your label column has a different name:

```bash
python train.py --target YourTargetColumn
```

The training script:
1. Loads and validates the CSV.
2. Separates the target from input features.
3. Splits the data into training and test sets using stratification where possible.
4. Handles missing values, scales numeric features, and one-hot encodes categorical features inside a leakage-safe scikit-learn pipeline.
5. Trains and compares Logistic Regression, Naive Bayes, Random Forest, XGBoost (only if installed; otherwise omitted), K-Nearest Neighbors, Decision Tree, and Support Vector Machine. The default seven are Logistic Regression, Gaussian Naive Bayes, Random Forest, KNN, Decision Tree, SVM, and Gradient Boosting.
6. Reports accuracy, precision, recall, F1-score, and ROC-AUC when available.
7. Saves the best model by ROC-AUC (or F1 if ROC-AUC is unavailable), a metrics CSV, and plots in `artifacts/`.

```text
artifacts/
├── best_model.joblib
├── model_comparison.csv
├── confusion_matrix.png
└── roc_curve.png
```

## Run the web app

Train the model first, then:

```bash
streamlit run app.py
```

The app loads `artifacts/best_model.joblib` and lets you enter values for the model's features. It displays a predicted class and, when supported, a model probability. This is an educational demonstration only.

## Dataset and column notes

The code uses all columns except the target as features. It automatically treats numeric columns as numeric and text/category columns as categorical. It drops completely empty columns and rows with missing target values; feature missing values are imputed within the training pipeline.

For the common Framingham dataset, `TenYearCHD` is typically binary (0 = no recorded CHD event within 10 years, 1 = recorded event). Check your dataset's own documentation to confirm the meaning and encoding.

## Limitations

- Results depend on dataset quality, target definition, class balance, and the train/test split.
- Accuracy alone is not enough for an imbalanced medical dataset; review recall, precision, F1, ROC-AUC, and the confusion matrix.
- No external validation, calibration assessment, fairness audit, or clinical validation is included.
- Never use this project to diagnose or treat a person.
