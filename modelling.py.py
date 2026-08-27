"""
Week 4 - Predictive Modeling using the DataCo Smart Supply Chain dataset
Dataset source: DataCo Smart Supply Chain (Kaggle)

Goal:
    Predict "Days for shipping (real)" as a regression problem using variables
    that can reasonably be known at/around dispatch time.

Important:
    Leakage-prone outcome fields such as Delivery Status and Late_delivery_risk
    are NOT used as predictors.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DEFAULT_FILE_NAMES = [
    "DataCoSupplyChainDataset.csv",
    "dataco.csv",
]

def find_dataset():
    for name in DEFAULT_FILE_NAMES:
        path = Path(name)
        if path.exists():
            return path

    csv_files = list(Path(".").glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]

    user_path = input("Enter the path to the DataCo CSV file: ").strip()
    path = Path(user_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return path

def clean_columns(df):
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
    )
    return df

def require_columns(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            "The DataCo dataset is missing these expected columns: "
            + ", ".join(missing)
        )

def metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2

def main():
    file_path = find_dataset()
    df = clean_columns(pd.read_csv(file_path, encoding="latin1"))

    target = "Days for shipping (real)"

    # These fields are selected because they can be known before/at dispatch.
    # Late_delivery_risk and Delivery Status are deliberately excluded because
    # they describe the outcome we are trying to predict.
    categorical = [
        "Shipping Mode",
        "Order Region",
        "Market",
        "Customer Segment",
        "Category Name",
    ]

    numeric = [
        "Days for shipment (scheduled)",
        "Order Item Quantity",
        "Product Price",
        "Order Item Discount Rate",
        "Sales",
    ]

    required = [target] + categorical + numeric
    require_columns(df, required)

    for col in [target] + numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[target]).copy()

    X = df[categorical + numeric].copy()
    y = df[target].copy()

    # Preprocessing:
    # - median imputation + scaling for numeric variables
    # - most-frequent imputation + one-hot encoding for categorical variables
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=7
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=6, random_state=7
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=7,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=7
        ),
    }

    results = []

    print("\n" + "=" * 75)
    print("DATACO LOGISTICS - WEEK 4 PREDICTIVE MODELING")
    print("=" * 75)
    print(f"Dataset: {file_path}")
    print(f"Rows used: {len(df):,}")
    print(f"Target: {target}")
    print("\nPredictors:")
    for c in categorical + numeric:
        print(" -", c)

    # Train and compare candidate models
    fitted_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline([
            ("preprocess", preprocess),
            ("model", model),
        ])

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        rmse, mae, r2 = metrics(y_test, pred)

        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
        })
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("RMSE")

    print("\n--- Test-set model comparison ---")
    print(results_df.round(3).to_string(index=False))

    # 5-fold CV on training data
    cv = KFold(n_splits=5, shuffle=True, random_state=7)
    cv_scores = []

    for name, pipe in fitted_pipelines.items():
        scores = []
        for train_idx, val_idx in cv.split(X_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]

            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_val)
            scores.append(r2_score(y_val, pred))

        cv_scores.append({
            "Model": name,
            "CV R2 mean": np.mean(scores),
            "CV R2 std": np.std(scores),
        })

    cv_df = pd.DataFrame(cv_scores)
    print("\n--- 5-fold cross-validation on training set ---")
    print(cv_df.round(3).to_string(index=False))

    # Figure 1 - model comparison
    plt.figure(figsize=(9, 5))
    sns.barplot(data=results_df, x="RMSE", y="Model")
    plt.title("Test RMSE Across Candidate Regression Models")
    plt.xlabel("RMSE (lower is better)")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig("week4_01_model_comparison.png", dpi=200)
    plt.show()

    # Tune Random Forest, following the internship report methodology.
    rf_pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", RandomForestRegressor(random_state=7, n_jobs=-1)),
    ])

    param_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [8, 12, None],
        "model__min_samples_leaf": [1, 3, 5],
    }

    grid = GridSearchCV(
        rf_pipe,
        param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=0,
    )

    print("\nTuning Random Forest with GridSearchCV...")
    grid.fit(X_train, y_train)

    tuned_pred = grid.predict(X_test)
    tuned_rmse, tuned_mae, tuned_r2 = metrics(y_test, tuned_pred)

    print("\n--- Tuned Random Forest ---")
    print("Best parameters:")
    print(grid.best_params_)
    print(f"RMSE: {tuned_rmse:.3f}")
    print(f"MAE:  {tuned_mae:.3f}")
    print(f"R2:   {tuned_r2:.3f}")

    # Figure 2 - actual vs predicted
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=y_test,
        y=tuned_pred,
        alpha=0.45
    )
    min_v = min(y_test.min(), tuned_pred.min())
    max_v = max(y_test.max(), tuned_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    plt.title("Actual vs Predicted Shipping Time - Tuned Random Forest")
    plt.xlabel("Actual days")
    plt.ylabel("Predicted days")
    plt.tight_layout()
    plt.savefig("week4_02_actual_vs_predicted.png", dpi=200)
    plt.show()

    # Figure 3 - residual distribution
    residuals = y_test - tuned_pred
    plt.figure(figsize=(9, 5))
    sns.histplot(residuals, bins=30, kde=True)
    plt.axvline(0, linestyle="--")
    plt.title("Residual Distribution - Tuned Random Forest")
    plt.xlabel("Actual - Predicted (days)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("week4_03_residual_distribution.png", dpi=200)
    plt.show()

    # Feature importance from the fitted Random Forest after preprocessing.
    preprocessor = grid.best_estimator_.named_steps["preprocess"]
    rf_model = grid.best_estimator_.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = rf_model.feature_importances_

    importance_df = (
        pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        })
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    print("\n--- Top 10 feature importances ---")
    print(importance_df.round(4).to_string(index=False))

    # Figure 4 - feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature"
    )
    plt.title("Top 10 Feature Importances - Tuned Random Forest")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("week4_04_feature_importance.png", dpi=200)
    plt.show()

    # Operational exception flag.
    # This is intentionally based on predicted shipping time, not the outcome
    # variable Late_delivery_risk.
    threshold = 2.5
    flagged = (tuned_pred > threshold).sum()
    print(
        f"\nException monitoring example: {flagged:,} test shipments "
        f"({flagged / len(tuned_pred) * 100:.2f}%) were predicted above "
        f"{threshold} days."
    )

    # Save predictions for later Tableau / dashboard use.
    output = X_test.copy()
    output["actual_delivery_days"] = y_test.values
    output["predicted_delivery_days"] = tuned_pred
    output["prediction_error_days"] = y_test.values - tuned_pred
    output["risk_flag"] = np.where(
        output["predicted_delivery_days"] > threshold,
        "Review",
        "Normal"
    )

    output.to_csv("week4_dataco_predictions.csv", index=False)

    print("\nSaved:")
    print(" - week4_01_model_comparison.png")
    print(" - week4_02_actual_vs_predicted.png")
    print(" - week4_03_residual_distribution.png")
    print(" - week4_04_feature_importance.png")
    print(" - week4_dataco_predictions.csv")
    print("\nImportant: use the actual printed metrics in your report; do not reuse")
    print("the simulated-data metrics from the original internship report.")

if __name__ == "__main__":
    main()
