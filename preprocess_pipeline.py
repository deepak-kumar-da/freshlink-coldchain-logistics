"""
FreshLink Cold-Chain Logistics -- Data Preprocessing Pipeline
Task: Data Collection, Cleaning, and Preprocessing

Cleans and prepares the DataCo Smart Supply Chain dataset (Kaggle) for downstream
logistics analytics -- handles missing values, duplicates, outliers, PII columns,
date standardization, categorical encoding, and normalization.

Dataset: DataCo Smart Supply Chain for Big Data Analysis (Kaggle)
https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

Usage:
    python preprocess_pipeline.py --input DataCoSupplyChainDataset.csv --output cleaned_shipments.csv

Author: Deepak
"""

import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

PII_COLUMNS = [
    'Customer Email', 'Customer Fname', 'Customer Lname', 'Customer Password',
    'Customer Street', 'Customer Zipcode', 'Customer Login'
]

NUMERIC_OUTLIER_COLUMNS = ['Sales', 'Benefit per order', 'Order Item Quantity', 'Order Item Discount']

DATE_COLUMNS = ['order date (DateOrders)', 'shipping date (DateOrders)']

CATEGORICAL_ENCODE_COLUMNS = ['Shipping Mode', 'Order Region', 'Type']


def load_raw_data(path):
    df = pd.read_csv(path, encoding='latin-1', low_memory=False)
    print(f"[LOAD] {len(df):,} rows, {df.shape[1]} columns loaded from {path}")
    return df


def quality_report(df, label="Dataset"):
    missing = df.isna().sum()
    report = {
        'rows': len(df),
        'columns': df.shape[1],
        'duplicate_rows': int(df.duplicated().sum()),
        'missing_total': int(missing.sum()),
        'missing_by_column': missing[missing > 0].to_dict(),
    }
    print(f"\n[QUALITY REPORT - {label}]")
    print(f"  Rows: {report['rows']:,} | Columns: {report['columns']}")
    print(f"  Duplicate rows: {report['duplicate_rows']:,}")
    print(f"  Total missing cells: {report['missing_total']:,}")
    return report


def drop_pii_columns(df):
    cols_present = [c for c in PII_COLUMNS if c in df.columns]
    df = df.drop(columns=cols_present)
    print(f"[PII] Dropped {len(cols_present)} PII/identifier columns: {cols_present}")
    return df


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    print(f"[DEDUPE] Removed {before - len(df):,} duplicate rows")
    return df


def handle_missing_values(df, high_missing_threshold=0.40):
    missing_pct = df.isna().mean()
    high_missing_cols = missing_pct[missing_pct > high_missing_threshold].index.tolist()
    df = df.drop(columns=high_missing_cols)
    if high_missing_cols:
        print(f"[MISSING] Dropped high-missingness columns (>{int(high_missing_threshold*100)}%): {high_missing_cols}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in categorical_cols:
        if df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else 'Unknown'
            df[col] = df[col].fillna(fill_val)

    print("[MISSING] Imputed remaining missing values (median for numeric, mode for categorical)")
    return df


def standardize_dates(df):
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    if all(c in df.columns for c in DATE_COLUMNS):
        df['transit_days_actual'] = (df[DATE_COLUMNS[1]] - df[DATE_COLUMNS[0]]).dt.days
    print("[DATES] Standardized date columns to datetime; derived transit_days_actual")
    return df


def treat_outliers_iqr(df, columns=NUMERIC_OUTLIER_COLUMNS, factor=1.5):
    outlier_summary = {}
    for col in columns:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_summary[col] = n_outliers
        df[col] = df[col].clip(lower=lower, upper=upper)  # cap, don't drop the row
    print(f"[OUTLIERS] Capped outliers (IQR method, factor={factor}): {outlier_summary}")
    return df, outlier_summary


def encode_categoricals(df, columns=CATEGORICAL_ENCODE_COLUMNS):
    encoders = {}
    for col in columns:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_enc'] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    print(f"[ENCODE] Label-encoded {len(encoders)} categorical columns for modeling")
    return df, encoders


def normalize_features(df, columns=NUMERIC_OUTLIER_COLUMNS):
    present = [c for c in columns if c in df.columns]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[present])
    for i, col in enumerate(present):
        df[col + '_scaled'] = scaled[:, i]
    print(f"[NORMALIZE] Min-Max scaled {len(present)} numeric columns to [0, 1]")
    return df, scaler


def run_pipeline(input_path, output_path='cleaned_shipments.csv'):
    df = load_raw_data(input_path)

    raw_report = quality_report(df, label="Raw Dataset")

    df = drop_pii_columns(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = standardize_dates(df)
    df, outlier_summary = treat_outliers_iqr(df)
    df, _ = encode_categoricals(df, columns=[c for c in CATEGORICAL_ENCODE_COLUMNS if c in df.columns])
    df, _ = normalize_features(df, columns=[c for c in NUMERIC_OUTLIER_COLUMNS if c in df.columns])

    clean_report = quality_report(df, label="Cleaned Dataset")

    df.to_csv(output_path, index=False)
    print(f"\n[SAVE] Cleaned dataset written to {output_path}")

    print("\n[SUMMARY] Before vs After")
    print(f"  Rows:            {raw_report['rows']:,} -> {clean_report['rows']:,}")
    print(f"  Duplicate rows:  {raw_report['duplicate_rows']:,} -> {clean_report['duplicate_rows']:,}")
    print(f"  Missing cells:   {raw_report['missing_total']:,} -> {clean_report['missing_total']:,}")
    print(f"  Outliers capped: {sum(outlier_summary.values()):,}")

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="FreshLink cold-chain data preprocessing pipeline")
    parser.add_argument('--input', type=str, required=True, help='Path to raw DataCo CSV file (from Kaggle)')
    parser.add_argument('--output', type=str, default='cleaned_shipments.csv', help='Path for cleaned output CSV')
    args = parser.parse_args()

    run_pipeline(input_path=args.input, output_path=args.output)