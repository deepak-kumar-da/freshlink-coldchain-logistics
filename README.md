# FreshLink Logistics — Data Preprocessing Pipeline

Week 2 deliverable: a data collection, cleaning, and preprocessing pipeline for cold-chain
logistics analytics, built on the publicly available **DataCo Smart Supply Chain** dataset (Kaggle).

This continues the FreshLink Distribution case study from Week 1 (strategic planning report).

## What it does

`preprocess_pipeline.py` takes a raw DataCo shipment export and produces an analysis-ready
cleaned dataset:

- Drops PII / identifier columns (customer email, name, password, address)
- Removes duplicate records
- Handles missing values (drops high-missingness columns, median/mode imputation)
- Standardizes date fields and derives actual transit duration
- Detects and caps outliers using the IQR method
- Label-encodes key categorical fields for downstream modeling
- Min-Max scales numeric fields for distance-based methods (e.g. clustering)
- Prints a before/after data quality report

## Usage

```bash
# On the real dataset (download from Kaggle: "DataCo Smart Supply Chain for Big Data Analysis")
python preprocess_pipeline.py --input DataCoSupplyChainDataset.csv --output cleaned_shipments.csv

# On a small synthetic sample, to verify the pipeline runs end-to-end without the real file
python preprocess_pipeline.py --demo
```

## Requirements

```bash
pip install -r requirements.txt
```

## Output

A cleaned CSV plus a printed before/after summary (row count, duplicate count, missing-cell
count, outliers capped) documenting the effect of each preprocessing step.

## Related

- Week 1: FreshLink Cold-Chain Analytics — Strategic Planning Report (see `/docs`)
- Week 2: Data Collection, Cleaning & Preprocessing Report (see `/docs`)
