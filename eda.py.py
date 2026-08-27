"""
Week 3 - Logistics EDA using the DataCo Smart Supply Chain dataset
Dataset source: DataCo Smart Supply Chain (Kaggle)

Expected input:
    DataCoSupplyChainDataset.csv
Place the CSV in the same folder as this script, or pass a path when prompted.

Outputs:
    - EDA summary in the console
    - 6 PNG visualizations
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

DEFAULT_FILE_NAMES = [
    "DataCoSupplyChainDataset.csv",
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

def main():
    file_path = find_dataset()
    df = clean_columns(pd.read_csv(file_path, encoding="latin1"))

    # Columns used by this week's analysis.
    required = [
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Late_delivery_risk",
        "Shipping Mode",
        "Order Region",
        "Sales",
        "Order Item Quantity",
        "Product Price",
    ]
    require_columns(df, required)

    numeric_cols = [
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Late_delivery_risk",
        "Sales",
        "Order Item Quantity",
        "Product Price",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Days for shipping (real)", "Shipping Mode"])

    print("\n" + "=" * 70)
    print("DATACO LOGISTICS - WEEK 3 EDA")
    print("=" * 70)
    print(f"Dataset: {file_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {df.shape[1]:,}")

    print("\n--- Missing values ---")
    print(df[required].isna().sum())

    print("\n--- Descriptive statistics ---")
    print(df[numeric_cols].describe().T.round(2))

    on_time = 1 - df["Late_delivery_risk"].mean()
    print(f"\nOn-time shipment rate: {on_time * 100:.2f}%")
    print(f"Late shipment rate:   {df['Late_delivery_risk'].mean() * 100:.2f}%")

    print("\n--- Correlation matrix ---")
    corr_cols = [
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Sales",
        "Order Item Quantity",
        "Product Price",
        "Late_delivery_risk",
    ]
    print(df[corr_cols].corr().round(2))

    print("\n--- Shipping mode summary ---")
    mode_summary = (
        df.groupby("Shipping Mode")
        .agg(
            avg_real_days=("Days for shipping (real)", "mean"),
            avg_scheduled_days=("Days for shipment (scheduled)", "mean"),
            late_rate=("Late_delivery_risk", "mean"),
            avg_sales=("Sales", "mean"),
            shipments=("Shipping Mode", "size"),
        )
        .sort_values("avg_real_days")
    )
    mode_summary["late_rate"] *= 100
    print(mode_summary.round(2))

    print("\n--- Regional late-delivery rate ---")
    region_summary = (
        df.groupby("Order Region")["Late_delivery_risk"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .round(2)
    )
    print(region_summary)

    # 1. Delivery-time distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(
        df["Days for shipping (real)"],
        bins=range(
            int(df["Days for shipping (real)"].min()),
            int(df["Days for shipping (real)"].max()) + 2
        ),
        kde=True
    )
    plt.title("Distribution of Actual Shipping Time")
    plt.xlabel("Days for shipping (real)")
    plt.ylabel("Number of shipments")
    plt.tight_layout()
    plt.savefig("week3_01_delivery_time_distribution.png", dpi=200)
    plt.show()

    # 2. Shipping cost / sales by mode
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Shipping Mode", y="Sales")
    plt.title("Sales Distribution by Shipping Mode")
    plt.xlabel("Shipping Mode")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig("week3_02_sales_by_shipping_mode.png", dpi=200)
    plt.show()

    # 3. Scheduled vs actual shipping time
    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=df.sample(min(5000, len(df)), random_state=7),
        x="Days for shipment (scheduled)",
        y="Days for shipping (real)",
        hue="Shipping Mode",
        alpha=0.65
    )
    plt.title("Scheduled vs Actual Shipping Time")
    plt.xlabel("Scheduled shipping days")
    plt.ylabel("Actual shipping days")
    plt.tight_layout()
    plt.savefig("week3_03_scheduled_vs_actual.png", dpi=200)
    plt.show()

    # 4. Late-delivery rate by region
    region_plot = region_summary.sort_values()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=region_plot.values, y=region_plot.index)
    plt.title("Late Delivery Rate by Order Region")
    plt.xlabel("Late delivery rate (%)")
    plt.ylabel("Order region")
    plt.tight_layout()
    plt.savefig("week3_04_late_rate_by_region.png", dpi=200)
    plt.show()

    # 5. Quantity vs sales
    plt.figure(figsize=(9, 5))
    sns.regplot(
        data=df.sample(min(5000, len(df)), random_state=7),
        x="Order Item Quantity",
        y="Sales",
        scatter_kws={"alpha": 0.35},
        line_kws={}
    )
    plt.title("Order Item Quantity vs Sales")
    plt.xlabel("Order item quantity")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig("week3_05_quantity_vs_sales.png", dpi=200)
    plt.show()

    # 6. Correlation heatmap
    plt.figure(figsize=(9, 6))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix - Key DataCo Logistics Variables")
    plt.tight_layout()
    plt.savefig("week3_06_correlation_heatmap.png", dpi=200)
    plt.show()

    print("\nSix Week 3 charts have been saved in the current folder.")
    print("Use the printed values above in your Week 3 report instead of hard-coded numbers.")

if __name__ == "__main__":
    main()
