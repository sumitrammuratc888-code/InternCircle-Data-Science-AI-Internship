"""
Project 3: E-Commerce Sales Data Generator
------------------------------------------
Generates a realistic synthetic e-commerce dataset (`ecommerce_sales.csv`)
with seasonal trends, customer segments, product categories, and regions.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_sales_dataset(n_orders: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic e-commerce sales DataFrame."""
    rng = np.random.default_rng(seed)

    segments = ["Consumer", "Corporate", "Home Office"]
    segment_weights = [0.52, 0.30, 0.18]

    categories = {
        "Electronics": (180, 950, 0.22),
        "Furniture": (120, 700, 0.18),
        "Office Supplies": (15, 140, 0.32),
        "Apparel": (25, 180, 0.28),
    }
    category_names = list(categories.keys())
    category_weights = [0.30, 0.22, 0.28, 0.20]

    regions = ["North", "South", "East", "West"]
    region_weights = [0.28, 0.24, 0.26, 0.22]

    # Generate dates across 2025 with higher volume in Q4 (holiday season)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    month_weights = np.array(
        [0.06, 0.06, 0.07, 0.07, 0.08, 0.08, 0.08, 0.09, 0.09, 0.10, 0.11, 0.11]
    )
    day_probs = np.array([month_weights[d.month - 1] for d in dates])
    day_probs = day_probs / day_probs.sum()

    order_dates = rng.choice(dates, size=n_orders, p=day_probs)
    order_dates = pd.to_datetime(order_dates)

    chosen_segments = rng.choice(segments, size=n_orders, p=segment_weights)
    chosen_categories = rng.choice(category_names, size=n_orders, p=category_weights)
    chosen_regions = rng.choice(regions, size=n_orders, p=region_weights)
    quantities = rng.integers(1, 7, size=n_orders)
    customer_ids = [f"CUST-{cid:04d}" for cid in rng.integers(1001, 1350, size=n_orders)]

    revenues = []
    profits = []
    for cat, qty, seg in zip(chosen_categories, quantities, chosen_segments):
        low, high, base_margin = categories[cat]
        unit_price = rng.uniform(low, high)
        seg_multiplier = 1.15 if seg == "Corporate" else (1.05 if seg == "Home Office" else 1.0)
        rev = round(unit_price * qty * seg_multiplier, 2)
        margin = np.clip(rng.normal(base_margin, 0.05), 0.05, 0.45)
        prof = round(rev * margin, 2)
        revenues.append(rev)
        profits.append(prof)

    df = pd.DataFrame(
        {
            "Order_ID": [f"ORD-{10000 + i}" for i in range(n_orders)],
            "Date": order_dates,
            "Customer_ID": customer_ids,
            "Segment": chosen_segments,
            "Category": chosen_categories,
            "Region": chosen_regions,
            "Quantity": quantities,
            "Revenue": revenues,
            "Profit": profits,
        }
    )

    df = df.sort_values("Date").reset_index(drop=True)
    return df


def main() -> None:
    output_path = Path(__file__).resolve().parent / "ecommerce_sales.csv"
    df = generate_sales_dataset()
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} orders -> {output_path}")
    print(f"Total Revenue: ${df['Revenue'].sum():,.2f} | Total Profit: ${df['Profit'].sum():,.2f}")


if __name__ == "__main__":
    main()
