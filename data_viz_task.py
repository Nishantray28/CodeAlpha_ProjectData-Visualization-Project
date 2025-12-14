# data_viz_task.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. Load or create sample data ---
# If you have a CSV, set CSV_PATH and uncomment the read_csv line.
CSV_PATH = None  # e.g. "data/sales_data.csv"

if CSV_PATH:
    df = pd.read_csv(CSV_PATH, parse_dates=['date'])  # adjust date column name as needed
else:
    # Create a synthetic dataset for demonstration
    rng = pd.date_range("2024-01-01", periods=180, freq='D')
    rng = rng.astype('datetime64[ns]')
    np.random.seed(42)
    df = pd.DataFrame({
        "date": rng,
        "product": np.random.choice(["A", "B", "C"], size=len(rng), p=[0.45, 0.35, 0.20]),
        "region": np.random.choice(["North", "South", "East", "West"], size=len(rng)),
        "visits": np.random.poisson(lam=120, size=len(rng)),
        "orders": np.random.binomial(n=20, p=0.15, size=len(rng)),
        "revenue": np.round(np.random.normal(loc=2000, scale=600, size=len(rng)), 2)
    })
    # ensure revenue non-negative
    df['revenue'] = df['revenue'].clip(lower=0)

# --- 2. Inspect & clean ---
print("Preview of data:")
print(df.head())

# Convert date if not already datetime
df['date'] = pd.to_datetime(df['date'])

# Create derived columns
df['month'] = df['date'].dt.to_period('M').astype(str)
df['conversion_rate'] = df['orders'] / (df['visits'].replace(0, np.nan))

# Example: drop rows with missing revenue
df = df.dropna(subset=['revenue'])

# --- 3. Aggregations for plotting ---
monthly = df.groupby('month').agg({
    'visits': 'sum',
    'orders': 'sum',
    'revenue': 'sum'
}).reset_index()

by_product = df.groupby('product').agg({
    'revenue': 'sum',
    'orders': 'sum'
}).reset_index()

# Scatter data: visits vs revenue per day
daily = df.groupby('date').agg({'visits':'sum','revenue':'sum'}).reset_index()

# Distribution: revenue per order (approx)
df['revenue_per_order'] = np.where(df['orders']>0, df['revenue']/df['orders'], np.nan)

# --- 4. Create charts with matplotlib ---

# Create output folder
out_dir = "viz_outputs"
os.makedirs(out_dir, exist_ok=True)

# (A) Line chart - monthly revenue trend
plt.figure(figsize=(10,4))
plt.plot(monthly['month'], monthly['revenue'], marker='o')
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "monthly_revenue.png"), dpi=150)
plt.close()

# (B) Bar chart - revenue by product
plt.figure(figsize=(6,4))
plt.bar(by_product['product'], by_product['revenue'])
plt.title("Revenue by Product")
plt.xlabel("Product")
plt.ylabel("Revenue")
for i, v in enumerate(by_product['revenue']):
    plt.text(i, v + max(by_product['revenue'])*0.01, f"{v:,.0f}", ha='center')
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "revenue_by_product.png"), dpi=150)
plt.close()

# (C) Histogram - distribution of revenue per order
plt.figure(figsize=(6,4))
vals = df['revenue_per_order'].dropna()
plt.hist(vals, bins=30)
plt.title("Distribution of Revenue per Order")
plt.xlabel("Revenue per Order")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "hist_revenue_per_order.png"), dpi=150)
plt.close()

# (D) Scatter - visits vs revenue (daily)
plt.figure(figsize=(6,5))
plt.scatter(daily['visits'], daily['revenue'], alpha=0.6)
plt.title("Daily Visits vs Revenue")
plt.xlabel("Visits")
plt.ylabel("Revenue")
# add simple linear fit
m, b = np.polyfit(daily['visits'], daily['revenue'], 1)
xfit = np.array([daily['visits'].min(), daily['visits'].max()])
plt.plot(xfit, m*xfit + b, linestyle='--', linewidth=1)
plt.text(0.05, 0.95, f"slope={m:.2f}", transform=plt.gca().transAxes, verticalalignment='top')
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "scatter_visits_revenue.png"), dpi=150)
plt.close()

# (E) Boxplot - revenue by region
plt.figure(figsize=(7,4))
regions = [group['revenue'].values for name, group in df.groupby('region')]
labels = list(df['region'].unique())
plt.boxplot(regions, labels=labels, showmeans=True)
plt.title("Revenue Distribution by Region")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "boxplot_revenue_region.png"), dpi=150)
plt.close()

# (F) Pie chart - product revenue share (use sparingly)
plt.figure(figsize=(5,5))
plt.pie(by_product['revenue'], labels=by_product['product'], autopct='%1.1f%%', startangle=140)
plt.title("Revenue Share by Product")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "pie_revenue_product.png"), dpi=150)
plt.close()

# (G) Dashboard: multiple subplots in one figure
fig, axes = plt.subplots(2, 3, figsize=(14,8))
# Row 1 Col 1: monthly revenue line
axes[0,0].plot(monthly['month'], monthly['revenue'], marker='o')
axes[0,0].set_title("Monthly Revenue")
axes[0,0].tick_params(axis='x', rotation=45)

# Row 1 Col 2: revenue by product bar
axes[0,1].bar(by_product['product'], by_product['revenue'])
axes[0,1].set_title("Revenue by Product")

# Row 1 Col 3: histogram
axes[0,2].hist(vals, bins=20)
axes[0,2].set_title("Revenue per Order")

# Row 2 Col 1: scatter visits vs revenue
axes[1,0].scatter(daily['visits'], daily['revenue'], alpha=0.5)
axes[1,0].set_title("Visits vs Revenue")

# Row 2 Col 2: boxplot by region
axes[1,1].boxplot(regions, labels=labels, showmeans=True)
axes[1,1].set_title("Revenue by Region")

# Row 2 Col 3: product share pie (small)
axes[1,2].pie(by_product['revenue'], labels=by_product['product'], autopct='%1.0f%%')
axes[1,2].set_title("Product Share")

plt.tight_layout()
fig.suptitle("Dashboard: Key Metrics", fontsize=16, y=1.02)
plt.savefig(os.path.join(out_dir, "dashboard.png"), dpi=160, bbox_inches='tight')
plt.close()

print(f"Saved visualizations to folder: {out_dir}")
