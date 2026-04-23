"""
Olist E-Commerce — Exploratory Data Analysis
Run: python main.py
Output: charts saved as PNG files in ./output/ folder
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = "./data/"
OUTPUT_PATH = "./output/"
os.makedirs(OUTPUT_PATH, exist_ok=True)

BLUE   = '#378ADD'
CORAL  = '#D85A30'
TEAL   = '#1D9E75'
AMBER  = '#BA7517'
PURPLE = '#7F77DD'
GRAY   = '#888780'

pd.set_option('display.max_columns', 50)
pd.set_option('display.float_format', '{:.2f}'.format)
plt.rcParams['figure.dpi'] = 120
sns.set_theme(style='whitegrid', palette='muted')


# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n[1/9] Loading data...")

orders      = pd.read_csv(DATA_PATH + "olist_orders_dataset.csv")
order_items = pd.read_csv(DATA_PATH + "olist_order_items_dataset.csv")
products    = pd.read_csv(DATA_PATH + "olist_products_dataset.csv")
customers   = pd.read_csv(DATA_PATH + "olist_customers_dataset.csv")
payments    = pd.read_csv(DATA_PATH + "olist_order_payments_dataset.csv")
reviews     = pd.read_csv(DATA_PATH + "olist_order_reviews_dataset.csv")
category_en = pd.read_csv(DATA_PATH + "product_category_name_translation.csv")
sellers     = pd.read_csv(DATA_PATH + "olist_sellers_dataset.csv")

print(f"  orders:      {orders.shape[0]:,} rows")
print(f"  order_items: {order_items.shape[0]:,} rows")
print(f"  products:    {products.shape[0]:,} rows")
print(f"  customers:   {customers.shape[0]:,} rows")


# ── 2. Clean data ─────────────────────────────────────────────────────────────
print("\n[2/9] Cleaning data...")

date_cols = [
    'order_purchase_timestamp', 'order_approved_at',
    'order_delivered_carrier_date', 'order_delivered_customer_date',
    'order_estimated_delivery_date'
]
for col in date_cols:
    orders[col] = pd.to_datetime(orders[col])

orders['year_month']     = orders['order_purchase_timestamp'].dt.to_period('M')
orders['day_of_week']    = orders['order_purchase_timestamp'].dt.day_name()
orders['hour']           = orders['order_purchase_timestamp'].dt.hour
orders['delivery_days']  = (
    orders['order_delivered_customer_date'] -
    orders['order_purchase_timestamp']
).dt.days
orders['estimated_days'] = (
    orders['order_estimated_delivery_date'] -
    orders['order_purchase_timestamp']
).dt.days
orders['is_late'] = orders['delivery_days'] > orders['estimated_days']

payments_agg = (payments
    .groupby('order_id')
    .agg(
        payment_value=('payment_value', 'sum'),
        payment_installments=('payment_installments', 'max'),
        payment_type=('payment_type', lambda x: x.mode()[0])
    )
    .reset_index()
)

products = products.merge(category_en, on='product_category_name', how='left')
products['category'] = (
    products['product_category_name_english']
    .fillna(products['product_category_name'])
    .fillna('unknown')
)

reviews_clean = (reviews
    .sort_values('review_answer_timestamp')
    .drop_duplicates(subset='order_id', keep='last')
)

print("  Done.")


# ── 3. Build master dataframe ─────────────────────────────────────────────────
print("\n[3/9] Building master dataframe...")

df = (orders
    .merge(order_items,  on='order_id',   how='left')
    .merge(products,     on='product_id', how='left')
    .merge(customers,    on='customer_id', how='left')
    .merge(payments_agg, on='order_id',   how='left')
    .merge(reviews_clean[['order_id', 'review_score']], on='order_id', how='left')
)

df_delivered = df[df['order_status'] == 'delivered'].copy()

print(f"  Master df:        {df.shape[0]:,} rows")
print(f"  Delivered orders: {df_delivered.shape[0]:,} rows")


# ── 4. Monthly sales trends ───────────────────────────────────────────────────
print("\n[4/9] Monthly sales trends...")

monthly = (df_delivered
    .groupby('year_month')
    .agg(
        revenue=('payment_value', 'sum'),
        orders=('order_id', 'nunique'),
        avg_order_value=('payment_value', 'mean')
    )
    .reset_index()
)
monthly['year_month_str'] = monthly['year_month'].astype(str)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Monthly Sales Trends', fontsize=14)

ax1 = axes[0]
ax2 = ax1.twinx()
ax1.bar(monthly['year_month_str'], monthly['revenue'] / 1e6,
        color=BLUE, alpha=0.7, label='Revenue (M BRL)')
ax2.plot(monthly['year_month_str'], monthly['orders'],
         color=CORAL, marker='o', ms=4, linewidth=2, label='Orders')
ax1.set_ylabel('Revenue (M BRL)', color=BLUE)
ax2.set_ylabel('Order count', color=CORAL)
ax1.set_title('Revenue & order volume')
ax1.tick_params(axis='x', rotation=45, labelsize=7)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper left')

axes[1].plot(monthly['year_month_str'], monthly['avg_order_value'],
             color=TEAL, marker='o', ms=4, linewidth=2)
axes[1].set_title('Average order value (BRL)')
axes[1].tick_params(axis='x', rotation=45, labelsize=7)
axes[1].set_ylabel('BRL')

plt.tight_layout()
plt.savefig(OUTPUT_PATH + '01_monthly_trends.png', bbox_inches='tight')
plt.close()

peak_month = monthly.loc[monthly['revenue'].idxmax(), 'year_month_str']
peak_rev   = monthly['revenue'].max()
print(f"  Peak month: {peak_month} — BRL {peak_rev:,.0f}")


# ── 5. Top product categories ─────────────────────────────────────────────────
print("\n[5/9] Top product categories...")

cat_revenue = (df_delivered
    .groupby('category')
    .agg(
        revenue=('payment_value', 'sum'),
        orders=('order_id', 'nunique'),
        avg_price=('price', 'mean')
    )
    .sort_values('revenue', ascending=False)
    .head(15)
    .reset_index()
)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Top Product Categories', fontsize=14)

axes[0].barh(cat_revenue['category'][::-1],
             cat_revenue['revenue'][::-1] / 1e6,
             color=PURPLE, alpha=0.85)
axes[0].set_xlabel('Revenue (M BRL)')
axes[0].set_title('By revenue')

cat_orders = cat_revenue.sort_values('orders', ascending=False)
axes[1].barh(cat_orders['category'][::-1],
             cat_orders['orders'][::-1],
             color=TEAL, alpha=0.85)
axes[1].set_xlabel('Order count')
axes[1].set_title('By order volume')

plt.tight_layout()
plt.savefig(OUTPUT_PATH + '02_top_categories.png', bbox_inches='tight')
plt.close()

top3 = ', '.join(cat_revenue['category'].head(3).tolist())
print(f"  Top 3: {top3}")


# ── 6. Delivery performance ───────────────────────────────────────────────────
print("\n[6/9] Delivery performance...")

del_df = orders[
    orders['delivery_days'].notna() &
    (orders['delivery_days'] > 0) &
    (orders['order_status'] == 'delivered')
].copy()

state_del = (del_df
    .merge(customers[['customer_id', 'customer_state']], on='customer_id', how='left')
    .groupby('customer_state')['delivery_days']
    .agg(['mean', 'count'])
    .query('count > 200')
    .sort_values('mean')
    .head(12)
)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Delivery Performance', fontsize=14)

axes[0].hist(del_df['delivery_days'].clip(upper=60), bins=40,
             color=BLUE, alpha=0.8, edgecolor='white', linewidth=0.5)
axes[0].axvline(del_df['delivery_days'].mean(), color=CORAL, linestyle='--',
                linewidth=2, label=f"Mean: {del_df['delivery_days'].mean():.1f}d")
axes[0].axvline(del_df['delivery_days'].median(), color=AMBER, linestyle='--',
                linewidth=2, label=f"Median: {del_df['delivery_days'].median():.1f}d")
axes[0].set_title('Delivery time distribution')
axes[0].set_xlabel('Days')
axes[0].legend(fontsize=9)

late_counts = del_df['is_late'].value_counts()
axes[1].pie(late_counts.values, labels=['On time', 'Late'],
            colors=[TEAL, CORAL], autopct='%1.1f%%', startangle=90)
axes[1].set_title('On-time vs late')

axes[2].barh(state_del.index, state_del['mean'], color=PURPLE, alpha=0.85)
axes[2].set_xlabel('Avg delivery days')
axes[2].set_title('Avg days by state')

plt.tight_layout()
plt.savefig(OUTPUT_PATH + '03_delivery_analysis.png', bbox_inches='tight')
plt.close()

late_pct = del_df['is_late'].mean() * 100
print(f"  Avg delivery: {del_df['delivery_days'].mean():.1f} days  |  Late: {late_pct:.1f}%")


# ── 7. Review score analysis ──────────────────────────────────────────────────
print("\n[7/9] Review scores...")

review_df    = df_delivered[df_delivered['review_score'].notna()].copy()
score_vs_del = (review_df
    .dropna(subset=['delivery_days'])
    .groupby('review_score')['delivery_days']
    .mean()
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Review Score Analysis', fontsize=14)

score_counts = review_df['review_score'].value_counts().sort_index()
bar_colors   = [CORAL if s <= 2 else AMBER if s == 3 else TEAL for s in score_counts.index]
axes[0].bar(score_counts.index, score_counts.values,
            color=bar_colors, alpha=0.85, edgecolor='white')
axes[0].set_xlabel('Score (1–5)')
axes[0].set_ylabel('Reviews')
axes[0].set_title('Score distribution')
axes[0].set_xticks([1, 2, 3, 4, 5])

axes[1].bar(score_vs_del.index, score_vs_del.values,
            color=BLUE, alpha=0.8, edgecolor='white')
axes[1].set_xlabel('Score')
axes[1].set_ylabel('Avg delivery days')
axes[1].set_title('Delivery days per score')
axes[1].set_xticks([1, 2, 3, 4, 5])

plt.tight_layout()
plt.savefig(OUTPUT_PATH + '04_review_analysis.png', bbox_inches='tight')
plt.close()

avg_score = review_df['review_score'].mean()
pct_5star = (review_df['review_score'] == 5).mean() * 100
print(f"  Avg score: {avg_score:.2f} / 5  |  5-star: {pct_5star:.1f}%")


# ── 8. RFM segmentation ───────────────────────────────────────────────────────
print("\n[8/9] RFM segmentation...")

cust_orders = df_delivered.dropna(subset=['customer_unique_id'])

snapshot_date = cust_orders['order_purchase_timestamp'].max() + pd.Timedelta(days=1)

rfm = (cust_orders
    .groupby('customer_unique_id')
    .agg(
        last_purchase=('order_purchase_timestamp', 'max'),
        frequency=('order_id', 'nunique'),
        monetary=('payment_value', 'sum')
    )
    .reset_index()
)
rfm['recency'] = (snapshot_date - rfm['last_purchase']).dt.days
rfm['r_score'] = pd.qcut(rfm['recency'],  q=4, labels=[4, 3, 2, 1]).astype(int)
rfm['f_score'] = pd.qcut(rfm['frequency'].rank(method='first'), q=4, labels=[1, 2, 3, 4]).astype(int)
rfm['m_score'] = pd.qcut(rfm['monetary'].rank(method='first'),  q=4, labels=[1, 2, 3, 4]).astype(int)

def segment(row):
    r, f = row['r_score'], row['f_score']
    if r >= 4 and f >= 3:   return 'Champion'
    elif r >= 3 and f >= 2: return 'Loyal'
    elif r >= 3 and f == 1: return 'Potential loyal'
    elif r == 2:            return 'At risk'
    elif r == 1 and f >= 2: return 'Cannot lose'
    else:                   return 'Lost'

rfm['segment'] = rfm.apply(segment, axis=1)

seg_summary = (rfm.groupby('segment')
    .agg(customers=('customer_unique_id', 'count'),
         avg_monetary=('monetary', 'mean'),
         avg_recency=('recency', 'mean'))
    .sort_values('customers', ascending=False)
)

seg_colors = {
    'Champion': TEAL, 'Loyal': BLUE, 'Potential loyal': PURPLE,
    'At risk': AMBER, 'Cannot lose': CORAL, 'Lost': GRAY
}
colors = [seg_colors.get(s, BLUE) for s in seg_summary.index]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('RFM Customer Segmentation', fontsize=14)

axes[0].barh(seg_summary.index[::-1], seg_summary['customers'][::-1],
             color=colors[::-1], alpha=0.85)
axes[0].set_xlabel('Customers')
axes[0].set_title('Customers per segment')

axes[1].barh(seg_summary.index[::-1], seg_summary['avg_monetary'][::-1],
             color=colors[::-1], alpha=0.85)
axes[1].set_xlabel('Avg spend (BRL)')
axes[1].set_title('Avg spend per segment')

plt.tight_layout()
plt.savefig(OUTPUT_PATH + '05_rfm_segmentation.png', bbox_inches='tight')
plt.close()

print(f"  Total unique customers: {len(rfm):,}")


# ── 9. Pareto analysis ────────────────────────────────────────────────────────
print("\n[9/9] Pareto analysis...")

cust_revenue = (cust_orders
    .groupby('customer_unique_id')['payment_value']
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)
cust_revenue['cum_revenue_pct'] = (
    cust_revenue['payment_value'].cumsum() / cust_revenue['payment_value'].sum() * 100
)
cust_revenue['customer_pct'] = (
    np.arange(1, len(cust_revenue) + 1) / len(cust_revenue) * 100
)

idx_80          = (cust_revenue['cum_revenue_pct'] >= 80).idxmax()
cust_pct_for_80 = cust_revenue.loc[idx_80, 'customer_pct']

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(cust_revenue['customer_pct'], cust_revenue['cum_revenue_pct'],
        color=BLUE, linewidth=2.5, label='Cumulative revenue %')
ax.axhline(80, color=CORAL, linestyle='--', linewidth=1.5, label='80% threshold')
ax.axvline(cust_pct_for_80, color=AMBER, linestyle='--', linewidth=1.5,
           label=f'Top {cust_pct_for_80:.1f}% of customers')
ax.fill_between(cust_revenue['customer_pct'], cust_revenue['cum_revenue_pct'],
                alpha=0.08, color=BLUE)
ax.set_xlabel('Cumulative % of customers')
ax.set_ylabel('Cumulative % of revenue')
ax.set_title('Pareto — customer revenue concentration')
ax.legend(fontsize=10)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(OUTPUT_PATH + '06_pareto_analysis.png', bbox_inches='tight')
plt.close()

total_revenue = cust_revenue['payment_value'].sum()
print(f"  Top {cust_pct_for_80:.1f}% of customers → 80% of revenue")


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("KEY INSIGHTS")
print("=" * 55)
print(f"""
  Peak revenue month : {peak_month}
  Avg order value    : BRL {monthly['avg_order_value'].mean():.2f}
  Top 3 categories   : {top3}
  Avg delivery time  : {del_df['delivery_days'].mean():.1f} days
  Late delivery rate : {late_pct:.1f}%
  Avg review score   : {avg_score:.2f} / 5
  5-star rate        : {pct_5star:.1f}%
  Unique customers   : {len(rfm):,}
  Pareto result      : top {cust_pct_for_80:.1f}% → 80% revenue
  Total revenue      : BRL {total_revenue:,.0f}
""")
