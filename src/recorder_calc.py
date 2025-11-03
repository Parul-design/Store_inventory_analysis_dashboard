# src/reorder_calc.py
import pandas as pd
import os

os.makedirs('data', exist_ok=True)
df = pd.read_csv('data/inventory_sales.csv', parse_dates=['date'])

# aggregate average daily demand
agg = df.groupby('product_name').agg(
    avg_daily=('quantity_sold','mean'),
    std_daily=('quantity_sold','std')
).reset_index()

lead_time_days = 7  # assume 7 days
# safety stock formula: z * std * sqrt(lead_time) -> using z=1.65 (~95% service level) as example
z = 1.65
agg['safety_stock'] = (z * agg['std_daily'] * (lead_time_days**0.5)).round().fillna(0)
agg['reorder_level'] = (agg['avg_daily'] * lead_time_days + agg['safety_stock']).round().astype(int)

agg.to_csv('data/reorder_levels.csv', index=False)
print("✅ Reorder levels saved to data/reorder_levels.csv")
print(agg)
