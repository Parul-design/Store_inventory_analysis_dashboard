import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Make sure data folder exists
os.makedirs('data', exist_ok=True)

# Define product info
products = [
    {'product_id':1,'name':'Chips','category':'Snack','price':20},
    {'product_id':2,'name':'Soda','category':'Beverage','price':30},
    {'product_id':3,'name':'Chocolate','category':'Snack','price':40},
    {'product_id':4,'name':'Biscuits','category':'Snack','price':25},
    {'product_id':5,'name':'Noodles','category':'Grocery','price':60}
]

rows = []
np.random.seed(42)
start = datetime(2024,1,1)

# Generate fake daily sales for 1 year
for day in range(365):
    date = start + timedelta(days=day)
    for p in products:
        base = 50 if p['name']=='Chips' else 30
        seasonal = 10 * np.sin(2*np.pi*day/30)  # monthly pattern
        sold = max(0, int(base + seasonal + np.random.normal(0,10)))
        rows.append({
            'date': date.strftime('%Y-%m-%d'),
            'product_id': p['product_id'],
            'product_name': p['name'],
            'category': p['category'],
            'price': p['price'],
            'quantity_sold': sold
        })

df = pd.DataFrame(rows)
df.to_csv('data/inventory_sales.csv', index=False)
print("✅ Data saved to data/inventory_sales.csv")
