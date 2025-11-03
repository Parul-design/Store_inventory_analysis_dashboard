import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('data/inventory_sales.csv', parse_dates=['date'])
print("Rows:", len(df))
print(df.head())

# Total sales per product
total = df.groupby('product_name')['quantity_sold'].sum().sort_values(ascending=False)
print("Total sold per product:")
print(total)

# Plot total sales
plt.figure(figsize=(8,5))
total.plot(kind='bar', color='orange')
plt.title('Total Quantity Sold per Product (1 year)')
plt.ylabel('Quantity Sold')
plt.tight_layout()
os.makedirs('data/plots', exist_ok=True)
plt.savefig('data/plots/total_sales.png')
plt.show()

# Monthly trend
df['month'] = df['date'].dt.to_period('M')
monthly = df.groupby(['month','product_name'])['quantity_sold'].sum().reset_index()
chips = monthly[monthly['product_name']=='Chips']
chips['month'] = chips['month'].dt.to_timestamp()

plt.figure(figsize=(10,4))
sns.lineplot(data=chips, x='month', y='quantity_sold', color='blue')
plt.title('Monthly Sales - Chips')
plt.tight_layout()
plt.savefig('data/plots/chips_monthly.png')
plt.show()
