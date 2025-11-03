import pandas as pd

def label_fast_slow(df, top_frac=0.4):
    total = df.groupby('product_name')['quantity_sold'].sum().sort_values(ascending=False)
    n = len(total)
    top_n = max(1, int(n*top_frac))
    fast = set(total.head(top_n).index)
    df['label'] = df['product_name'].apply(lambda x: 'fast' if x in fast else 'slow')
    return df
