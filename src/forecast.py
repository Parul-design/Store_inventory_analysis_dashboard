# src/forecast.py
import pandas as pd
import os

os.makedirs('data', exist_ok=True)

df = pd.read_csv('data/inventory_sales.csv', parse_dates=['date'])

def forecast_with_prophet(product_name, days=30):
    try:
        from prophet import Prophet
    except Exception as e:
        print("Prophet not available:", e)
        return None

    prod = df[df['product_name']==product_name][['date','quantity_sold']].rename(columns={'date':'ds','quantity_sold':'y'})
    prod = prod.groupby('ds').sum().reset_index()
    m = Prophet()
    m.fit(prod)
    future = m.make_future_dataframe(periods=days)
    forecast = m.predict(future)
    forecast.to_csv(f'data/{product_name.lower()}_prophet_forecast.csv', index=False)
    print(f"✅ Prophet forecast saved to data/{product_name.lower()}_prophet_forecast.csv")
    return True

def forecast_with_arima(product_name, days=30):
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except Exception as e:
        print("ARIMA not available:", e)
        return None

    prod = df[df['product_name']==product_name][['date','quantity_sold']].rename(columns={'date':'ds','quantity_sold':'y'})
    series = prod.set_index('ds')['y'].asfreq('D').fillna(method='ffill')
    model = ARIMA(series, order=(5,1,0)).fit()
    pred = model.get_forecast(steps=days)
    pred_df = pred.summary_frame()
    pred_df.to_csv(f'data/{product_name.lower()}_arima_forecast.csv')
    print(f"✅ ARIMA forecast saved to data/{product_name.lower()}_arima_forecast.csv")
    return True

if __name__ == "__main__":
    product = "Chips"  # change product if needed
    ok = forecast_with_prophet(product, days=30)
    if not ok:
        print("Trying ARIMA fallback...")
        forecast_with_arima(product, days=30)
