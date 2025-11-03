# ==========================================================
# 🛒 STORE INVENTORY ANALYSIS DASHBOARD — FULL ENHANCED VERSION
# ==========================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
from math import sqrt
import os

# ==========================================================
# 🔧 PAGE CONFIGURATION
# ==========================================================
st.set_page_config(
    page_title="Store Inventory Analysis",
    page_icon="🛒",
    layout="wide"
)

# ==========================================================
# 🎨 CUSTOM CSS
# ==========================================================
st.markdown("""
    <style>
        .main {
            background: linear-gradient(120deg, #fef9e7 0%, #fdebd0 100%);
            border-radius: 10px;
            padding: 20px;
        }
        h1, h2, h3, h4 {
            color: #d35400;
            text-align: center;
        }
        .stSidebar {
            background-color: #f4d03f;
        }
        .metric-card {
            background: #fff3e0;
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            margin: 10px;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ==========================================================
# 📁 LOAD DATA
# ==========================================================
csv_path = "inventory_sales.csv"
if not os.path.exists(csv_path):
    csv_path = os.path.join("src", "inventory_sales.csv")

if not os.path.exists(csv_path):
    st.error("❌ inventory_sales.csv not found! Please place it inside 'src' or root folder.")
    st.stop()

data = pd.read_csv(csv_path)
data['Date'] = pd.to_datetime(data['Date'])

# ==========================================================
# 🧭 SIDEBAR MENU
# ==========================================================
menu = st.sidebar.radio(
    "📍 Navigate Dashboard",
    ["🏠 Home", "📊 Data Overview", "📈 Visual Insights", "🤖 ML Models", "📅 Sales Forecast", "ℹ️ About"]
)

# ==========================================================
# 🏠 HOME SECTION
# ==========================================================
if menu == "🏠 Home":
    st.markdown("<h1>🛒 Store Inventory Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:gray;'>Visualize, Analyze & Predict Store Performance</h3>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/869/869636.png", width=120)
    st.write("---")

    col1, col2, col3 = st.columns(3)
    col1.markdown(f"<div class='metric-card'><h2>₹{data['Revenue'].sum()}</h2><p>Total Revenue</p></div>", unsafe_allow_html=True)
    col2.markdown(f"<div class='metric-card'><h2>{data['Quantity'].sum()}</h2><p>Total Items Sold</p></div>", unsafe_allow_html=True)
    col3.markdown(f"<div class='metric-card'><h2>{data['Product'].nunique()}</h2><p>Unique Products</p></div>", unsafe_allow_html=True)

    st.write("---")
    st.info("👈 Use the sidebar to explore data, visualize trends, and test ML models!")

# ==========================================================
# 📊 DATA OVERVIEW
# ==========================================================
elif menu == "📊 Data Overview":
    st.header("📊 Data Overview")
    st.dataframe(data, use_container_width=True)
    st.markdown("### 📈 Summary Statistics")
    st.write(data.describe())

# ==========================================================
# 📈 VISUAL INSIGHTS
# ==========================================================
elif menu == "📈 Visual Insights":
    st.header("📉 Visual Insights")

    fig = px.line(data, x="Date", y="Revenue", title="💰 Revenue Over Time", markers=True, color_discrete_sequence=["orange"])
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(data, x="Product", y="Quantity", color="Category", title="📦 Quantity Sold by Product", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(data, x="Category", y="Price", title="💵 Category-Wise Price Distribution", color="Category")
    st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# 🤖 MACHINE LEARNING MODELS (ENHANCED)
# ==========================================================
elif menu == "🤖 ML Models":
    st.markdown("<h1 style='text-align:center; color:#d35400;'>🤖 Machine Learning Models</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align:center; color:gray;'>Predict trends, discover segments, and analyze pricing patterns</h4>", unsafe_allow_html=True)
    st.write("---")

    tab1, tab2, tab3 = st.tabs(["📏 Linear Regression", "🧩 K-Means Clustering", "🧠 Neural Network (ANN)"])

    # ---------------- LINEAR REGRESSION ----------------
    with tab1:
        st.subheader("📏 Predict Price from Quantity using Linear Regression")
        X = data[['Quantity']]
        y = data['Price']
        model = LinearRegression().fit(X, y)
        y_pred = model.predict(X)
        rmse = sqrt(mean_squared_error(y, y_pred))
        st.metric(label="Root Mean Squared Error (RMSE)", value=f"{rmse:.2f}")

        fig = px.scatter(x=X['Quantity'], y=y, trendline="ols",
                         title="📈 Linear Regression Fit",
                         labels={"x": "Quantity", "y": "Price"},
                         color_discrete_sequence=["#e67e22"])
        st.plotly_chart(fig, use_container_width=True)

        st.info(f"**Equation:** Price = {model.coef_[0]:.2f} × Quantity + {model.intercept_:.2f}")

    # ---------------- K-MEANS CLUSTERING ----------------
    with tab2:
        st.subheader("🧩 Product Segmentation with K-Means")
        num_clusters = st.slider("Select number of clusters (k):", 2, 5, 3)
        X_km = data[['Quantity', 'Price']]
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        data['Cluster'] = kmeans.fit_predict(X_km)

        fig = px.scatter(data, x='Quantity', y='Price', color='Cluster',
                         title=f"🟣 Product Segments (k={num_clusters})",
                         color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)

        st.success("""
        🟢 Cluster 0 — Low price, low sales  
        🔵 Cluster 1 — Medium range  
        🟣 Cluster 2 — High selling products  
        """)

    # ---------------- ANN MODEL ----------------
    with tab3:
        st.subheader("🧠 Predict Price using Artificial Neural Network (ANN)")
        X_ann = np.array(data[['Quantity']])
        y_ann = np.array(data['Price'])
        neurons = st.slider("Number of Neurons per Layer:", 4, 16, 8)
        ann = MLPRegressor(hidden_layer_sizes=(neurons, neurons), max_iter=500, random_state=42)
        ann.fit(X_ann, y_ann)
        pred_ann = ann.predict(X_ann)
        ann_rmse = sqrt(mean_squared_error(y_ann, pred_ann))
        st.metric(label="Neural Network RMSE", value=f"{ann_rmse:.2f}")

        fig = px.line(title="🧩 ANN Actual vs Predicted")
        fig.add_scatter(y=y_ann, mode='lines+markers', name='Actual', line=dict(color='blue'))
        fig.add_scatter(y=pred_ann, mode='lines+markers', name='Predicted', line=dict(color='green'))
        fig.update_layout(xaxis_title="Sample Index", yaxis_title="Price")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("💡 ANN dynamically learns non-linear patterns between Quantity and Price.")

# ==========================================================
# 📅 SALES FORECASTING (EXTRA FEATURE)
# ==========================================================
elif menu == "📅 Sales Forecast":
    st.header("📅 Future Sales Forecasting")
    st.markdown("### Predict upcoming sales trends using linear extrapolation")

    df_forecast = data.groupby("Date")["Revenue"].sum().reset_index()
    model = LinearRegression()
    df_forecast["Days"] = (df_forecast["Date"] - df_forecast["Date"].min()).dt.days
    X = df_forecast[["Days"]]
    y = df_forecast["Revenue"]
    model.fit(X, y)

    # Predict next 7 days
    future_days = np.arange(X["Days"].max() + 1, X["Days"].max() + 8)
    future_preds = model.predict(future_days.reshape(-1, 1))
    future_dates = pd.date_range(df_forecast["Date"].max() + pd.Timedelta(days=1), periods=7)
    forecast_df = pd.DataFrame({"Date": future_dates, "Predicted_Revenue": future_preds})

    fig = px.line(df_forecast, x="Date", y="Revenue", title="📈 Future Revenue Forecast", markers=True)
    fig.add_scatter(x=forecast_df["Date"], y=forecast_df["Predicted_Revenue"], mode="lines+markers", name="Forecast", line=dict(dash="dot", color="green"))
    st.plotly_chart(fig, use_container_width=True)
    st.success("✅ 7-Day Revenue Forecast Generated Successfully!")

# ==========================================================
# ℹ️ ABOUT SECTION
# ==========================================================
elif menu == "ℹ️ About":
    st.header("ℹ️ About This Project")
    st.markdown("""
    **Project Title:** Store Inventory Analysis Dashboard  
    **Developed By:** Parul, Nitika 👩‍💻  
    **Tools Used:** Python, Streamlit, Pandas, NumPy, Plotly, Scikit-learn  
    **Key Features:**
    - Interactive data visualization  
    - Linear Regression, K-Means, ANN models  
    - Revenue forecasting  
    - Organized modern UI with sidebar navigation  

    💡 *A perfect blend of Data Science + Interactive UI!*
    """)
