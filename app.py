import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="DemandCast", page_icon="📈")
st.title("📈 DemandCast - AI Demand Forecasting")
st.write("Past sales nodi, mundeena demand predict madutthe!")

# --- 1. DATA CREATE (Demo Data) ---
# Real project li Kaggle CSV use madthivi, eega demo ge data create madthini
np.random.seed(42)
dates = pd.date_range(start="2024-01-01", periods=120, freq="D")
sales = []
for i, d in enumerate(dates):
    base = 100 + i*0.5  # Trend - day by day sales jasti
    weekend = 40 if d.weekday() >= 5 else 0
    festival = 80 if d.month == 10 else 0 # Festival effect
    noise = np.random.randint(-10, 10)
    sales.append(base + weekend + festival + noise)

df = pd.DataFrame({"Date": dates, "Sales": sales})
df["Day"] = np.arange(len(df))
df["Weekend"] = df["Date"].dt.weekday >= 5
df["Weekend"] = df["Weekend"].astype(int)
df["Festival"] = (df["Date"].dt.month == 10).astype(int)

# --- 2. SIDEBAR - USER INPUT ---
st.sidebar.header("Settings")
festival_week = st.sidebar.checkbox("Festival Week? (Deepavali)", value=False)
future_days = st.sidebar.slider("Mundeena eshtu dina predict madbeku?", 7, 30, 14)
product = st.sidebar.selectbox("Product", ["Milk", "Rice", "Sweets", "Oil"])

# --- 3. MODEL TRAINING ---
X = df[["Day", "Weekend", "Festival"]]
y = df["Sales"]
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Accuracy check
pred_train = model.predict(X)
mae = mean_absolute_error(y, pred_train)
st.success(f"Model Accuracy: MAE = {mae:.2f} (Average {mae:.0f} items ashte tappagutthe)")

# --- 4. FUTURE PREDICTION ---
last_day = df["Day"].max()
future_dates = pd.date_range(start=df["Date"].max() + pd.Timedelta(days=1), periods=future_days, freq="D")
future_df = pd.DataFrame({"Date": future_dates})
future_df["Day"] = np.arange(last_day+1, last_day+1+future_days)
future_df["Weekend"] = (future_df["Date"].dt.weekday >= 5).astype(int)
future_df["Festival"] = 1 if festival_week else 0

future_df["Predicted_Sales"] = model.predict(future_df[["Day", "Weekend", "Festival"]])

# --- 5. GRAPH ---
st.subheader(f"{product} - Past vs Future Sales")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["Date"], df["Sales"], label="Past Sales (Blue)", color="blue")
ax.plot(future_df["Date"], future_df["Predicted_Sales"], label="Future Prediction (Red)", color="red", linestyle="--")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.legend()
ax.grid(True)
st.pyplot(fig)

# --- 6. TABLE + RECOMMENDATION ---
st.subheader("Future Prediction Table")
st.dataframe(future_df[["Date", "Predicted_Sales"]])

total = future_df["Predicted_Sales"].sum()
st.warning(f"💡 Recommendation: Mundeena {future_days} dina ge neenu {int(total)} units **{product}** stock itkobeku!")
st.info("Viva Point: Nanu RandomForest use madidini, adu past trend + weekend + festival ella consider madutthe.")