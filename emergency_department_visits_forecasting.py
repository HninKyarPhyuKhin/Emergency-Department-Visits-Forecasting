# -*- coding: utf-8 -*-


!pip install prophet
!pip install huggingface_hub

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from huggingface_hub import InferenceClient
warnings.filterwarnings('ignore')

#Loading Dataset
df = pd.read_csv('/Estimates_of_Emergency_Department_Visits_in_the_United_States_from_2016-2022.csv')
print('Shape:', df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
df.head()

#Understanding the data
print("Column names:", df.columns.tolist())
print("\nYear range:", df['Year'].unique())
print("\nMeasure types:", df['Measure Type'].unique())
print("\nGroups:", df['Group'].unique())
print("\nSubgroups:", df['Subgroup'].unique())
print("\nEstimate Type:", df['Estimate Type'].unique())
print("\nMissing values:\n", df.isnull().sum())

#Data preprocessing
# Filter to Visit count only (not rates)
df_clean = df[df['Estimate Type'] == 'Visit count'].copy()

# Filter to Total visits across all diagnoses
df_total = df_clean[
    (df_clean['Group'] == 'Total') &
    (df_clean['Subgroup'] == 'All visits') &
    (df_clean['Measure'] == 'All diagnoses')
].copy()

# Filter by age group for subgroup forecasting
df_age = df_clean[
    (df_clean['Group'] == 'By age') &
    (df_clean['Measure'] == 'All diagnoses')
].copy()

# Filter by sex
df_sex = df_clean[
    (df_clean['Group'] == 'By sex') &
    (df_clean['Measure'] == 'All diagnoses')
].copy()

print("Total visits shape:", df_total.shape)
print("Age group shape:", df_age.shape)
print("Sex group shape:", df_sex.shape)
print("\nTotal visits by year:")
print(df_total[['Year', 'Estimate']])

# Prepare data for Prophet
df_prophet = df_total[['Year', 'Estimate']].copy()
df_prophet.columns = ['ds', 'y']
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%Y')
df_prophet['y'] = df_prophet['y'] / 1_000_000

# Add floor and cap
df_prophet['floor'] = 100  # minimum realistic ER visits
df_prophet['cap'] = 300    # maximum realistic ER visits

# Initialize Prophet with logistic growth to respect floor/cap
model = Prophet(
    growth='logistic',
    yearly_seasonality=False,
    weekly_seasonality=False,
    daily_seasonality=False,
    interval_width=0.95,
    changepoint_prior_scale=0.3
)

model.fit(df_prophet)

# Forecast to 2030
future = model.make_future_dataframe(periods=8, freq='YS')
future['floor'] = 100
future['cap'] = 300

forecast = model.predict(future)

print("Forecast results 2023-2030:")
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(8))

#Visualization
fig, ax = plt.subplots(figsize=(14, 6))

# Plot actual values
ax.plot(df_prophet['ds'], df_prophet['y'],
        'o-', color='#00C853', linewidth=2.5,
        markersize=8, label='Actual Visits', zorder=5)

# Plot forecast
forecast_future = forecast[forecast['ds'] > '2022-01-01']
ax.plot(forecast_future['ds'], forecast_future['yhat'],
        's--', color='#4B9FE1', linewidth=2.5,
        markersize=8, label='Forecasted Visits', zorder=5)

# Confidence interval
ax.fill_between(forecast_future['ds'],
                forecast_future['yhat_lower'],
                forecast_future['yhat_upper'],
                alpha=0.2, color='#4B9FE1', label='95% Confidence Interval')

# Vertical line separating actual vs forecast
ax.axvline(x=pd.Timestamp('2022-06-01'),
           color='white', linestyle=':', linewidth=1.5, alpha=0.5)
ax.text(pd.Timestamp('2022-07-01'), 105, 'Forecast →',
        color='white', fontsize=9, alpha=0.7)

# COVID annotation
ax.annotate('COVID-19\nImpact',
            xy=(pd.Timestamp('2020-01-01'), 131.3),
            xytext=(pd.Timestamp('2017-06-01'), 118),
            fontsize=10, color='#FF4444',
            arrowprops=dict(arrowstyle='->', color='#FF4444'))

# 2030 forecast label
ax.annotate('168M by 2030',
            xy=(pd.Timestamp('2030-01-01'), 168.3),
            xytext=(pd.Timestamp('2028-01-01'), 175),
            fontsize=10, color='#4B9FE1',
            arrowprops=dict(arrowstyle='->', color='#4B9FE1'))

# Styling
ax.set_facecolor('#0D1117')
fig.patch.set_facecolor('#0D1117')
ax.set_title('US Emergency Room Visit Forecast (2016-2030)',
             color='white', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Year', color='white', fontsize=12)
ax.set_ylabel('ER Visits (Millions)', color='white', fontsize=12)
ax.tick_params(colors='white')
ax.spines['bottom'].set_color('#4B9FE1')
ax.spines['left'].set_color('#4B9FE1')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(facecolor='#1C2333', labelcolor='white', fontsize=10)
ax.grid(axis='y', color='#1C2333', linewidth=0.8)
ax.set_ylim(95, 200)

plt.tight_layout()
plt.savefig('er_forecast_2030.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.show()

#Result comparison Prophet Vs ARIMA

y = df_prophet['y'].values  # actual values in millions
years = df_prophet['ds'].dt.year.values

# ─────────────────────────────────────────
# ARIMA MODEL
# ─────────────────────────────────────────
# p=2 (autoregressive), d=1 (differencing), q=1 (moving average)
arima_model = ARIMA(y, order=(2, 1, 1))
arima_result = arima_model.fit()

# Forecast 7 years ahead (2023-2030)
arima_forecast = arima_result.forecast(steps=8)
arima_conf = arima_result.get_forecast(steps=8).conf_int(alpha=0.05)

print("ARIMA Forecast 2023-2030:")
forecast_years = list(range(2023, 2031))
for yr, val, low, high in zip(forecast_years,
                               arima_forecast,
                               arima_conf[:, 0],
                               arima_conf[:, 1]):
    print(f"{yr}: {val:.1f}M  (95% CI: {low:.1f}M — {high:.1f}M)")

# ─────────────────────────────────────────
# PROPHET FORECAST (already done)
# ─────────────────────────────────────────
prophet_future = forecast[forecast['ds'] > '2022-01-01'][['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
print("\nProphet Forecast 2023-2030:")
for _, row in prophet_future.iterrows():
    print(f"{row['ds'].year}: {row['yhat']:.1f}M  (95% CI: {row['yhat_lower']:.1f}M — {row['yhat_upper']:.1f}M)")

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor('#0D1117')
ax.set_facecolor('#0D1117')

forecast_years_dt = [pd.Timestamp(f'{y}-01-01') for y in range(2023, 2031)]

# Actual data
ax.plot(df_prophet['ds'], df_prophet['y'],
        'o-', color='#00C853', linewidth=2.5,
        markersize=8, label='Actual Visits', zorder=5)

# Prophet forecast
ax.plot(forecast_years_dt, prophet_future['yhat'].values,
        's--', color='#4B9FE1', linewidth=2.5,
        markersize=8, label='Prophet Forecast', zorder=5)
ax.fill_between(forecast_years_dt,
                prophet_future['yhat_lower'].values,
                prophet_future['yhat_upper'].values,
                alpha=0.15, color='#4B9FE1')

# ARIMA forecast
ax.plot(forecast_years_dt, arima_forecast,
        '^--', color='#FFA500', linewidth=2.5,
        markersize=8, label='ARIMA Forecast', zorder=5)
ax.fill_between(forecast_years_dt,
                arima_conf[:, 0],
                arima_conf[:, 1],
                alpha=0.15, color='#FFA500')

# Divider line
ax.axvline(x=pd.Timestamp('2022-06-01'),
           color='white', linestyle=':', linewidth=1.5, alpha=0.5)
ax.text(pd.Timestamp('2022-07-01'), 122, 'Forecast →',
        color='white', fontsize=9, alpha=0.7)

# COVID annotation
ax.annotate('COVID-19 Impact',
            xy=(pd.Timestamp('2020-01-01'), 131.3),
            xytext=(pd.Timestamp('2017-06-01'), 122),
            fontsize=10, color='#FF4444',
            arrowprops=dict(arrowstyle='->', color='#FF4444'))

# Styling
ax.set_title('ER Visit Forecast 2023-2030: Prophet vs ARIMA',
             color='white', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Year', color='white', fontsize=12)
ax.set_ylabel('ER Visits (Millions)', color='white', fontsize=12)
ax.tick_params(colors='white')
ax.spines['bottom'].set_color('#4B9FE1')
ax.spines['left'].set_color('#4B9FE1')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(facecolor='#1C2333', labelcolor='white', fontsize=10)
ax.grid(axis='y', color='#1C2333', linewidth=0.8)
ax.set_ylim(115, 200)

plt.tight_layout()
plt.savefig('er_forecast_comparison.png', dpi=150,
            bbox_inches='tight', facecolor='#0D1117')
plt.show()

# Evaluate both models on historical data (in-sample)
prophet_fitted = forecast[forecast['ds'] <= '2022-01-01']['yhat'].values
arima_fitted = arima_result.fittedvalues

actual = df_prophet['y'].values

# Metrics for Prophet
prophet_mae = mean_absolute_error(actual, prophet_fitted)
prophet_rmse = np.sqrt(mean_squared_error(actual, prophet_fitted))
prophet_mape = np.mean(np.abs((actual - prophet_fitted) / actual)) * 100

# Metrics for ARIMA
arima_mae = mean_absolute_error(actual[1:], arima_fitted[1:])
arima_rmse = np.sqrt(mean_squared_error(actual[1:], arima_fitted[1:]))
arima_mape = np.mean(np.abs((actual[1:] - arima_fitted[1:]) / actual[1:])) * 100

print("=" * 40)
print("MODEL COMPARISON METRICS")
print("=" * 40)
print(f"{'Metric':<12} {'Prophet':>10} {'ARIMA':>10}")
print("-" * 40)
print(f"{'MAE':<12} {prophet_mae:>10.2f} {arima_mae:>10.2f}")
print(f"{'RMSE':<12} {prophet_rmse:>10.2f} {arima_rmse:>10.2f}")
print(f"{'MAPE':<12} {prophet_mape:>10.2f}% {arima_mape:>10.2f}%")
print("=" * 40)

#LLM narrative generation
hf_token = os.environ.get("HF_TOKEN")

# Initialize client
client = InferenceClient(
    model="Qwen/Qwen2.5-7B-Instruct", 
    token=hf_token #replace your_token_here
)

# Prepare forecast summary
forecast_summary = {
    "historical": {
        "2016": 145.6, "2017": 139.0, "2018": 130.0,
        "2019": 150.7, "2020": 131.3, "2021": 139.8, "2022": 155.4
    },
    "prophet_forecast": {
        "2023": 150.3, "2024": 152.7, "2025": 155.1,
        "2026": 157.6, "2027": 160.2, "2028": 162.9,
        "2029": 165.6, "2030": 168.3
    },
    "arima_forecast": {
        "2023": 130.1, "2024": 148.8, "2025": 148.5,
        "2026": 130.6, "2027": 155.0, "2028": 139.7,
        "2029": 136.3, "2030": 155.9
    },
    "model_metrics": {
        "Prophet MAPE": "5.66%",
        "ARIMA MAPE": "4.05%",
        "recommended_model": "Prophet for long-term planning"
    },
    "covid_drop": "13% drop in 2020",
    "post_covid_growth": "18% recovery by 2022"
}

# Generate narrative
response = client.chat_completion(
    messages=[
        {
            "role": "system",
            "content": "You are a senior healthcare data analyst presenting findings to hospital administrators."
        },
        {
            "role": "user",
            "content": f"""Based on this US Emergency Room visit forecast data (visits in millions):
{json.dumps(forecast_summary, indent=2)}

Write a professional executive summary with exactly 3 paragraphs:

Paragraph 1 — Historical trend: Describe 2016-2022 patterns including COVID-19 impact with specific numbers.
Paragraph 2 — Forecast outlook: Explain Prophet vs ARIMA results and why Prophet is recommended for long-term planning.
Paragraph 3 — Recommendations: Give 3 specific actionable recommendations for hospital administrators based on the forecast.

Be concise, professional, and use specific numbers from the data."""
}
    ],
    max_tokens=600,
    temperature=0.7
)

print("=== AI GENERATED EXECUTIVE SUMMARY backed by Qwen ===\n")
print(response.choices[0].message.content)