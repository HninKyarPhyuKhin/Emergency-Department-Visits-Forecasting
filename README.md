US Emergency Department Vist Forecasting

An end-to-end time-series forecasting project that predicts US Emergency Room demand through 2030 using Prophet and ARIMA models backed by AI-generated executive insights powered by Qwen 2.5-7B. 

Problem statement

US Emergency Department are facing a growing capacity crisis. With an aging population, rising chronic disease rates and post-pandemic surges, hospital administrators struggle to plan staffing and resources effectively without reliable demand forecasts. This project addresses that gap by forecasting national ER visit volumes through 2030 comparing two forecasting approaches- Prophet and ARIMA - to identify the most suitable model for long-term hospital capacity planning. 

Notable findings
- ARIMA captures short-term volatility better (MAPE: 4.05%) but produces unrealistic zigzag forecasts for long-term planning
- Prophet appears to be more realistic and recommended for hospital capacity planning due to its stable long-term trajectory.

Model Comparison

| Metric | Prophet | ARIMA |
|--------|---------|-------|
| MAE | 7.95 | 5.59 |
| RMSE | 8.58 | 6.76 |
| MAPE | 5.66% | 4.05% |
| Long-term stability |  Smooth & stable |  Volatile zigzag |
| Recommended for | Strategic planning | Short-term anomaly detection |

 Final verdict: ARIMA wins on historical fit but Prophet wins on forecast reliability — making it the better choice for multi-year hospital resource planning.
