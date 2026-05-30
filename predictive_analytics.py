import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

np.random.seed(42)

start_date = datetime(2023, 1, 1)
dates = [start_date + timedelta(days=x) for x in range(365)]

base_sales = 50000
trend = np.arange(365) * 100
seasonality = 15000 * np.sin(np.arange(365) * 2 * np.pi / 365)
noise = np.random.normal(0, 3000, 365)
daily_sales = base_sales + trend + seasonality + noise

historical_df = pd.DataFrame({
    'date': dates,
    'day_num': np.arange(365),
    'sales': np.maximum(daily_sales, 20000)
})

train_size = int(len(historical_df) * 0.8)
train_data = historical_df[:train_size]
test_data = historical_df[train_size:]

X_train = train_data[['day_num']].values
y_train = train_data['sales'].values
X_test = test_data[['day_num']].values
y_test = test_data['sales'].values

poly = PolynomialFeatures(degree=3)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)

y_pred_train = model.predict(X_train_poly)
y_pred_test = model.predict(X_test_poly)

rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)

future_days = 90
future_day_nums = np.arange(365, 365 + future_days).reshape(-1, 1)
future_day_nums_poly = poly.transform(future_day_nums)
future_predictions = model.predict(future_day_nums_poly)
future_predictions = np.maximum(future_predictions, 20000)

future_dates = [start_date + timedelta(days=x) for x in range(365, 365 + future_days)]
future_df = pd.DataFrame({
    'date': future_dates,
    'predicted_sales': future_predictions
})

print("\n" + "="*90)
print("PREDICTIVE ANALYTICS MODEL - THIRANEX INTERNSHIP TASK 3")
print("="*90)

print("\nDATASET INFORMATION")
print("-"*90)
print(f"Historical Data Period: {historical_df['date'].min().strftime('%Y-%m-%d')} to {historical_df['date'].max().strftime('%Y-%m-%d')}")
print(f"Total Historical Records: {len(historical_df)}")
print(f"Training Set: {len(train_data)} days (80%)")
print(f"Test Set: {len(test_data)} days (20%)")
print(f"\nSales Statistics (Historical):")
print(f"  Min Daily Sales: Rs {historical_df['sales'].min():,.0f}")
print(f"  Max Daily Sales: Rs {historical_df['sales'].max():,.0f}")
print(f"  Average Daily Sales: Rs {historical_df['sales'].mean():,.0f}")
print(f"  Std Deviation: Rs {historical_df['sales'].std():,.0f}")

print("\n" + "-"*90)
print("MODEL PERFORMANCE")
print("-"*90)
print(f"Model Type: Polynomial Regression (Degree 3)")
print(f"\nTraining Metrics:")
print(f"  RMSE: Rs {rmse_train:,.0f}")
print(f"\nTest Metrics:")
print(f"  RMSE: Rs {rmse_test:,.0f}")
print(f"  MAE: Rs {mae_test:,.0f}")
print(f"  R² Score: {r2_test:.4f}")
print(f"  Accuracy: {r2_test*100:.2f}%")

mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
print(f"  MAPE: {mape:.2f}%")

print("\n" + "-"*90)
print("SAMPLE PREDICTIONS (Test Set - Last 10 Days)")
print("-"*90)
last_10_test = test_data.tail(10).copy()
last_10_test['predicted'] = y_pred_test[-10:]
last_10_test['error'] = np.abs(last_10_test['sales'] - last_10_test['predicted'])
last_10_test['error_pct'] = (last_10_test['error'] / last_10_test['sales'] * 100).round(2)

for idx, row in last_10_test.iterrows():
    print(f"{row['date'].strftime('%Y-%m-%d')} | Actual: Rs {row['sales']:>10,.0f} | Predicted: Rs {row['predicted']:>10,.0f} | Error: {row['error_pct']:>6.2f}%")

print("\n" + "-"*90)
print("FUTURE FORECAST (Next 90 Days)")
print("-"*90)
print(f"Forecast Period: {future_df['date'].min().strftime('%Y-%m-%d')} to {future_df['date'].max().strftime('%Y-%m-%d')}")
print(f"\nForecast Statistics:")
print(f"  Min Predicted Sales: Rs {future_predictions.min():,.0f}")
print(f"  Max Predicted Sales: Rs {future_predictions.max():,.0f}")
print(f"  Average Predicted Sales: Rs {future_predictions.mean():,.0f}")

print(f"\nWeekly Forecast Summary:")
for week in range(0, 12):
    week_data = future_df.iloc[week*7:(week+1)*7]
    if len(week_data) > 0:
        avg_pred = week_data['predicted_sales'].mean()
        total_pred = week_data['predicted_sales'].sum()
        print(f"  Week {week+1} (Days {week*7+1} to {(week+1)*7}): Daily Avg Rs {avg_pred:,.0f} | Weekly Total: Rs {total_pred:,.0f}")

historical_df.to_csv('historical_sales.csv', index=False)
test_data_copy = test_data.copy()
test_data_copy['predicted'] = y_pred_test
test_data_copy.to_csv('test_predictions.csv', index=False)
future_df.to_csv('future_forecast.csv', index=False)

print("\n✓ Historical data saved to: historical_sales.csv")
print("✓ Test predictions saved to: test_predictions.csv")
print("✓ Future forecast saved to: future_forecast.csv")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Sales Forecasting Model - Predictive Analytics', fontsize=16, fontweight='bold')

ax = axes[0, 0]
ax.plot(train_data['date'], y_train, label='Actual (Train)', linewidth=2, color='#2ecc71')
ax.plot(train_data['date'], y_pred_train, label='Predicted (Train)', linewidth=2, linestyle='--', color='#f39c12', alpha=0.8)
ax.set_title('Training Set - Actual vs Predicted', fontsize=12, fontweight='bold')
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Sales (Rs)', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)

ax = axes[0, 1]
ax.plot(test_data['date'], y_test, label='Actual (Test)', linewidth=2, color='#3498db')
ax.plot(test_data['date'], y_pred_test, label='Predicted (Test)', linewidth=2, linestyle='--', color='#e74c3c', alpha=0.8)
ax.set_title('Test Set - Actual vs Predicted', fontsize=12, fontweight='bold')
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Sales (Rs)', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)

ax = axes[1, 0]
ax.plot(historical_df['date'], historical_df['sales'], label='Historical Sales', linewidth=2.5, color='#9b59b6')
ax.plot(future_df['date'], future_df['predicted_sales'], label='Forecast (90 Days)', linewidth=2.5, linestyle='--', color='#e67e22')
ax.axvline(x=historical_df['date'].iloc[-1], color='red', linestyle=':', linewidth=2, label='Forecast Start')
ax.set_title('Historical Data + Future Forecast', fontsize=12, fontweight='bold')
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Sales (Rs)', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)

ax = axes[1, 1]
residuals = y_test - y_pred_test
ax.scatter(y_pred_test, residuals, alpha=0.6, s=50, color='#1abc9c', edgecolors='black', linewidth=0.5)
ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
ax.set_title('Residual Plot (Test Set)', fontsize=12, fontweight='bold')
ax.set_xlabel('Predicted Sales (Rs)', fontsize=11)
ax.set_ylabel('Residuals (Rs)', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('forecast_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved to: forecast_analysis.png")

print("\n" + "="*90)
print("TASK 3 COMPLETE - Predictive analytics model trained and forecast generated!")
print("="*90 + "\n")
