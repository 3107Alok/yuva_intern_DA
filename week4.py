import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ==========================================================
# Week 4 Task: Predictive Modeling and Optimization in Logistics
# ==========================================================

print("--- Step 1: Problem Definition and Data Simulation ---")
# Simulating a logistics dataset
# Features: distance_km, weight_kg, shipping_mode, weather_conditions, traffic_index
# Target: delivery_time_days
np.random.seed(42)
n_samples = 5000

distance_km = np.random.uniform(50, 3000, n_samples)
weight_kg = np.random.uniform(1, 500, n_samples)

shipping_modes = ['Standard', 'Express', 'Same-Day']
shipping_mode = np.random.choice(shipping_modes, n_samples, p=[0.6, 0.3, 0.1])

weather_conditions = ['Clear', 'Rain', 'Snow', 'Storm']
weather = np.random.choice(weather_conditions, n_samples, p=[0.7, 0.15, 0.1, 0.05])

traffic_index = np.random.uniform(1, 10, n_samples) # 1 = low, 10 = high traffic

# Generate realistic delivery times based on features
base_time = distance_km / 500  # Base assumption: 500km per day

mode_multiplier = {'Standard': 1.0, 'Express': 0.6, 'Same-Day': 0.2}
weather_penalty = {'Clear': 0, 'Rain': 0.5, 'Snow': 1.5, 'Storm': 2.5}

delivery_time_days = (
    base_time * [mode_multiplier[m] for m in shipping_mode] +
    [weather_penalty[w] for w in weather] +
    (traffic_index * 0.1) + 
    np.random.normal(0, 0.5, n_samples) # Random noise
)

# Ensure no negative delivery times
delivery_time_days = np.clip(delivery_time_days, 0.1, None)

df = pd.DataFrame({
    'distance_km': distance_km,
    'weight_kg': weight_kg,
    'shipping_mode': shipping_mode,
    'weather': weather,
    'traffic_index': traffic_index,
    'delivery_time_days': delivery_time_days
})

print("Dataset simulated successfully. Shape:", df.shape)
print(df.head())

print("\n--- Step 2: Model Selection and Implementation ---")
# Encoding categorical variables
le_mode = LabelEncoder()
df['shipping_mode_encoded'] = le_mode.fit_transform(df['shipping_mode'])

le_weather = LabelEncoder()
df['weather_encoded'] = le_weather.fit_transform(df['weather'])

X = df[['distance_km', 'weight_kg', 'shipping_mode_encoded', 'weather_encoded', 'traffic_index']]
y = df['delivery_time_days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Using Random Forest Regressor due to its ability to handle non-linear relationships
# and complex interactions between variables like weather and shipping modes.
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Random Forest Regressor trained successfully.")

print("\n--- Step 3: Evaluation and Validation ---")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f} days")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} days")
print(f"R-squared (R2): {r2:.2f}")

# Feature importance analysis
feature_importances = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
feature_importances = feature_importances.sort_values(by='Importance', ascending=False)
print("\nFeature Importances:")
print(feature_importances)

print("\n--- Step 4: Optimization Strategies ---")
# Example Optimization: Dynamic Shipping Mode Allocation
# Suppose we have a new order: 1500 km, 50 kg, Clear weather, Traffic index 5.
# We want to find the cheapest mode that meets a 3-day SLA (Service Level Agreement).

new_order = {
    'distance_km': 1500,
    'weight_kg': 50,
    'weather_encoded': le_weather.transform(['Clear'])[0],
    'traffic_index': 5
}

sla_days = 3.0
print(f"Optimization Scenario: Deliver a package (1500km, Clear weather, Traffic=5) within {sla_days} days.")

best_mode = None
for mode in ['Standard', 'Express', 'Same-Day']:
    mode_encoded = le_mode.transform([mode])[0]
    
    # Prepare input for prediction
    input_features = pd.DataFrame([{**new_order, 'shipping_mode_encoded': mode_encoded}])
    
    # Predict delivery time
    predicted_time = model.predict(input_features)[0]
    print(f" - Predicted time for {mode}: {predicted_time:.2f} days")
    
    if predicted_time <= sla_days and best_mode is None:
        best_mode = mode # We pick the first one that satisfies the SLA (assuming ordering by cost: Standard < Express < Same-Day)
        # Note: In a real scenario, we would sort by cost. 
        # Since 'Standard' is checked first, if it passes, it's chosen. 

if best_mode:
    print(f">> Recommended Optimization: Use '{best_mode}' shipping mode to meet the SLA at the lowest cost.")
else:
    print(">> Recommendation: SLA cannot be met with current parameters. Expedite operations or renegotiate SLA.")

print("\nTask completed successfully.")
