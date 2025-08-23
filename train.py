import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
from utils import preprocess_training_data

# Load dataset
df = pd.read_csv("data/house_prices.csv")

# Preprocess
X, y = preprocess_training_data(df)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/house_price_model.pkl")
print("✅ Model trained and saved!")
