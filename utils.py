import pandas as pd
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(handle_unknown="ignore")

def preprocess_training_data(df):
    # Features & target
    X = df[["sqft", "bedrooms", "bathrooms", "location"]]
    y = df["price"]

    # One-hot encode categorical
    X_encoded = pd.get_dummies(X, columns=["location"])
    return X_encoded, y

def preprocess_input(df):
    # Match training preprocessing
    return pd.get_dummies(df, columns=["location"])
