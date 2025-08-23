import os, json
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Real Estate Price Estimator", layout="wide")
st.title("🏡 Real Estate Price Estimator")
st.write("Predict house prices using a Random Forest trained on the Kaggle House Prices dataset.")

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "house_price_model.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "features.json")

# --- Load artifacts (model + encoder + feature column order) ---
model = None
encoder = None
feature_cols = None

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run `python3 train.py` first to create models/house_price_model.pkl.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

try:
    encoder = joblib.load(ENCODER_PATH)
except Exception as e:
    st.error(f"Could not load encoder: {e}")
    st.stop()

try:
    with open(FEATURES_PATH) as f:
        feature_cols = json.load(f)
except Exception as e:
    st.error(f"Could not read feature metadata: {e}")
    st.stop()

st.markdown("### Enter property details (Kaggle column names)")
# NOTE: These names must match the training script (GrLivArea, BedroomAbvGr, FullBath, Neighborhood)
col1, col2, col3 = st.columns(3)
with col1:
    gr_liv_area = st.number_input("GrLivArea (Above-ground living area, sqft)", min_value=200, value=1500, step=10)
with col2:
    bedrooms = st.number_input("BedroomAbvGr (Bedrooms above grade)", min_value=0, value=3, step=1)
with col3:
    full_bath = st.number_input("FullBath (Full bathrooms)", min_value=0, value=2, step=1)

# Neighborhood values need to be one from the Kaggle dataset categories used during training.
# We can recover the categories directly from the fitted encoder:
try:
    # sklearn >= 1.0 uses categories_ attribute; it's a list [array_of_neighborhoods]
    encoder_neighborhoods = list(encoder.categories_[0])
except Exception:
    # Fallback to a reasonable small list if encoder categories aren't accessible
    encoder_neighborhoods = ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "Gilbert", "NridgHt", "Sawyer"]

neighborhood = st.selectbox("Neighborhood", sorted(encoder_neighborhoods))

if st.button("Predict Price"):
    # Build a one-row DataFrame with Kaggle-native column names
    input_df = pd.DataFrame([{
        "GrLivArea": gr_liv_area,
        "BedroomAbvGr": bedrooms,
        "FullBath": full_bath,
        "Neighborhood": neighborhood
    }])

    # Numeric features
    X_num = input_df[["GrLivArea", "BedroomAbvGr", "FullBath"]].astype(float)

    # Categorical -> use the SAME encoder from training
    X_cat = encoder.transform(input_df[["Neighborhood"]].astype(str))
    # Concatenate numeric + encoded cat
    X_predict = np.hstack([X_num.values, X_cat])

    # Ensure the final array matches training feature count/order
    # (When using OneHotEncoder with handle_unknown="ignore", transform() produces columns in the same order
    #  as encoder.get_feature_names_out(["Neighborhood"]). We concatenated numeric in the same order too, so
    #  this already aligns with the 'feature_cols' saved by train.py.)
    try:
        y_hat = model.predict(X_predict)[0]
        st.success(f"Estimated Sale Price: **${y_hat:,.0f}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
