import os, json, hashlib, uuid, datetime
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px


st.set_page_config(page_title="Real Estate Price Estimator", layout="wide")

def _authenticate() -> bool:
    required = st.secrets.get("APP_PASSWORD", None)

    # If no password set, allow access
    if not required:
        st.sidebar.info("🔓 No APP_PASSWORD set. App is public.")
        return True

    # Already authenticated this session
    if st.session_state.get("auth_ok"):
        return True

    # Show prompt both in sidebar and on main page until unlocked
    with st.sidebar:
        st.write("🔐 Please enter the app password")
        pwd_side = st.text_input("Password", type="password", key="pwd_side")
        if st.button("Unlock", key="unlock_side"):
            if pwd_side == required:
                st.session_state["auth_ok"] = True
                st.experimental_rerun()  # refresh app with widgets hidden
            else:
                st.error("Incorrect password")

    st.info("🔐 App is locked. Enter password to continue.")
    pwd_main = st.text_input("Password", type="password", key="pwd_main")
    if st.button("Unlock", key="unlock_main"):
        if pwd_main == required:
            st.session_state["auth_ok"] = True
            st.experimental_rerun()
        else:
            st.error("Incorrect password")

    return False

if not _authenticate():
    st.stop()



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

# ---- Monitoring / Logging setup ----
LOGS_DIR = "logs"
LOG_FILE = os.path.join(LOGS_DIR, "predictions.csv")
os.makedirs(LOGS_DIR, exist_ok=True)

# Create an anonymous, stable ID for this session
if "client_id" not in st.session_state:
    st.session_state["client_id"] = hashlib.sha256(uuid.uuid4().hex.encode()).hexdigest()[:12]

def log_prediction(payload: dict):
    """Append a one-line CSV record for monitoring & maintenance."""
    row = {
        "ts": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "client_id": st.session_state["client_id"],
        **payload,
    }
    # Append CSV header if file doesn't exist
    header_needed = not os.path.exists(LOG_FILE)
    import csv
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if header_needed:
            writer.writeheader()
        writer.writerow(row)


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

        # Log the successful prediction
        log_prediction({
            "GrLivArea": gr_liv_area,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "Neighborhood": neighborhood,
            "pred_price": float(y_hat),
        })

        st.success(f"Estimated Sale Price: **${y_hat:,.0f}**")
         # Load RMSE from metrics.json for context
        try:
            metrics_path = os.path.join("models", "metrics.json")
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
            rmse = metrics.get("rmse")
            if rmse:
                st.caption(f"⚖️ Model RMSE: ±${rmse:,.0f}. Predictions may vary within this margin.")
        except Exception as e:
            st.caption("⚠️ Model accuracy metrics unavailable.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.markdown("## 📊 Descriptive Analytics")

# Try to auto-load Kaggle data from repo; else let user upload
df = None
default_data_path = "data/train.csv"
if os.path.exists(default_data_path):
    try:
        df = pd.read_csv(default_data_path)
    except Exception as e:
        st.warning(f"Found {default_data_path} but could not read it: {e}")

if df is None:
    st.info("Upload Kaggle `train.csv` to enable charts (not required for predictions).")
    up = st.file_uploader("Upload Kaggle train.csv", type=["csv"], key="eda_uploader")
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read uploaded CSV: {e}")

if df is not None:
    # Ensure needed columns exist
    needed_cols = {"SalePrice","GrLivArea","Neighborhood"}
    missing = needed_cols - set(df.columns)
    if missing:
        st.error(f"Dataset is missing required columns for charts: {sorted(missing)}")
    else:
        # Clean minimal
        dfx = df.copy()
        dfx = dfx.dropna(subset=["SalePrice","GrLivArea"])
        dfx["Neighborhood"] = dfx["Neighborhood"].astype(str)

        # 1) Histogram of SalePrice
        st.markdown("### 1) Sale Price Distribution")
        fig_hist = px.histogram(dfx, x="SalePrice", nbins=50, title="Sale Price Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)

        # 2) Scatter GrLivArea vs SalePrice
        st.markdown("### 2) Living Area vs. Sale Price")
        fig_scatter = px.scatter(
            dfx, x="GrLivArea", y="SalePrice",
            opacity=0.6, title="GrLivArea vs. SalePrice",
            hover_data=["Neighborhood"]
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # 3) Bar: Average price by Neighborhood (Top 12)
        st.markdown("### 3) Average Sale Price by Neighborhood (Top 12)")
        avg_by_nbhd = (
            dfx.groupby("Neighborhood", as_index=False)["SalePrice"]
               .mean()
               .sort_values("SalePrice", ascending=False)
               .head(12)
        )
        fig_bar = px.bar(avg_by_nbhd, x="Neighborhood", y="SalePrice", title="Top Neighborhoods by Average Price")
        st.plotly_chart(fig_bar, use_container_width=True)

# Show metrics if we saved them during training
st.markdown("---")
st.markdown("## ✅ Model Metrics")
metrics_path = os.path.join(MODELS_DIR, "metrics.json")
if os.path.exists(metrics_path):
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
        st.json(metrics)
    except Exception as e:
        st.warning(f"Found metrics.json but could not read it: {e}")
else:
    st.info("No metrics.json found. Run `python3 train.py` locally to generate metrics.")

st.markdown("---")
st.markdown("## 🛠️ Monitoring & Maintenance")
with st.expander("View recent prediction logs"):
    if os.path.exists(LOG_FILE):
        try:
            logs_df = pd.read_csv(LOG_FILE)
            st.dataframe(logs_df.tail(25), use_container_width=True)
            st.download_button(
                "Download full log CSV",
                data=logs_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.warning(f"Could not read logs: {e}")
    else:
        st.info("No predictions logged yet.")

