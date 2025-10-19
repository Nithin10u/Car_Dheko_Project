import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Used Car Price Prediction", layout="centered")

REQUIRED_COLUMNS = [
    "Price", "Kilometers_Driven", "Registration_Year",
    "Mileage", "Engine_Power", "Car_Model", "Fuel_Type", "City"
]

# ---------- Data Loading ----------
@st.cache_data(show_spinner=True)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Ensure numeric columns are numeric
    for col in ["Price", "Kilometers_Driven", "Registration_Year", "Mileage", "Engine_Power"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Basic cleanup: drop rows with missing target or with all feature NaNs
    df = df.dropna(subset=["Price"])
    if df.empty:
        raise ValueError("No rows left after dropping missing target values.")

    return df

# ---------- Model Training ----------
def train_model(data: pd.DataFrame):
    features = ["Kilometers_Driven", "Registration_Year", "Mileage", "Engine_Power"]
    X = data[features]
    y = data["Price"]

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, imputer, mse, r2, features

# ---------- UI ----------
def main():
    st.title("Used Car Price Prediction")

    # Load data
    try:
        data = load_data("cleaned_combined_cars.csv")
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

    # Sidebar: simple model metrics toggle
    with st.sidebar:
        st.header("Model Info")

    # Input controls
    st.subheader("Input Details")

    car_models = (
        data["Car_Model"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    fuel_types = (
        data["Fuel_Type"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    cities = (
        data["City"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    # Sort years numerically (drop NaNs)
    years = (
        data["Registration_Year"]
        .dropna()
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    if not (car_models and fuel_types and cities and years):
        st.error("One or more dropdowns have no options after cleaning the data.")
        st.stop()

    car_model = st.selectbox("Select Car Model", options=car_models, index=0)
    fuel_type = st.selectbox("Select Fuel Type", options=fuel_types, index=0)
    registration_year = st.selectbox("Select Registration Year", options=years, index=len(years)//2)

    engine_power = st.number_input(
        "Engine Power (bhp)",
        min_value=30,
        max_value=1000,
        value=int(np.nan_to_num(data["Engine_Power"].median(), nan=100)),
        step=1,
    )
    kilometers_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=1_000_000,
        value=int(np.nan_to_num(data["Kilometers_Driven"].median(), nan=10_000)),
        step=500,
    )
    city = st.selectbox("Select City", options=cities, index=0)

    # Derive mileage: average for the (model, city, year) slice; otherwise global median
    slice_mask = (
        (data["Car_Model"].astype(str) == str(car_model)) &
        (data["City"].astype(str) == str(city)) &
        (data["Registration_Year"].astype(float) == float(registration_year))
    )
    slice_mileage = data.loc[slice_mask, "Mileage"].dropna()

    if slice_mileage.empty:
        mileage_value = float(np.nan_to_num(data["Mileage"].median(), nan=0.0))
    else:
        mileage_value = float(slice_mileage.mean())

    st.caption(f"Using mileage: **{mileage_value:.2f}** (derived from dataset)")

    # Train model (from cached data)
    model, imputer, mse, r2, features = train_model(data)

    # Prepare input row
    input_df = pd.DataFrame({
        "Kilometers_Driven": [float(kilometers_driven)],
        "Registration_Year": [float(registration_year)],
        "Mileage": [float(mileage_value)],
        "Engine_Power": [float(engine_power)],
    })[features]

    # Impute and predict
    input_imputed = imputer.transform(input_df)
    predicted_price = float(model.predict(input_imputed)[0])

    st.markdown(
        f"<h1 style='text-align:center;color:black;font-size:32px;'><b>"
        f"Predicted Car Price: ₹{predicted_price:,.2f}"
        f"</b></h1>",
        unsafe_allow_html=True,
    )

    with st.expander("Show model metrics"):
        st.write(f"**Test MSE:** {mse:,.2f}")
        st.write(f"**Test R²:** {r2:,.4f}")
        st.caption("Model: Linear Regression with median imputation on numeric features.")

    st.caption("Note: This is a simple baseline model using only numeric features. Consider adding categorical encodings (e.g., one-hot for Fuel_Type/City/Model) for better accuracy.")

if __name__ == "__main__":
    main()
