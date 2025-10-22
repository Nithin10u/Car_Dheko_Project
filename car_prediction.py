import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# ----------------------------
# Load the dataset
# ----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_combined_cars.csv')
    # One-hot encode Fuel_Type
    df_encoded = pd.get_dummies(df, columns=['Fuel_Type'], drop_first=True)
    return df_encoded

# ----------------------------
# Train the model
# ----------------------------
@st.cache_resource
def train_model(data):
    # Define features and target
    features = ['Kilometers_Driven', 'Registration_Year', 'Mileage', 'Engine_Power']
    # Include fuel type columns automatically
    fuel_cols = [col for col in data.columns if col.startswith('Fuel_Type_')]
    features.extend(fuel_cols)
    
    X = data[features]
    y = data['Price']
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, imputer, mse, r2, features

# ----------------------------
# Streamlit App
# ----------------------------
def main():
    st.title("Used Car Price Prediction")
    
    # Load data
    data_encoded = load_data()
    original_data = pd.read_csv('cleaned_combined_cars.csv')  # For dropdowns like Car_Model, City
    
    st.subheader("Input Details")
    car_make = st.selectbox("Select Car Make", options=original_data['Car_Model'].unique())
    fuel_type = st.selectbox("Select Fuel Type", options=original_data['Fuel_Type'].unique())
    registration_year = st.selectbox("Select Registration Year", options=original_data['Registration_Year'].unique())
    engine_power = st.number_input("Engine Power (in bhp)", min_value=30, max_value=500, value=100)
    kilometers_driven = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=10000)
    city = st.selectbox("Select City", options=original_data['City'].unique())
    
    # Calculate mileage
    mileage_series = original_data.loc[
        (original_data['Car_Model'] == car_make) &
        (original_data['City'] == city) &
        (original_data['Registration_Year'] == registration_year), 'Mileage'
    ]
    mileage = mileage_series.mean() if not mileage_series.empty else original_data['Mileage'].median()
    
    # Train model
    model, imputer, mse, r2, features = train_model(data_encoded)
    
    # Prepare input data with fuel type one-hot encoding
    input_data = pd.DataFrame({
        'Kilometers_Driven': [kilometers_driven],
        'Registration_Year': [registration_year],
        'Engine_Power': [engine_power],
        'Mileage': [mileage]
    })
    
    # Add fuel type columns (one-hot)
    fuel_cols = [col for col in features if col.startswith('Fuel_Type_')]
    for col in fuel_cols:
        input_data[col] = 1 if col == f'Fuel_Type_{fuel_type}' else 0
    
    # Ensure column order
    input_data = input_data[features]
    
    # Impute missing values
    input_data_imputed = imputer.transform(input_data)
    
    # Predict
    predicted_price = model.predict(input_data_imputed)[0]
    
    # Display result
    st.markdown(
        f"<h1 style='text-align: center; color: white; font-size: 32px;'><b>Predicted Car Price: ₹{predicted_price:,.2f}</b></h1>",
        unsafe_allow_html=True
    )
    
    # Optional: show model metrics
    st.write(f"Model MSE: {mse:,.2f}, R²: {r2:.2f}")

if __name__ == "__main__":
    main()
