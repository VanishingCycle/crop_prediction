import streamlit as st
import pandas as pd
import pickle

with open("crop_model.pkl", "rb") as f:
    dt_model = pickle.load(f)

with open("model_features.pkl", "rb") as f:
    dt_model_features = pickle.load(f)

st.set_page_config(page_title="Crop Selection AI", page_icon="🌾")
st.title("🌾 Crop Predictor")
st.write("This AI predicts what kind of crop you should grow according to soil characteristics.")

st.header("Crop characteristic")
N = st.number_input("Nitrogen (kg/ha)", 0, 200, 50, step=1)
P = st.number_input("Phosphorus (kg/ha)", 0, 200, 53, step=1)
K = st.number_input("Potassium (kg/ha)", 0, 250, 49, step=1)
temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.000000)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 71.000000)
ph = st.number_input("PH", 0.0, 14.0, 7.000000)
rainfall = st.number_input("Rainfall (mm/month)", 20.0, 400.0, 103.000000)


if st.button("Predict crop"):
    data = {
        'N': [N],
        'P': [P],
        'K': [K],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall' : [rainfall],
    }
    
    input_df = pd.DataFrame(data)
    input_df = input_df[dt_model_features]

    prediction = dt_model.predict(input_df)
    st.divider()
    st.write("Predicted crop is ", prediction[0])