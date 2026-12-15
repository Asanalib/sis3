
import streamlit as st
import requests


# Page configuration
st.set_page_config(
    page_title="Iris Classification",
    page_icon="🌸"
)


# Title
st.title("🌸 Iris Flower Classification")

st.write(
    "Enter flower measurements to predict its species "
    "using a Machine Learning model."
)


# Input fields
st.subheader("Flower Measurements")

sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=3.5
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=1.4
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=0.2
)


# Prediction button
if st.button("Predict Species"):

    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }

    try:
        response = requests.post(
            "http://api:80/predict",
            json=data
        )

        if response.status_code == 200:

            result = response.json()

            st.success(
                "Predicted species: " +
                result["species"].capitalize()
            )

        else:
            st.error("Prediction failed!")

    except requests.exceptions.RequestException:
        st.error(
            "Cannot connect to FastAPI. "
            "Make sure the backend is running."
        )
