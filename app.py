
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["Pclass", "Sex", "Age", "Fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Passenger Survival Prediction")

st.write(
    "Enter passenger details to predict the estimated "
    "probability of survival."
)

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Gender", ["Female", "Male"])

age = st.slider("Passenger Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        chance = model.predict_proba(row)[0][1]

        st.metric(
            "Estimated Chance of Survival",
            f"{chance:.0%}"
        )

        st.caption(
            "Educational example based on historical Titanic data. "
            "This is not a real-world prediction."
        )

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception as e:
        st.error(f"Prediction error: {e}")
