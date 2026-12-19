import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢"
)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")

st.write("Predict Titanic passenger survival using Machine Learning.")

st.info("This is an educational project using historical Titanic data.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        sex_value = 1 if sex == "female" else 0

        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0][1]

        st.metric("Estimated Survival Probability", f"{probability:.1%}")

        if prediction == 1:
            st.success("Model prediction: Survived")
        else:
            st.warning("Model prediction: Not Survived")

    except FileNotFoundError:
        st.error("model.joblib is missing from the project folder.")

st.caption("Educational demonstration only.")