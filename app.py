import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Student Performance Support",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Student Academic Performance Support")
st.write(
    "A research prototype for exploring student academic "
    "performance patterns and supporting early academic review."
)

MODEL_PATH = "final_svm_model.joblib"

FEATURES = [
    "school", "sex", "age", "address", "famsize",
    "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime",
    "failures", "schoolsup", "famsup", "fatherd",
    "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences"
]

CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["R", "U"],
    "famsize": ["GT3", "LE3"],
    "Pstatus": ["A", "T"],
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
    "schoolsup": ["no", "yes"],
    "famsup": ["no", "yes"],
    "fatherd": ["no", "yes"],
    "activities": ["no", "yes"],
    "nursery": ["no", "yes"],
    "higher": ["no", "yes"],
    "internet": ["no", "yes"],
    "romantic": ["no", "yes"]
}

NUMERIC_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 32)
}

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as error:
    st.error("Model could not be loaded. Please check the model file and library versions.")
    st.stop()

st.subheader("Student Information")
st.caption("Use fictional/example values for this research demonstration. Do not enter names or student IDs.")

with st.form("prediction_form"):
    values = {}

    st.markdown("#### General Information")

    for feature in FEATURES:
        if feature in CATEGORIES:
            values[feature] = st.selectbox(
                feature,
                CATEGORIES[feature]
            )
        else:
            minimum, maximum = NUMERIC_RANGES[feature]

            default = minimum
            if feature == "age":
                default = 16

            values[feature] = st.number_input(
                feature,
                min_value=minimum,
                max_value=maximum,
                value=default,
                step=1
            )

    submitted = st.form_submit_button("Analyze Example")

if submitted:
    input_data = pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Model Output")

        if prediction == "Below-pass":
            st.warning("The model predicts: Below-pass")
        else:
            st.success("The model predicts: Pass")

        st.info(
            "This is an experimental model output, not a judgment "
            "about a student. Discuss learning needs with a qualified "
            "teacher and consider the student's full context."
        )

    except Exception as error:
        st.error("Prediction failed. Please verify the model's feature schema.")
        st.exception(error)

st.divider()

st.caption(
    "Research prototype only. The model was trained on Portuguese "
    "secondary-school data and has limited test performance. "
    "It is not validated for Bangladeshi schools or high-stakes decisions."
)
