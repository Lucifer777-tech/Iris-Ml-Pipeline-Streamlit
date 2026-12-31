from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "iris_species_pipeline.joblib"
SPECIES_NAMES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

st.set_page_config(page_title="Iris Species Classifier", page_icon="🌸", layout="centered")

# The saved pipeline refers to the class IrisFeatureEngineer, so iris_features.py MUST sit next to app.py.
try:
    from iris_features import IrisFeatureEngineer  # noqa: F401  (imported so joblib can rebuild the pipeline)
except ImportError:
    st.error("`iris_features.py` was not found. Put it in the same folder as `app.py` and reload.")
    st.stop()

if not MODEL_PATH.exists():
    st.error("`iris_species_pipeline.joblib` was not found. Put it in the same folder as `app.py` and reload.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def training_ranges():
    data = load_iris().data
    return data.min(axis=0), data.max(axis=0)


model = load_model()
low, high = training_ranges()

st.title("🌸 Iris Flower Species Classifier")
st.markdown(
    "Enter the four physical measurements of an Iris flower to predict its species "
    "with the trained end-to-end Machine Learning pipeline."
)

with st.form("iris_input_form"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input("Sepal Length (cm)", min_value=0.5, max_value=15.0, value=5.8, step=0.1)
        petal_length = st.number_input("Petal Length (cm)", min_value=0.1, max_value=15.0, value=4.3, step=0.1)
    with col2:
        sepal_width = st.number_input("Sepal Width (cm)", min_value=0.5, max_value=15.0, value=3.0, step=0.1)
        petal_width = st.number_input("Petal Width (cm)", min_value=0.1, max_value=15.0, value=1.3, step=0.1)
    submitted = st.form_submit_button("Predict Species")

if submitted:
    values = [sepal_length, sepal_width, petal_length, petal_width]
    input_df = pd.DataFrame([values], columns=[
        "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"
    ])

    if any(v < lo or v > hi for v, lo, hi in zip(values, low, high)):
        st.warning(
            f"One or more values are outside the range seen in the Iris data the model learned from "
            f"(sepal L {low[0]:.1f}-{high[0]:.1f}, sepal W {low[1]:.1f}-{high[1]:.1f}, "
            f"petal L {low[2]:.1f}-{high[2]:.1f}, petal W {low[3]:.1f}-{high[3]:.1f} cm). "
            f"Treat the prediction with caution."
        )

    pred_id = int(model.predict(input_df)[0])
    st.success(f"**Predicted species:** {SPECIES_NAMES[pred_id]}")
    st.caption("Measurements used for this prediction:")
    st.dataframe(input_df, hide_index=True)