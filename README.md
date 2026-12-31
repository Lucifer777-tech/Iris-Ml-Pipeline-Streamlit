# End-to-End Iris Classification Pipeline & Streamlit App

A reproducible scikit-learn classification pipeline evaluated with nested cross-validation and prepared for deployment via `joblib` and Streamlit.

## Methodology
- Built a stateless feature engineering transformer (`IrisFeatureEngineer`) with `StandardScaler` and `SVC` inside a scikit-learn pipeline.
- Evaluated model selection honestly using nested cross-validation (tuned linear SVM: **95.00% ± 3.12%** vs. default: **95.42% ± 3.93%**).
- Exported the trained pipeline with `joblib` for use in a Streamlit app (`app.py`).

## Files
- `iris_ml_pipeline.ipynb`: Feature engineering, preprocessing pipeline, nested CV evaluation, and model export.
- `app.py`: Streamlit app code for interactive prediction.
