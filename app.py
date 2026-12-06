from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"

st.set_page_config(page_title="Heart Disease Risk Prediction", page_icon="❤️", layout="centered")
st.title("Heart Disease Risk Prediction System")
st.write(
    "Enter the feature values required by the trained model to view an educational "
    "10-year CHD risk estimate."
)
st.warning(
    "This application is for educational purposes only. It is not a medical device, "
    "does not provide a diagnosis, and must not be used for medical decisions."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. First place data/heart.csv in the project and run: python train.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_columns = bundle["feature_columns"]
best_name = bundle.get("best_model_name", "Saved classifier")
st.caption(f"Model: {best_name}")

# Infer expected input types from the fitted preprocessing pipeline's original columns.
# Numeric features get numeric inputs; other features get text inputs.
preprocessor = model.named_steps["preprocessor"]
numeric_columns = []
categorical_columns = []
for name, transformer, columns in preprocessor.transformers_:
    if name == "numeric":
        numeric_columns.extend(list(columns))
    elif name == "categorical":
        categorical_columns.extend(list(columns))

st.subheader("Patient information")
values = {}
with st.form("prediction_form"):
    for column in feature_columns:
        if column in numeric_columns:
            values[column] = st.number_input(
                column.replace("_", " ").title(),
                value=0.0,
                format="%.2f",
                help="Enter a value in the same units and encoding as the training dataset."
            )
        else:
            values[column] = st.text_input(
                column.replace("_", " ").title(),
                value="",
                help="Enter a category exactly as represented in the training dataset."
            )
    submitted = st.form_submit_button("Estimate risk")

if submitted:
    input_frame = pd.DataFrame([values], columns=feature_columns)
    # Convert categorical fields to strings; the fitted encoder handles known categories.
    for col in categorical_columns:
        input_frame[col] = input_frame[col].astype(str)

    try:
        prediction = model.predict(input_frame)[0]
        st.subheader("Model output")
        positive_label = bundle["class_labels"][-1]
        if prediction == positive_label:
            st.error("The model classified this input in the positive target class.")
        else:
            st.success("The model classified this input in the negative target class.")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_frame)[0]
            positive_index = list(model.classes_).index(positive_label)
            probability = float(probabilities[positive_index])
            st.metric("Estimated probability of positive class", f"{probability:.1%}")
        st.caption(
            "The result reflects patterns learned from the supplied dataset; it is not "
            "an individual's clinically validated risk assessment."
        )
    except Exception as exc:
        st.error(f"Could not generate a prediction: {exc}")
        st.info("Check that every entered value uses the same format and encoding as the training CSV.")
