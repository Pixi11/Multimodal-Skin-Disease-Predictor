import streamlit as st
import numpy as np
import joblib
from PIL import Image

from tensorflow.keras.models import load_model

cnn_model = load_model("cnn_model.keras")
feature_extractor = cnn_model
fusion_model = joblib.load("fusion_model.pkl")
symptom_cols = joblib.load("symptom_cols.pkl")


# Optional: Map numeric labels → disease names (from HMNIST classes)
disease_mapping = {
    0: "Actinic keratoses",
    1: "Basal cell carcinoma",
    2: "Benign keratosis-like lesions",
    3: "Dermatofibroma",
    4: "Melanoma",
    5: "Melanocytic nevi",
    6: "Vascular lesions"
}

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🧑‍⚕️ Multimodal Skin Disease Predictor")
st.write("Upload a **skin image** and select symptoms to predict disease.")

# Image upload
uploaded_file = st.file_uploader("Upload a skin image (28x28 RGB expected)", type=["jpg","jpeg","png"])

# Symptom checkboxes
st.subheader("Select Symptoms")
symptom_inputs = {}
cols = st.columns(len(symptom_cols))
for i, s in enumerate(symptom_cols):
    with cols[i]:
        symptom_inputs[s] = st.checkbox(s.capitalize(), value=False)

# Predict button
if st.button("Predict"):
    if uploaded_file is not None:
        # Load image
        img = Image.open(uploaded_file).convert("RGB").resize((28,28))
        img_array = np.array(img) / 255.0

        # Extract CNN features
        img_feat = feature_extractor.predict(
            np.expand_dims(img_array, axis=0), verbose=0
        ).flatten()

        # Symptoms → vector
        symptom_vec = [int(symptom_inputs[s]) for s in symptom_cols]

        # Combine
        combined = np.hstack([symptom_vec, img_feat])

        # Predict
        pred = fusion_model.predict([combined])[0]
        disease = disease_mapping.get(pred, f"Class {pred}")

        # Display result
        st.image(img, caption="Uploaded Skin Image", use_container_width=False)
        st.success(f"### 🩺 Predicted Disease: {disease}")
    else:
        st.error("Please upload a skin image first.")
