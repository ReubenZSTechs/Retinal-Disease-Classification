import streamlit as st
from inference import predict
from PIL import Image

st.set_page_config(page_title="Retinal Disease Classifier", layout="centered")

st.title("👁️ Retinal Disease Multi-Modal Classifier")
st.write("Upload a retinal image and provide a clinical caption.")

uploaded_file = st.file_uploader(
    "Upload Retinal Image",
    type=["png", "jpg", "jpeg"]
)

caption = st.text_area(
    "Clinical Caption",
    placeholder="Example: Patient presents with blurred vision and microaneurysms."
)

if uploaded_file and caption:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Run Prediction"):
        with st.spinner("Running inference..."):
            result = predict(uploaded_file, caption)

        st.subheader("Results")

        st.success(f"🩺 Retinopathy Grade: {result['grade']} ({result['grade_confidence']:.2f}%)")
        st.info(f"⚠️ Macular Edema Risk: {result['risk']} ({result['risk_confidence']:.2f}%)")

st.warning("⚠️ For educational and research purposes only. Not a medical diagnosis.")
