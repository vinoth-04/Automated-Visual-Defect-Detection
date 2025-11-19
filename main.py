import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
import time

# -----------------------------
# LOAD MODEL
# -----------------------------
MODEL_PATH = "neu_multi_class_best.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# CLASS LABELS (6 classes)
# -----------------------------
CLASS_NAMES = {
    0: "Crazing",
    1: "Inclusion",
    2: "Pitted Surface",
    3: "Patches",
    4: "Rolled-in Scale",
    5: "Scratches"
}

# -----------------------------
# UI TITLE
# -----------------------------
st.set_page_config(page_title="Defect Detection App", layout="centered")
st.title("🔍 Product Defect Detection App")

# -----------------------------
# INPUT MODE SELECTION
# -----------------------------
input_mode = st.radio(
    "Select Input Mode:",
    ("Upload Image", "Use Webcam")
)

# -----------------------------
# PREPROCESS FUNCTION
# -----------------------------
def preprocess(image):
    image = image.resize((128,128))          # Resize
    image = np.array(image) / 255.0           # Normalize
    image = np.expand_dims(image, axis=0)     # Add batch dimension
    return image

# -----------------------------
# PREDICT FUNCTION
# -----------------------------
def predict(image):
    pred = model.predict(image)
    class_id = int(np.argmax(pred))
    label = CLASS_NAMES[class_id]
    confidence = float(pred[0][class_id])
    return label, confidence

# =====================================================
# MODE 1: IMAGE UPLOAD
# =====================================================
if input_mode == "Upload Image":

    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, width=400)

        img_pre = preprocess(img)
        label, confidence = predict(img_pre)

        st.success(f"Prediction: **{label}** | Confidence: {confidence:.4f}")

# =====================================================
# MODE 2: WEBCAM CAPTURE (Opens only on button click)
# =====================================================
elif input_mode == "Use Webcam":

    st.write("Click the button below to open the camera:")

    if st.button("📸 Capture From Webcam"):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Could not access the camera.")
        else:
            st.write("Camera activated... capturing image...")
            time.sleep(1)

            ret, frame = cap.read()
            cap.release()

            if not ret:
                st.error("Failed to capture image.")
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)

                st.image(img, caption="Captured Image", width=400)

                img_pre = preprocess(img)
                label, confidence = predict(img_pre)

                st.success(f"Prediction: **{label}** | Confidence: {confidence:.4f}")
