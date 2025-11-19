import streamlit as st
from PIL import Image
import numpy as np
import cv2
import tensorflow as tf

# Load your model
MODEL_PATH = "saved_model/defect_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

st.title("🔍 Product Defect Detection App")
st.write("Choose input method and detect defects using your trained model.")

# ---- INPUT MODE ----
input_mode = st.radio(
    "Select Input Mode:",
    ("Upload Image", "Use Webcam")
)

def preprocess(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def predict(image):
    pred = model.predict(image)
    class_id = np.argmax(pred)
    return class_id, pred[0][class_id]

# ---- MODE 1: IMAGE UPLOAD ----
if input_mode == "Upload Image":
    uploaded = st.file_uploader("Upload a product image…", type=["jpg", "png", "jpeg"])

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded Image", width=400)

        img_pre = preprocess(img)
        class_id, confidence = predict(img_pre)

        st.success(f"Prediction: **{class_id}** | Confidence: {confidence:.4f}")

# ---- MODE 2: LIVE WEBCAM ----
elif input_mode == "Use Webcam":
    cam_img = st.camera_input("Take a photo of the product")

    if cam_img:
        img = Image.open(cam_img)
        st.image(img, caption="Captured Image", width=400)

        img_pre = preprocess(img)
        class_id, confidence = predict(img_pre)

        st.success(f"Prediction: **{class_id}** | Confidence: {confidence:.4f}")
