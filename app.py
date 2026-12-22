import hashlib, hmac
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Deepfake Detection", page_icon="🔍")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("/content/drive/MyDrive/deepfake_model.keras")

model = load_model()

st.title("🔍 AI Deepfake Detection & Media Authentication")
detect, sign, verify = st.tabs(["Detect", "Sign", "Verify"])

def signature(file, key):
    return hmac.new(key.encode(), file.getvalue(), hashlib.sha256).hexdigest()

with detect:
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="d")
    if f:
        img = Image.open(f).convert("RGB")
        st.image(img, width=300)
        if st.button("Detect Deepfake"):
            x = np.expand_dims(np.array(img.resize((224, 224))) / 255.0, 0)
            p = float(model.predict(x)[0][0])
            if p >= 0.5:
                st.success(f"REAL IMAGE (score: {p*100:.2f}%)")
            else:
                st.error(f"FAKE IMAGE (score: {(1-p)*100:.2f}%)")

with sign:
    f = st.file_uploader("Original file", key="s")
    key = st.text_input("Secret key", type="password", key="sk")
    if f and key:
        st.write("Signature (copy and save it):")
        st.code(signature(f, key))

with verify:
    f = st.file_uploader("File to verify", key="v")
    key = st.text_input("Secret key", type="password", key="vk")
    old = st.text_input("Original signature").strip()
    if f and key and old and st.button("Verify"):
        if hmac.compare_digest(signature(f, key).encode(), old.encode()):
            st.success("AUTHENTIC: The file has not been modified.")
        else:
            st.error("TAMPERED: The file was modified, or the key/signature is incorrect.")
