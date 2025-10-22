import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("mnist_model.h5")

st.title("🧮 Handwritten Digit Classifier (MNIST)")
st.write("Upload a grayscale image (28x28) of a digit (0–9).")

uploaded = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    img = Image.open(uploaded).convert("L").resize((28,28))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = np.argmax(model.predict(img_array))
    st.image(img, caption="Uploaded Image", use_column_width=True)
    st.success(f"Predicted Digit: {prediction}")
