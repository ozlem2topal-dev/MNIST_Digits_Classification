import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load model
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model("mnist_cnn_model.h5")

model = load_trained_model()

st.title("🧠 MNIST Digit Classifier")
st.write("Upload a handwritten digit image (28x28 grayscale preferred).")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert("L")
    
    # Display original
    st.subheader("Uploaded Image")
    st.image(image, width=150)

    # Preprocess
    image = image.resize((28, 28))
    img_array = np.array(image).astype("float32") / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)

    st.subheader("Prediction")
    st.success(f"Predicted Digit: {predicted_class}")