import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import pandas as pd

st.title("🚦 Traffic Sign Diagnostic")

@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model('traffic_sign_model.keras')
    labels_df = pd.read_csv('labels.csv')
    # This creates a perfect 1-to-1 map between ID and Name
    label_map = pd.Series(labels_df.Name.values, index=labels_df.ClassId).to_dict()
    return model, label_map

model, label_map = load_resources()

uploaded_file = st.file_uploader("Upload the '80' sign here...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, width=300)
    
    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    class_id = np.argmax(predictions)
    
    # --- DEBUG SECTION ---
    st.write(f"### 🔍 Debug Info")
    st.write(f"**Model predicted Class ID:** {class_id}")
    # ---------------------

    if class_id in label_map:
        st.success(f"**Label in CSV:** {label_map[class_id]}")
    else:
        st.error(f"ID {class_id} is missing from your labels.csv!")