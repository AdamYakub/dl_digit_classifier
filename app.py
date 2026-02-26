import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd

st.title('Digit Classifier')

uploaded_file = st.file_uploader('Upload an Image',type=['jpeg','jpg','png'])

model = tf.keras.models.load_model('mnist_model.h5')

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')

    image = image.resize((28,28))

    image_array = np.array(image)
    image_array = image_array/255

    image_array = image_array.reshape(1,28,28)

    prediction = model.predict(image_array)

    predicted_class = np.argmax(prediction)

    st.write(image)
    st.write(f'predicted Digit {predicted_class}')