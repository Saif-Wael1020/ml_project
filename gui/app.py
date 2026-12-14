import os
import re
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load(name):
    return joblib.load(os.path.join(MODELS_DIR, name + ".joblib"))


def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)


st.title("Machine Learning Project")
tab_a, tab_b, tab_c = st.tabs(["Insurance cost", "Fruit image", "SMS spam"])

with tab_a:
    st.header("Predict medical insurance charges")
    age = st.number_input("Age", 18, 64, 30)
    sex = st.selectbox("Sex", ["female", "male"])
    bmi = st.number_input("BMI", 15.0, 55.0, 28.0)
    children = st.number_input("Number of children", 0, 5, 0)
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    if st.button("Predict charges"):
        row = pd.DataFrame(0, index=[0], columns=load("part_a_columns"))
        row["age"], row["bmi"], row["children"] = age, bmi, children
        row["sex"] = int(sex == "male")
        row["smoker"] = int(smoker == "yes")
        if "region_" + region in row.columns:
            row["region_" + region] = 1
        prediction = load("part_a_model").predict(load("part_a_scaler").transform(row))[0]
        st.success(f"Predicted yearly charges: ${prediction:,.2f}")

with tab_b:
    st.header("Classify a fruit image")
    info = load("part_b_info")
    st.write("Classes: " + ", ".join(info["classes"]))
    st.write("Use a photo of one fruit on a white background (like the ones in gui/sample_images).")
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if file is not None:
        image = Image.open(file).convert("RGB")
        st.image(image, width=200)
        x = np.array(image.resize((info["img_size"], info["img_size"]))).reshape(1, -1) / 255
        model = load("part_b_model")
        st.success("Predicted fruit: " + info["classes"][model.predict(x)[0]])
        st.table(pd.DataFrame({"Class": info["classes"],
                               "Probability": [f"{p:.1%}" for p in model.predict_proba(x)[0]]}))

with tab_c:
    st.header("Is this SMS spam?")
    message = st.text_area("Type a message", height=120)

    if st.button("Classify message"):
        if message.strip() == "":
            st.warning("Please type a message first.")
        else:
            cleaned = clean_text(message)
            prediction = load("part_c_model").predict(load("part_c_vectorizer").transform([cleaned]))[0]
            if prediction == "spam":
                st.error("Prediction: SPAM")
            else:
                st.success("Prediction: HAM")
            st.write("After cleaning:", cleaned)
