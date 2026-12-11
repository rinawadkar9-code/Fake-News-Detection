import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

@st.cache_resource
def load_model():
    bundle = joblib.load("fake_news_model.pkl")
    return bundle["tfidf"], bundle["model"]

st.title("📰 Fake News Detection Using Machine Learning")
st.write("Enter a news article or headline below to get a machine-learning prediction.")

try:
    tfidf, model = load_model()
except Exception as exc:
    st.error("The model could not be loaded. Check that fake_news_model.pkl is in the same folder as app.py.")
    st.exception(exc)
    st.stop()

news_text = st.text_area(
    "Enter news text",
    height=220,
    placeholder="Paste the news headline or article here..."
)

if st.button("Check News", type="primary", use_container_width=True):
    if not news_text.strip():
        st.warning("Please enter some news text first.")
    else:
        features = tfidf.transform([news_text.strip()])
        prediction = int(model.predict(features)[0])

        if prediction == 0:
            st.error("Prediction: FAKE NEWS")
        else:
            st.success("Prediction: REAL NEWS")

        st.caption(
            "This is a machine-learning classification based on the project dataset. "
            "It is not independent fact-checking and should not be treated as proof that a claim is true or false."
        )

st.divider()
st.caption("MCA Research Project | Fake News Detection Using Machine Learning")
