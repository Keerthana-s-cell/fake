import streamlit as st
import joblib

# Load saved model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰"
)

st.title("📰 AI Fake News Detector")

st.write("Enter a news article and the AI model will classify it.")

news = st.text_area(
    "News Article",
    height=200
)

if st.button("Analyze"):

    if news.strip() == "":
        st.warning("Please enter some text.")
    else:

        news_vector = vectorizer.transform([news])

        prediction = model.predict(news_vector)

        probabilities = model.predict_proba(news_vector)

        confidence = max(probabilities[0]) * 100

        if prediction[0] == "Real":
            st.success(
                f"Prediction: REAL ✅"
            )
        else:
            st.error(
                f"Prediction: FAKE ❌"
            )

        st.info(
            f"Confidence: {confidence:.2f}%"
        )
