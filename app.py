import streamlit as st
import joblib
import string

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))

    return text

st.title("Sentiment Analysis on Reviews")
st.write("This app predicts whether a review is Positive or Negative")

review = st.text_area("Enter your review here")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned_review = clean_text(review)

        review_vector = vectorizer.transform([cleaned_review])

        prediction = model.predict(review_vector)

        if prediction[0] == 1:
            st.success("Positive Review")

        else:
            st.error("Negative Review")
