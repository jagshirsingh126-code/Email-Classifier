import streamlit as st
import pickle
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

st.title("Email Classifier")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

email = st.text_area("Enter your Email")

if st.button("Predict"):
    if email.strip() == "":
        st.warning("Please enter an email.")
    else:
        transformed_email = transform_text(email)
        vector_input = vectorizer.transform([transformed_email])

        prediction = model.predict(vector_input)[0]
        result = label_encoder.inverse_transform([prediction])[0]

        if result.lower() == "spam":
            st.error("🚨 Spam Email")
        else:
            st.success("✅ Ham Email")
