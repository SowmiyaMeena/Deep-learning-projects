import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from sentiment_utils import preprocess_and_predict

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load model and tokenizer
model = load_model("lstm_sentiment_model.h5")

max_length = 100

# Streamlit UI
st.title("Sentiment Analyzer (LSTM)")
user_input = st.text_area("Enter a sentence:", "")

if user_input:
    scores = preprocess_and_predict(user_input, tokenizer, model, max_length)
    st.subheader("Sentiment Scores:")
    st.write(f"**Positive**: {scores['positive']}")
    st.write(f"**Negative**: {scores['negative']}")