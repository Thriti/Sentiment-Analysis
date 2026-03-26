import streamlit as st
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===============================
# LOAD MODELS
# ===============================

ml_model = pickle.load(open("best_ml_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
lstm_model = load_model("lstm_model.h5")

# ===============================
# TEXT CLEANING
# ===============================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

# ===============================
# STREAMLIT UI
# ===============================

st.set_page_config(page_title="Sentiment Analysis", layout="centered")

st.title("💬 Sentiment Analysis App")
st.write("Enter text and get sentiment prediction automatically")

user_input = st.text_area("Enter your text here:")

# ===============================
# PREDICTION
# ===============================

if st.button("Predict Sentiment"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        cleaned = clean_text(user_input)

        # 🔹 ML Prediction
        vec = vectorizer.transform([cleaned])
        ml_pred = ml_model.predict(vec)[0]

        # 🔹 LSTM Prediction
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=100)
        lstm_prob = lstm_model.predict(padded)[0][0]
        lstm_pred = 1 if lstm_prob > 0.5 else 0

        # 🔹 FINAL DECISION (Voting)
        final_pred = round((ml_pred + lstm_pred) / 2)

        st.subheader("🔍 Prediction Result")

        if final_pred == 1:
            st.success("✅ Positive Sentiment 😊")
        else:
            st.error("❌ Negative Sentiment 😡")

        # Optional: show model details
        st.write("### Model Insights:")
        st.write(f"ML Model Prediction: {'Positive' if ml_pred == 1 else 'Negative'}")
        st.write(f"LSTM Prediction: {'Positive' if lstm_pred == 1 else 'Negative'}")
        st.write(f"LSTM Confidence: {lstm_prob:.2f}")

# ===============================
# SIDEBAR
# ===============================

st.sidebar.title("About")
st.sidebar.info(
    "This app uses both Machine Learning and Deep Learning models. "
    "Final prediction is based on combined results for better accuracy."
)