import streamlit as st
import pickle

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Streamlit UI
st.title("📰 Fake News Detection App")
st.write("Enter a news statement below and check if it's Real or Fake.")

# Text input
user_input = st.text_area("Enter news text here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to classify.")
    else:
        # Transform input text
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]
        
        # Show result
        if prediction == 1:
            st.success("✅ This news seems **REAL**.")
        else:
            st.error("❌ This news seems **FAKE**.")
