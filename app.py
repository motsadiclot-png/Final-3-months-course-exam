import streamlit as st
import pickle
import re

# Load the saved model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# App Title
st.title("SMS Spam Detection System")

st.write("Enter a message below and click Predict to check if it is Spam or Ham.")

# User Input
message = st.text_area("Enter Message")

# Prediction Button
if st.button("Predict"):

    # Check if user entered text
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        # Clean text
        message_clean = message.lower()
        message_clean = re.sub(r'[^a-zA-Z ]', '', message_clean)

        # Convert text to TF-IDF features
        vector = vectorizer.transform([message_clean])

        # Make prediction
        prediction = model.predict(vector)

        # Display result
        if prediction[0] == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Ham (Not Spam)")