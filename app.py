import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("IMDB Dataset.csv")

# Preprocess and train model
@st.cache_resource
def train_model(data):
    X = data['review']
    y = data['sentiment'].map({'positive': 1, 'negative': 0})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    vectorizer = CountVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test_vec))
    return model, vectorizer, accuracy

# Main Streamlit app
def main():
    st.title("IMDB Movie Review Sentiment Classifier 🎬")
    
    # Load data
    data = load_data()
    st.subheader("Sample Dataset")
    st.write(data.head())

    # Train model
    st.subheader("Training Sentiment Model...")
    model, vectorizer, accuracy = train_model(data)
    st.success(f"Model trained with accuracy: {accuracy:.2%}")

    # User input
    st.subheader("Enter a Movie Review to Predict Sentiment")
    user_input = st.text_area("Your Review", height=150)
    
    if st.button("Predict Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter some text to classify.")
        else:
            user_vec = vectorizer.transform([user_input])
            prediction = model.predict(user_vec)[0]
            sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
            st.info(f"Predicted Sentiment: **{sentiment}**")

if __name__ == "__main__":
    main()
