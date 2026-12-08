
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
import re


# 1. Configure page
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)


# 2. Text normalization
def normalize_text(text):

    text = text.lower()

    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    corrections = {
        "superbb": "superb",
        "goood": "good",
        "amaazing": "amazing",
        "badd": "bad"
    }

    words = text.split()

    words = [
        corrections.get(word, word)
        for word in words
    ]

    text = " ".join(words)

    phrase_corrections = {
        r"\bdo not love\b": "dislike",
        r"\bdon't love\b": "dislike",
        r"\bdont love\b": "dislike",
        r"\bdo not like\b": "dislike",
        r"\bdon't like\b": "dislike",
        r"\bdont like\b": "dislike",
        r"\bnot bad\b": "good",
        r"\bnot good\b": "bad",
        r"\bnot happy\b": "unhappy",
        r"\bnot poor\b": "good",
        r"\bnot terrible\b": "good"
    }

    for pattern, replacement in phrase_corrections.items():
        text = re.sub(pattern, replacement, text)

    negation_words = {
        "not", "no", "never",
        "don't", "dont", "didn't", "didnt",
        "doesn't", "doesnt", "isn't", "isnt",
        "wasn't", "wasnt", "aren't", "arent",
        "can't", "cant", "cannot",
        "won't", "wont"
    }

    result = []
    negate_next = 0

    for word in text.split():

        if word in negation_words:
            negate_next = 3
            continue

        if negate_next > 0:
            result.append(word + "_NEG")
            negate_next -= 1
        else:
            result.append(word)

    return " ".join(result)


# 3. Check model
if not os.path.exists("model/sentiment_model.pkl"):

    st.error("Trained model not found. Please run train.py first.")
    st.stop()


# 4. Load model
@st.cache_resource
def load_model():
    return joblib.load("model/sentiment_model.pkl")


model = load_model()


# 5. Project title
st.markdown(
    """
    <h1 style='text-align:center; color:#4CAF50;'>
    💬 Social Media Sentiment Analysis
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("Analyze reviews, comments, and social media posts.")


# 6. Initialize history
if "history" not in st.session_state:
    st.session_state.history = []


# 7. User input
user_input = st.text_area(
    "✍️ Enter your review:",
    placeholder="Type your review here..."
)


# 8. Analyze sentiment
if st.button("🔍 Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")

    else:

        # Normalize input
        normalized_input = normalize_text(user_input)

        st.write("Normalized Text:", normalized_input)

        # Predict sentiment
        prediction = model.predict([normalized_input])[0]

        # Get probabilities
        probabilities = model.predict_proba([normalized_input])[0]

        classes = model.classes_

        confidence = max(probabilities) * 100

        sentiment = str(prediction).capitalize()

        # Store history
        st.session_state.history.append({
            "Review": user_input,
            "Normalized Review": normalized_input,
            "Sentiment": sentiment,
            "Confidence": round(confidence, 2)
        })

        st.markdown("---")

        # Display result
        if sentiment == "Positive":
            st.success("😊 Positive Sentiment")

        elif sentiment == "Negative":
            st.error("😡 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        # Display confidence
        st.metric(
            "Model Confidence (Estimated)",
            f"{confidence:.2f}%"
        )

        st.progress(int(confidence))

        # Probability distribution
        st.subheader("Sentiment Probability Distribution")

        for label, probability in zip(classes, probabilities):

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))


# 9. Display history
if len(st.session_state.history) > 0:

    st.markdown("---")

    st.subheader("📜 Sentiment History")

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        df,
        use_container_width=True
    )

    # Sentiment distribution
    st.subheader("📊 Sentiment Distribution")

    sentiment_counts = df["Sentiment"].value_counts()

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.pie(
        sentiment_counts,
        labels=sentiment_counts.index,
        autopct="%1.1f%%"
    )

    ax.set_title("Sentiment Distribution")

    st.pyplot(fig)


# 10. Footer
st.markdown("---")

st.caption(
    "Built with Python, Scikit-learn, Joblib and Streamlit"
)


