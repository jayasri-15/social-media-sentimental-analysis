
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os


# 1. Configure Streamlit page
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)


# 2. Load the trained machine learning model
@st.cache_resource
def load_model():
    return joblib.load("model/sentiment_model.pkl")


# 3. Check whether the trained model exists
if not os.path.exists("model/sentiment_model.pkl"):
    st.error("Trained model not found. Please run train.py first.")
    st.stop()

model = load_model()


# 4. Display project title
st.markdown(
    """
    <h1 style='text-align:center; color:#4CAF50;'>
    💬 Social Media Sentiment Analysis
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("Analyze reviews, comments, and social media posts.")


# 5. Initialize sentiment history
if "history" not in st.session_state:
    st.session_state.history = []


# 6. Get review from the user
user_input = st.text_area(
    "✍️ Enter your review:",
    placeholder="Type your review here..."
)


# 7. Analyze sentiment when the button is clicked
if st.button("🔍 Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")

    else:

        # 8. Predict sentiment using the trained model
        prediction = model.predict([user_input])[0]

        # 9. Get probability for each sentiment class
        probabilities = model.predict_proba([user_input])[0]

        classes = model.classes_

        # 10. Calculate the highest estimated probability
        confidence = max(probabilities) * 100

        sentiment = str(prediction).capitalize()

        # 11. Store result in session history
        st.session_state.history.append({
            "Review": user_input,
            "Sentiment": sentiment,
            "Confidence": round(confidence, 2)
        })

        st.markdown("---")

        # 12. Display predicted sentiment
        if sentiment == "Positive":
            st.success("😊 Positive Sentiment")

        elif sentiment == "Negative":
            st.error("😡 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        # 13. Display estimated confidence
        st.metric(
            "Model Confidence (Estimated)",
            f"{confidence:.2f}%"
        )

        st.progress(int(confidence))

        # 14. Display probability distribution
        st.subheader("Sentiment Probability Distribution")

        for label, probability in zip(classes, probabilities):

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))


# 15. Display sentiment history
if len(st.session_state.history) > 0:

    st.markdown("---")

    st.subheader("📜 Sentiment History")

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        df,
        use_container_width=True
    )

    # 16. Display sentiment distribution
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


# 17. Footer
st.markdown("---")

st.caption(
    "Built with Python, Scikit-learn, Joblib and Streamlit"
)
nd Matplotlib")
