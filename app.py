import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Title
st.markdown(
    """
    <h1 style='text-align:center; color:#4CAF50;'>
    💬 Social Media Sentiment Analysis
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("Analyze reviews, comments, and social media posts.")

# Session State for History
if "history" not in st.session_state:
    st.session_state.history = []

# User Input
user_input = st.text_area(
    "✍️ Enter your review:",
    placeholder="Type your review here..."
)

# Analyze Button
if st.button("🔍 Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text.")

    else:

        text = user_input.lower().strip()

        # Sentiment Rules
        if "excellent" in text:
            score = 95
            sentiment = "Positive"

        elif "amazing" in text:
            score = 90
            sentiment = "Positive"

        elif "great" in text:
            score = 85
            sentiment = "Positive"

        elif "good" in text:
            score = 70
            sentiment = "Neutral"

        elif "okay" in text:
            score = 60
            sentiment = "Neutral"

        elif "average" in text:
            score = 55
            sentiment = "Neutral"

        elif "bad" in text:
            score = 40
            sentiment = "Negative"

        elif "terrible" in text:
            score = 20
            sentiment = "Negative"

        elif "worst" in text:
            score = 5
            sentiment = "Negative"

        else:
            score = 50
            sentiment = "Neutral"

        # Save History
        st.session_state.history.append(
            {
                "Review": user_input,
                "Sentiment": sentiment,
                "Score": score
            }
        )

        st.markdown("---")

        # Result Display
        if sentiment == "Positive":
            st.success("😊 Positive Sentiment")
            st.balloons()

        elif sentiment == "Negative":
            st.error("😡 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        # Score
        st.metric("Sentiment Score", f"{score}%")
        st.progress(score)

# History Section
if len(st.session_state.history) > 0:

    st.markdown("---")
    st.subheader("📜 Sentiment History")

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(df, use_container_width=True)

    # Pie Chart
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

# Footer
st.markdown("---")
st.caption("Built with Streamlit, Pandas and Matplotlib")