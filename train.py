import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# -----------------------------
# DATASET (POSITIVE + NEGATIVE + NEUTRAL)
# -----------------------------
data = {
    "text": [
        # Positive
        "i love this phone",
        "amazing service",
        "excellent app",
        "great quality",
        "fantastic work",

        # Negative
        "very bad product",
        "worst experience",
        "i hate this",
        "not good",
        "terrible service",

        # Neutral (YOUR REQUEST + IMPROVED)
        "it is okay",
        "average product",
        "nothing special",
        "fine experience",
        "service is normal",
        "just okay",
        "not bad not good",
        "mediocre quality",
        "its fine",
        "acceptable product",
        "satisfactory",
        "moderate experience"
    ],
    "sentiment": [
        # Positive
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",

        # Negative
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",

        # Neutral
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral"
    ]
}

df = pd.DataFrame(data)

# -----------------------------
# SPLIT DATA
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["sentiment"],
    test_size=0.2,
    random_state=42
)

# -----------------------------
# MODEL PIPELINE
# -----------------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000))
])

# -----------------------------
# TRAIN MODEL
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# ACCURACY
# -----------------------------
print("Model Accuracy:", model.score(X_test, y_test))

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, "model/sentiment_model.pkl")

print("Model saved successfully!")