
import pandas as pd
import os
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# 1. Text normalization and negation handling
def normalize_text(text):

    text = text.lower()

    # Reduce repeated letters
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Correct common spelling variations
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

    # Handle common negation phrases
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

    # Handle other negation words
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


# 2. Create labelled dataset
data = {

    "text": [

        # Positive reviews
        "I love this product",
        "This is an amazing experience",
        "The service is excellent",
        "Very happy with the results",
        "I really enjoyed this",
        "The quality is wonderful",
        "Absolutely fantastic experience",
        "I am satisfied with this product",
        "This is really useful",
        "Great work by the team",
        "I like this product very much",
        "This product is good",
        "I am very happy with this",
        "The experience was excellent",
        "This product is not bad",
        "The experience is not terrible",
        "The quality is not bad",
        "The service is not poor",
        "I am not unhappy with this product",

        # Negative reviews
        "I hate this product",
        "This is a terrible experience",
        "The service is very poor",
        "I am disappointed",
        "I did not like this",
        "The quality is very bad",
        "This is a waste of money",
        "Very unhappy with the results",
        "Worst experience ever",
        "I regret buying this",
        "I don't love this product",
        "I do not like this product",
        "This product is not good",
        "I am not happy with this product",
        "I never recommend this product",
        "The service is not excellent",
        "This is not a good product",
        "The product is not very good",
        "I do not recommend this product",
        "This experience is not good",
        "The service is not good",
        "I don't like this product",
        "I never liked this experience",
        "This is not a good experience",
        "I dislike this product",

        # Neutral reviews
        "The product arrived today",
        "I purchased this yesterday",
        "The package contains three items",
        "The meeting starts at ten",
        "The product is available online",
        "I received the order",
        "The application has three sections",
        "The phone has a large screen",
        "The delivery is scheduled for tomorrow",
        "This product has a standard design",
        "The website provides information",
        "The order contains two products"
    ],

    "sentiment": [

        # Positive labels
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive",

        # Negative labels
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative",

        # Neutral labels
        "Neutral", "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral", "Neutral"
    ]
}


# 3. Convert dataset into DataFrame
df = pd.DataFrame(data)

print("Total reviews:", len(df))

print("\nDataset distribution:")
print(df["sentiment"].value_counts())


# 4. Normalize training reviews
X = df["text"].apply(normalize_text)

y = df["sentiment"]


# 5. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Create ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])


# 7. Train the model
model.fit(X_train, y_train)


# 8. Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# 9. Create model folder
os.makedirs("model", exist_ok=True)


# 10. Save trained model
joblib.dump(
    model,
    "model/sentiment_model.pkl"
)

print("\nModel saved successfully!")


