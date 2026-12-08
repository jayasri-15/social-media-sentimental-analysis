
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# 1. Create a labelled dataset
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
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive", "Positive",
        "Positive", "Positive",

        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative", "Negative",
        "Negative", "Negative",

        "Neutral", "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral", "Neutral"
    ]
}


# 2. Convert the dataset into a DataFrame
df = pd.DataFrame(data)

# 3. Separate input text and output labels
X = df["text"]
y = df["sentiment"]

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create a machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train the model
model.fit(X_train, y_train)

# 7. Test the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Create model folder if it does not exist
os.makedirs("model", exist_ok=True)

# 9. Save the trained model
joblib.dump(model, "model/sentiment_model.pkl")

print("\nModel saved successfully!")
