import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv("news.csv")

# Inputs and outputs
X = df["News"]
y = df["Label"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Test article
test_news = ["Dinosaurs seen near airport"]

test_vector = vectorizer.transform(test_news)

prediction = model.predict(test_vector)

probabilities = model.predict_proba(test_vector)

confidence = max(probabilities[0]) * 100

print("Prediction:", prediction[0])
print(f"Confidence: {confidence:.2f}%")