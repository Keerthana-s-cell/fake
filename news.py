from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "India wins cricket match",
    "Government announces new budget",
    "Aliens landed in Kochi",
    "Dinosaurs seen in Kerala"
]

labels = [
    "Real",
    "Real",
    "Fake",
    "Fake"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

new_news = [
    "Government announces tax reduction"
]

new_X = vectorizer.transform(new_news)

prediction = model.predict(new_X)

print("Prediction:", prediction[0])