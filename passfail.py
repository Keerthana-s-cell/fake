from sklearn.tree import DecisionTreeClassifier

X = [
    [90, 8],
    [80, 6],
    [50, 2],
    [40, 1]
]

y = [
    "Pass",
    "Pass",
    "Fail",
    "Fail"
]

model = DecisionTreeClassifier()
model.fit(X, y)

result = model.predict([[85, 7]])

print(result[0])
