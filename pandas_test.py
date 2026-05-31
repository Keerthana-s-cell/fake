import pandas as pd

data = {
    "News": [
        "India wins match",
        "Aliens landed in Kochi"
    ],
    "Label": [
        "Real",
        "Fake"
    ]
}

df = pd.DataFrame(data)

print(df)