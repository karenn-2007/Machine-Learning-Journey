import pandas as pd
from sklearn.model_selection import train_test_split


# reading file
data = pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/simulated_bank.csv")
print(data.head())

X, y = data.drop(columns="default"), data["default"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)