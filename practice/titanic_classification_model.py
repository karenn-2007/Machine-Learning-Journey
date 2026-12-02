import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

# loading data
data = pd.DataFrame(
    pd.read_csv(
        filepath_or_buffer="C:/Users/VICTUS/Desktop/cleaned_datasets/titanic.csv",
        dtype={
            "sex": "category",
            "embarked": "category"
        }
    )
)
data.info()

# separating features and target
numeric_cols = ["age", "siblings_spouses", "parents_children", "fare", "pclass"]
categoric_cols = ["sex", "embarked"]

X = data[numeric_cols + categoric_cols]
y = data["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# plotting survivals

print(f"Percentage of survived and non-survived passengers: {data["survived"].value_counts(normalize=True)}")
# data["survived"].value_counts().plot(kind="bar")
# plt.xticks([0, 1], ["Not survived", "Survived"], rotation=0)
# plt.ylabel("Number of passengers")
# plt.show()

# one-hot encoding for categorical columns

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categoric_cols),
    ],
    remainder="passthrough"
)

tree_model = Pipeline([
    ("prep", preprocessor),
    ("model", DecisionTreeClassifier(max_depth=4, random_state=42))
])

# fitting model
tree_model.fit(X_train, y_train)

# most importance features
feature_names = tree_model.named_steps["prep"].get_feature_names_out()
feature_importances = tree_model.named_steps["model"].feature_importances_

features_series = pd.Series(feature_importances, index=feature_names).sort_values(ascending=False)

print(features_series.head(10))

# plotting tree
plt.figure(figsize=(28, 14))

plot_tree(
    decision_tree=tree_model.named_steps["model"],
    feature_names=feature_names,
    class_names=["Not survived", "Survived"],
    filled=True,
)

plt.show()