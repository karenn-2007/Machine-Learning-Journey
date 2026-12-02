import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score, precision_score, recall_score
)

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
numeric_cols = ["age", "siblings_spouses", "parents_children", "fare"]
categoric_cols = ["pclass", "sex", "embarked"]

X = data[numeric_cols + categoric_cols]
y = data["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# plotting survivals

print(f"Percentage of survived and non-survived passengers: {data["survived"].value_counts(normalize=True)}", end="\n\n")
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

print(features_series.head(), end="\n\n")

# plotting tree

# plt.figure(figsize=(28, 14))
#
# plot_tree(
#     decision_tree=tree_model.named_steps["model"],
#     feature_names=feature_names,
#     class_names=["Not survived", "Survived"],
#     filled=True,
# )
#
# plt.show()


pred_train = tree_model.predict(X_train)
pred_val = tree_model.predict(X_val)

print(f"Train accuracy: {accuracy_score(y_train, pred_train) * 100}%")
print(f"Validation accuracy: {accuracy_score(y_val, pred_val) * 100}%")

# baseline model accuracy vs our model accuracy

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

print(f"Baseline accuracy: {dummy.score(X_val, y_val) * 100}%")

cm = confusion_matrix(y_val, pred_val)
tn, fp, fn, tp = cm.ravel()

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1_score = 2 * (precision * recall) / (precision + recall)
roc_auc = roc_auc_score(y_val, pred_val)

print(f"Validation data: precision={precision:.2f}, recall={recall:.2f}, ROC-AUC={roc_auc:.2f}")


# ******************** Experiment with thresholds to find the best one **********************

val_probs = tree_model.predict_proba(X_val)[:, 1]
thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
result = []

for t in thresholds:
    prediction = (val_probs >= t).astype(int)

    result.append({
        "threshold": t,
        "accuracy": accuracy_score(y_val, prediction),
        "precision": precision_score(y_val, prediction, zero_division=0),
        "recall": recall_score(y_val, prediction, zero_division=0),
    })

thresholds_df = pd.DataFrame(result).round(2)
print(thresholds_df.head())

# plotting

plt.figure(figsize=(8, 5))

plt.plot(
    thresholds_df["threshold"],
    thresholds_df[["accuracy", "precision", "recall"]],
    marker="o",
    label=["Accuracy", "Precision", "Recall"]
)
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Validation metrics by threshold")
plt.ylim(0, 1)

plt.legend()
plt.grid(alpha=0.3)
plt.show()