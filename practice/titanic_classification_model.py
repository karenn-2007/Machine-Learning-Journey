import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate,
    cross_val_score, GridSearchCV, RandomizedSearchCV,
)
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score,
    precision_score, recall_score, make_scorer
)
from scipy.stats import randint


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

train_probabilities = tree_model.predict_proba(X_train)[:, 1]
val_probabilities = tree_model.predict_proba(X_val)[:, 1]

print("********** Decision Tree **********")
print(f"Train accuracy: {accuracy_score(y_train, pred_train) * 100}%")
print(f"Validation accuracy: {accuracy_score(y_val, pred_val) * 100}%", end="\n\n")

# baseline model accuracy vs our model accuracy

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

print(f"Baseline accuracy: {dummy.score(X_val, y_val) * 100}%", end="\n\n")

cm = confusion_matrix(y_val, pred_val)
tn, fp, fn, tp = cm.ravel()

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * (precision * recall) / (precision + recall)
roc_auc = roc_auc_score(y_val, val_probabilities)

print(f"Validation data: precision={precision:.2f}, recall={recall:.2f}, ROC-AUC={roc_auc:.2f}", end="\n\n")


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
print(thresholds_df, end="\n\n")

# plotting

# fig, ax = plt.subplots(1, 2, figsize=(14, 5))
#
# ax[0].plot(
#     thresholds_df["threshold"],
#     thresholds_df[["accuracy", "precision", "recall"]],
#     marker="o",
#     label=["Accuracy", "Precision", "Recall"]
# )
# ax[0].set_xlabel("Threshold")
# ax[0].set_ylabel("Score")
# ax[0].set_title("Validation metrics by threshold")
# ax[0].set_ylim(0, 1)
#
# ax[0].legend()
# ax[0].grid(alpha=0.3)


# ******************** Overfitting visualization for biger depths **********************

# full depth tree
full_tree = Pipeline([
    ("prep", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])
full_tree.fit(X_train, y_train)

print(f"Full tree accuracy on train data: {full_tree.score(X_train, y_train) * 100}%, "
      f"on validation data: {full_tree.score(X_val, y_val) * 100}%", end="\n\n")

depths = range(1, 15)
train_acc, val_acc = [], []

for depth in depths:
    tree = Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    tree.fit(X_train, y_train)

    train_acc.append(tree.score(X_train, y_train))
    val_acc.append(tree.score(X_val, y_val))

# ax[1].plot(depths, train_acc, label="Train accuracy")
# ax[1].plot(depths, val_acc, label="Validation accuracy")
# ax[1].set_xlabel("Depth")
# ax[1].set_ylabel("Accuracy")
# ax[1].set_title("Overfitting by changing the tree depth")
# ax[1].legend()
#
# plt.show()



# Random Forest model


rf_model = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    ))
])
rf_model.fit(X_train, y_train)

# function to calculate metrics
def evaluate(model, X, y, name):
    pred = model.predict(X)
    p_pred = model.predict_proba(X)[:, 1]

    print(
        f"{name}: "
        f"accuracy: {accuracy_score(y, pred):.2f}, "
        f"precision: {precision_score(y, pred, zero_division=0):.2f}, "
        f"recall: {recall_score(y, pred, zero_division=0):.2f}, "
        f"ROC-AUC: {roc_auc_score(y, p_pred):.2f}"
    )

print("******* Models comparison on validation data *******")
print(f"Baseline model accuracy: {dummy.score(X_val, y_val)}")
evaluate(tree_model, X_val, y_val, f"Decision tree with {tree_model.named_steps["model"].max_depth}")
evaluate(rf_model, X_val, y_val,
         f"Random forest with {rf_model.named_steps["model"].n_estimators} trees "
         f"and {rf_model.named_steps["model"].max_depth} depth")
print()


# thresholds experiment in random forest

rf_val_probs = rf_model.predict_proba(X_val)[:, 1]

result = []
for t in thresholds:
    pred = (rf_val_probs >= t).astype(int)

    result.append({
        "threshold": t,
        "accuracy": accuracy_score(y_val, pred),
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
    })

print(pd.DataFrame(result).round(2), end="\n\n")


# cross-validation for more efficient test


X_con = pd.concat([X_train, X_val])
y_con = pd.concat([y_train, y_val])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# hyperparameter tuning for random forest model

param_distros = {
    "model__n_estimators": [300],
    "model__max_depth": [3, 4, 5, 6, 7, 8, 9, None],
    "model__min_samples_leaf": randint(1, 20),
    "model__max_features": ["sqrt", "log2"]
}

rf_search = RandomizedSearchCV(
    estimator=clone(rf_model),
    param_distributions=param_distros,
    n_iter=60,
    cv=cv,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)
rf_search.fit(X_con, y_con)

print(f"Best hyperparameters for random forest: {rf_search.best_params_}")
print(f"Best score: {rf_search.best_score_}")

best_rf = rf_search.best_estimator_

# all created models
models = {
    "Baseline": dummy,
    "Decision tree(depth=4)": tree_model,
    "Decision tree(full depth)": full_tree,
    "Random forest": rf_model,
    "Best random forest": best_rf
}

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": "roc_auc",
}

rows = []
for name, model in models.items():
    scores = cross_validate(
        model, X_con, y_con,
        cv=cv, scoring=scoring, return_train_score=True
    )
    row = {"model": name, "train_accuracy": scores["train_accuracy"].mean()}
    for metric in scoring:
        row[metric] = scores[f"test_{metric}"].mean()
    rows.append(row)

cv_results = pd.DataFrame(rows).set_index("model").round(3)
print(cv_results)

# cost complexity pruning for our full depth tree

X_con_encoded = clone(preprocessor).fit_transform(X_con)

path = DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(X_con_encoded, y_con)

alphas = np.unique(np.clip(path.ccp_alphas[:-1], 0, None))
print(f"Number of candidate alphas: {len(alphas)}")

# finding the best alpha and training model with that alpha

alpha_search = GridSearchCV(
    estimator=clone(full_tree),
    param_grid={"model__ccp_alpha": alphas},
    cv=cv,
    scoring="accuracy",
    return_train_score=True,
    n_jobs=-1
)
alpha_search.fit(X_con, y_con)

best_alpha = alpha_search.best_params_["model__ccp_alpha"]
pruned_tree = alpha_search.best_estimator_ # best pruned tree

print(f"Best alpha: {best_alpha:.3f}")
print(f"Best score: {alpha_search.best_score_:.3f}")


# comparing full fitted and finded best-pruned trees

for name, pipe in [("Full fitted", full_tree), ("Pruned", pruned_tree)]:
    tree = pipe.named_steps["model"]
    print(f"Name: {name}` depth={tree.get_depth()}, leaves={tree.get_n_leaves()}, "
          f"train accuracy={pipe.score(X_con, y_con):.3f}")

# visualization, that alpha ~ 0 brings to overfitting, mean alpha brings to lower train accuracy and
# higher cv accuracy, and big alpha brings to underfitting (both train and cv accuracies are small)

res = alpha_search.cv_results_

# plt.figure(figsize=(10, 5))
#
# plt.plot(alphas, res["mean_train_score"], label="Train accuracy")
# plt.plot(alphas, res["mean_test_score"], label="Test accuracy")
# plt.axvline(x=best_alpha, color="gray", linestyle="--", label="Best alpha")
# plt.xscale("symlog", linthresh=0.001)
# plt.xlabel("ccp_alpha")
# plt.ylabel("Accuracy score")
# plt.title("Cost complexity pruning")
#
# plt.legend()
# plt.show()




# based on cross-validation results, the best model is tuned random forest, so we take it as final model

evaluate(best_rf, X_test, y_test, name="Best model metrics on test data")