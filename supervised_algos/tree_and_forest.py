import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, average_precision_score, recall_score
)


data = pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/simulated_bank.csv")
data = pd.DataFrame(data)

print(data.head())

samples = data.drop(columns="default").to_numpy()
target = data["default"].to_numpy()

x_train, x_test, y_train, y_test = train_test_split(
    samples, target, test_size=0.2, random_state=42, stratify=target
)

# 1. My own realization (tree)

# computing group impurity
def gini(y: np.ndarray):
    unique_values, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p ** 2)

# best question.Returns (feature, threshold, impurity)
def best_split(x: np.ndarray, y: np.ndarray):
    best = (None, None, gini(y))
    for f in range(x.shape[1]):
        values = np.unique(x[:, f])
        thresholds = (values[:-1] + values[1:]) / 2
        for t in thresholds:
            condition = x[:, f] <= t
            left_y, right_y = y[condition], y[~condition]
            gini_l, gini_r = gini(left_y), gini(right_y)
            total_gini = (len(left_y) * gini_l + len(right_y) * gini_r) / len(y)
            if total_gini < best[2]:
                best = (f, t, total_gini)

    return best

print(f'Initial root impurity: {gini(target)}')
print(f'Best root question impurity: {best_split(samples, target)}')

def majority_class(y):
    values, counts = np.unique(y, return_counts=True)
    return values[np.argmax(counts)]

def build_tree(
        x,
        y,
        depth=0,
        max_depth=3,
        min_samples=10
):
    # recursion base case
    if len(np.unique(y)) == 1 or depth >= max_depth or len(y) < min_samples:
        return {"leaf": True, "prediction": majority_class(y), "n": len(y)}

    f, t, score = best_split(x, y)

    if f is None:
        return {"leaf": True, "prediction": majority_class(y), "n": len(y)}

    mask = x[:, f] <= t

    return {
        "leaf": False,
        "feature": f,
        "threshold": float(t),
        "left":  build_tree(x[mask],  y[mask],  depth + 1, max_depth, min_samples),
        "right": build_tree(x[~mask], y[~mask], depth + 1, max_depth, min_samples),
    }

def print_tree(tree, names, indent=""):
    if tree["leaf"]:
        print(f"{indent}-> predict {tree['prediction']} (n={tree['n']})")
        return
    name = names[tree["feature"]]
    print(f"{indent}if {name} <= {tree['threshold']:.3f}:")
    print_tree(tree["left"], names, indent + "    ")
    print(f"{indent}else:")
    print_tree(tree["right"], names, indent + "    ")

def predict_one(tree, row):
    while not tree["leaf"]:
        if row[tree["feature"]] <= tree["threshold"]:
            tree = tree["left"]
        else:
            tree = tree["right"]
    return tree["prediction"]

def predict(tree, x):
    return np.array([predict_one(tree, row) for row in x])

my_tree = build_tree(x_train, y_train, max_depth=3, min_samples=10)

# 2. Scikit-learn model (tree)

clf = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=10,
    random_state=42
)
clf.fit(x_train, y_train)

# predicitions
model_predict = clf.predict(x_test)
my_predict = predict(my_tree, x_test)

# compare models
print(f"My model accuracy: {accuracy_score(y_test, my_predict)}")
print(f"Sklearn model accuracy: {accuracy_score(y_test, model_predict)}")
print(f"Similar predictions percantage: {(model_predict == my_predict).mean()}")

print(f"My model: {classification_report(y_test, my_predict)}")
print(f"Sklearn model: {classification_report(y_test, model_predict)} ")

# compare one of models with dummy model
dummy_model = DummyClassifier(strategy="most_frequent")
dummy_model.fit(x_train, y_train)

dummy_predict = dummy_model.predict(x_test)
print(f"Dummy model accuracy: {accuracy_score(y_test, dummy_predict)}")
print(f"***** Dummy model *****")
print(classification_report(y_test, dummy_predict, zero_division=0))

# printing both trees
names = list(data.drop(columns="default").columns)
print("***** My tree *****")
print_tree(my_tree, names)

print("***** Sklearn tree *****")
print(export_text(clf, feature_names=names))


# let's see how tree depth affects overfitting

depths = range(1, 21)
train_acc, test_acc, train_auc, test_auc = [], [], [], []

for depth in depths:
    m = DecisionTreeClassifier(max_depth=depth, random_state=42)
    m.fit(x_train, y_train)
    train_acc.append(m.score(x_train, y_train))
    test_acc.append(m.score(x_test, y_test))
    train_auc.append(roc_auc_score(y_train, m.predict_proba(x_train)[:, 1]))
    test_auc.append(roc_auc_score(y_test, m.predict_proba(x_test)[:, 1]))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(depths, train_acc, label="train accuracy")
axes[0].plot(depths, test_acc, label="test accuracy")
axes[0].set_title("Accuracy")

axes[1].plot(depths, train_auc, label="train auc")
axes[1].plot(depths, test_auc, label="test auc")
axes[1].set_title("Roc Auc")

for ax in axes:
    ax.set_xlabel("depth")
    ax.set_xticks(list(depths)[::2])
    ax.grid(alpha=0.3)
    ax.legend()

plt.show()


# 3. Random forest

forest = RandomForestClassifier(
    n_estimators=100,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
forest.fit(x_train, y_train)

forest_predict = forest.predict(x_test)

print(f"Random forest: {classification_report(y_test, forest_predict)}")


# change in recall depending on threshold

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
proba = forest.predict_proba(x_test)[:, 1]
for t in thresholds:
    prediction = (proba >= t).astype(int)
    print(f"Threshold {t}: recall={recall_score(y_test, prediction)}, flagged={prediction.mean()}")



# models comparison

print("***** Model comparison *****")
models = {
    "tree depth 3": DecisionTreeClassifier(max_depth=3, random_state=42),
    "tree full depth": DecisionTreeClassifier(random_state=42),
    "random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "balanced forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                              class_weight="balanced_subsample", random_state=42, n_jobs=-1),
}

for name, model in models.items():
     model.fit(x_train, y_train)
     p_train = model.predict_proba(x_train)[:, 1]
     p_test = model.predict_proba(x_test)[:, 1]
     print(f"{name} trainAUC={roc_auc_score(y_train, p_train):.3f}  "
           f"testAUC={roc_auc_score(y_test, p_test):.3f}  "
           f"PR-AUC={average_precision_score(y_test, p_test):.3f}  ")