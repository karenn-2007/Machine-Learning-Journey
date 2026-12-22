import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.datasets import make_regression, make_classification

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# simulating some data for regression

X_reg, y_reg = make_regression(n_samples=1000, n_features=10, noise=15, random_state=42)

X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# simulating data for classification

X_clf, y_clf = make_classification(
    n_samples=50_000, n_features=30, n_informative=15,
    random_state=42, n_redundant=5, flip_y=0.03
)

X_clf_tr, X_clf_te, y_clf_tr, y_clf_te = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

# My own realization for regression gradient boosting

class GradientBoostingRegressorOwn:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.eta = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.initial_ = None
        self.trees_ = []  # here we can collect all the trees

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y, dtype=float)
        n_samples = x.shape[0]

        self.initial_ = np.mean(y) # as first prediction were taking mean of y
        F = np.full(n_samples, self.initial_)

        for _ in range(self.n_estimators):
            residuals = y - F # negative gradient of loss function by F
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(x, residuals) # features of tree are x and target is residuals
            F += self.eta * tree.predict(x) # updating prediction on every step
            self.trees_.append(tree)

    def predict(self, x):
        x = np.asarray(x)
        F_0 = np.full(x.shape[0], self.initial_)
        for tree in self.trees_:
            predicted_residual = tree.predict(x)
            F_0 += self.eta * predicted_residual
        return F_0


my_regressor = GradientBoostingRegressorOwn()
sklearn_regressor = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# fitting models
my_regressor.fit(X_reg_tr, y_reg_tr)
sklearn_regressor.fit(X_reg_tr, y_reg_tr)

my_pred = my_regressor.predict(X_reg_te)
sklearn_pred = sklearn_regressor.predict(X_reg_te)

# comparing
print(f"My model MSE: {mean_squared_error(my_pred, y_reg_te)}")
print(f"Sklearn model MSE: {mean_squared_error(sklearn_pred, y_reg_te)}", end="\n\n")



# My own realization for classification gradient boosting

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logit(p):
    return np.log(p / (1 - p))

class GradientBoostingClassifierOwn:
    def __init__(self, n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.eta = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.initial_ = None
        self.trees_ = []

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        n_samples = x.shape[0]

        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6) # to be safe from log(0) and division by zero
        self.initial_ = logit(p0)
        Z = np.full(n_samples, self.initial_)
        for _ in range(self.n_estimators):
            p = sigmoid(Z) # probabilities
            negative_gradient = y - p

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=self.random_state
            )
            tree.fit(x, negative_gradient) # training tree on the gradients

            Z += self.eta * tree.predict(x) # updating previous prediction
            self.trees_.append(tree)

    def predict_proba(self, x):
        x = np.asarray(x)
        Z0 = np.full(x.shape[0], self.initial_)
        for tree in self.trees_:
            Z0 += self.eta * tree.predict(x)
        proba = sigmoid(Z0)

        return np.column_stack([1 - proba, proba]) # first column is prob of being from 0 class and second
        # being from 1 class

    def predict(self, x):
        probs = self.predict_proba(x)[:, 1]

        return (probs >= 0.5).astype(int)


my_classifier = GradientBoostingClassifierOwn()
sklearn_classifier = GradientBoostingClassifier(
    n_estimators=my_classifier.n_estimators,
    learning_rate=my_classifier.eta,
    max_depth=my_classifier.max_depth,
    random_state=my_classifier.random_state
)

my_classifier.fit(X_clf_tr, y_clf_tr)
sklearn_classifier.fit(X_clf_tr, y_clf_tr)

my_clf_pred = my_classifier.predict(X_clf_te)
sklearn_clf_pred = sklearn_classifier.predict(X_clf_te)

# comparing by accuracy
print(f"My classifier accuracy: {accuracy_score(y_clf_te, my_clf_pred)*100}%")
print(f"Sklearn classifier accuracy: {accuracy_score(y_clf_te, sklearn_clf_pred)*100}%", end="\n\n")

# comparing by precision-recall
my_precision = precision_score(y_clf_te, my_clf_pred)
sklearn_precision = precision_score(y_clf_te, sklearn_clf_pred)

my_recall = recall_score(y_clf_te, my_clf_pred)
sklearn_recall = recall_score(y_clf_te, sklearn_clf_pred)

print(f"My classifier` precision={my_precision*100}%, recall={my_recall*100}%")
print(f"Sklearn classifier` precision={sklearn_precision*100}%, recall={sklearn_recall*100}%")




# XGBoost, LightGBM, CatBoost

models = {
    "Simple GB": GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=3, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=4,
        random_state=42, n_jobs=-1
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=300, learning_rate=0.1, num_leaves=15,
        random_state=42, n_jobs=-1, verbose=-1
    ),
    "CatBoost": CatBoostClassifier(
        iterations=300, learning_rate=0.1, depth=4,
        random_seed=42, verbose=False, allow_writing_files=False
    )
}

rows = []
for name, model in models.items():
    start = time.perf_counter()
    model.fit(X_clf_tr, y_clf_tr)
    fit_time = time.perf_counter() - start

    probs = model.predict_proba(X_clf_te)[:, 1]
    predicts = (probs >= 0.5).astype(int)
    row = {
        "name": name,
        "fit_time": fit_time,
        "accuracy": accuracy_score(y_clf_te, predicts),
        "roc_auc": roc_auc_score(y_clf_te, probs),
    }
    rows.append(row)

res = pd.DataFrame(rows, columns=["name", "fit_time", "accuracy", "roc_auc"])

print(res)