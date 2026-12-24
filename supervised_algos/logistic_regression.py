import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

rng = np.random.default_rng(42)
N = 4000 # number of appliciants

income = rng.uniform(low=30, high=140, size=N) # incomes in $1.000
debt_ratio = rng.uniform(low=0.05, high=0.7, size=N) # monthly payments / monthly income
late = rng.poisson(0.7, size=N) # count during previous 12 months
loan = rng.uniform(low=5, high=40, size=N) # requested loan in $1.000

# this gives us a positive or negative number
score = -2.3 + 3.5 * (debt_ratio - 0.35) + 0.65 * late - 0.012 * (income - 70) + 0.025 * (loan - 20)

true_risk = 1 / (1 + np.exp(-score)) # sigmoid function converts all values to a probability between
# 0 and 1

outcome = rng.binomial(1, true_risk) # P(y=1) = true_risk, P(y=0) = 1 - true_risk

# saving all data in pandas dataframe
df = pd.DataFrame({
    "income": income,
    "debt_ratio": debt_ratio,
    "late": late,
    "loan": loan,
    "default": outcome
})

df.to_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/simulated_bank.csv", index=False)

print(df.head())


""" Plot to see that the similar appliciants can have different outcomes """

# repaid = df[df["default"] == 0]
# defaulted = df[df["default"] == 1]

# plt.figure(figsize=(10, 5))
# plt.scatter(repaid["debt_ratio"], repaid["income"], color="blue", alpha=0.5, label="Repaid")
# plt.scatter(defaulted["debt_ratio"], defaulted["income"], color="red", alpha=0.5, label="Defaulted")
# plt.xlabel("Debt ratio")
# plt.ylabel("Income ($1.000)")
# plt.title("Similar appliciants can have different outcomes")
# plt.legend()
# plt.show()


""" Sigmoid function plot """

# x_axis = np.linspace(-9, 9, 400)
# sigmoid = 1 / (1 + np.exp(-x_axis))
#
# plt.figure(figsize=(10, 5))
# plt.plot(x_axis, sigmoid, color="blue")
# plt.axhline(y=0.5, linestyle="--")
# plt.xlabel("Score")
# plt.ylabel("Score as probability")
# plt.title("Sigmoid turns a score into probability")
# plt.show()


""" Splitting data and training model """

features = df[["income", "debt_ratio", "late", "loan"]]
target = df["default"]

x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.25, random_state=42, stratify=target
)

scaler = StandardScaler()
model = LogisticRegression()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
model.fit(x_train_scaled, y_train)

print(f"Intercept: {model.intercept_[0]}, Coefficients: {model.coef_[0]}")

risk = model.predict_proba(x_test_scaled)[:, 1]

""" Accuracy - the simplest test """

predicted = (risk >= 0.53).astype(int)
model_accuracy = accuracy_score(y_test, predicted)

print(f"First 10 predicts: {predicted[:10].round(3)} | real outcomes: {y_test[:10].values}")
print(f"Last 10 predicts: {predicted[-10:].round(3)} | real outcomes: {y_test[-10:].values}", end="\n\n")

# dummy model that always predicts 0 (not default)
baseline_model = np.zeros(len(y_test), dtype=int)
baseline_accuracy = accuracy_score(y_test, baseline_model)

print(f"Our model accuracy: {model_accuracy}, baseline accuracy: {baseline_accuracy}", end="\n\n")


""" Confusion matrix and log loss """

# positive case is default = 1 and negative case is default = 0
cm = confusion_matrix(y_test, predicted)
tn, fp, fn, tp = cm.ravel() # unpacking values

print("True negative: ", tn) # true is 0, model predicts 0 (loan repaid successfuly)
print("False positive: ", fp) # true is 0, model predicts 1 (appliciant repaid loan, but model noted default)
print("False negative: ", fn) # true is 1, model predicts 0 (we missed default)
print("True positive: ", tp) # true is 1, model predicts 1 (correctly finded default)

# important metrics that we get from confusion matrix

precision = tp / (tp + fp) # when the model says positive, how often is it right
recall = tp / (tp + fn) # percentage of correctly finded defaults
accuracy = (tn + tp) / len(y_test)

print(f"Model accuracy: {accuracy}")
print("Precision: ", precision)
print("Recall: ", recall, end="\n\n")

# log loss
baseline_risk = np.full(len(y_test), y_train.mean())

print(f"Test cross-entropy: {log_loss(y_test, risk)}")
print(f"Baseline cross-entropy: {log_loss(y_test, baseline_risk)}", end="\n\n")


"""  Training logistic regression ourselves - gradient descent """

X = np.column_stack((np.ones(len(x_train)), x_train_scaled))
y_ndarray = y_train.to_numpy()
weights = np.zeros(X.shape[1])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cross_entropy(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12) # to terminate zeros because log(0) is undefined
    return -np.mean(y * np.log(p) + (1-y) * np.log(1-p))

eta = 0.1
loss_history = []
for _ in range(1000):
    z = X @ weights
    p = sigmoid(z)
    gradient = X.T @ (p - y_ndarray) / len(y_ndarray)
    weights -= eta * gradient
    loss_history.append(cross_entropy(y_ndarray, sigmoid(X @ weights)))

print(f"Optimal weights: {weights}")

# plt.figure(figsize=(8, 5))
#
# plt.plot(loss_history, color="blue")
# plt.xlabel("Gradient descent step")
# plt.ylabel("Cross-entropy")
# plt.title("Loss decreases")
# plt.show()


""" Testing our optimizer """

X_test = np.column_stack((np.ones(len(x_test)), x_test_scaled))
our_risk = sigmoid(X_test @ weights)
our_prediction = (our_risk >= 0.53).astype(int)

print(f"Our optimizer accuracy: {accuracy_score(y_test, our_prediction)}")
print(f"Confusion matrix: {confusion_matrix(y_test, our_prediction)}")
print(f"Cross-entropy: {log_loss(y_test, our_risk)}")