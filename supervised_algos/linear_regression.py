import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error as mse, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures



""" 1. Methods to find intercept and coefficient """

###############################################################

# 1. Closed form solution

x = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([52, 55, 60, 64, 70, 74, 79, 83], dtype=float)
# n = len(x)
#
# x_mean = np.mean(x)
# y_mean = np.mean(y)
#
# beta_1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
# beta_0 = y_mean - beta_1 * x_mean
#
# print(f"Optimal weights: beta_0={beta_0}, beta_1={beta_1}")
#
# y_predicted = beta_0 + beta_1 * x
# print(f"Model prediction: {y_predicted}")
#
# MSE = 1 / n * np.sum((y - y_predicted) ** 2)
# print(f"Mean squared error: {MSE}")
#
# fig, ax = plt.subplots(figsize=(8, 6))
# ax.scatter(x=x, y=y, c="blue", label="Data")
# ax.plot(x, y_predicted, c="red", label="Regression line")
# ax.set(xlabel="hours", ylabel="grade")
# plt.legend()
# plt.show()

def predict(hours: int):
    prediction = beta_0 + beta_1 * hours
    return prediction

# print(f"Grade for 9 hours: {predict(9)}")


# 2. Gradient descent

def gradient_descent(
        x: np.ndarray,
        y: np.ndarray,
        eta=0.01,
        iterations=1000
):
    n_samples, n_features = x.shape
    X = np.column_stack((np.ones(n_samples), x))
    weights = np.zeros(X.shape[1])
    for it in range(iterations):
        y_predict = X @ weights
        errors = y_predict - y
        gradient = (2 / n_samples) * X.T @ errors
        weights -= eta * gradient
        if it % 200 == 0:
            print(f"Mean squared error: {np.mean(errors ** 2)}")

    return tuple(weights)


gd_b0, gd_b1 = gradient_descent(x[:, None], y)

# print(f"Closed form:      b0={beta_0:.4f}, b1={beta_1:.4f}")
print(f"Gradient descent: b0={gd_b0:.4f}, b1={gd_b1:.4f}")


###############################################################

""" 2. Model training """

###############################################################

# generating data

rng = np.random.default_rng(42)
beta_0, beta_1 = 30, 2.2
area = rng.uniform(40, 140, 120)
true_mean = beta_0 + beta_1 * area
true_error = rng.normal(0, 20, 120)
price = true_mean + true_error

# plt.scatter(area, price, color="blue", label="True Price")
# plt.plot(area, true_mean, color="red", label="True mean")
# plt.xlabel("Area")
# plt.ylabel("Price")
# plt.legend()
# plt.show()


# splitting data into train and test parts

train_ids, test_ids = train_test_split(
    np.arange(len(area)), test_size=0.25, random_state=7
)

X_train = area[train_ids].reshape(-1, 1)
X_test = area[test_ids].reshape(-1, 1)
Y_train = price[train_ids]
Y_test = price[test_ids]

# training model on train data

model = LinearRegression()
model.fit(X_train, Y_train)
pred_train = model.predict(X_train)
pred_test = model.predict(X_test)
print(f"True line: {beta_0} + {beta_1} * x")
print(f"Learned line: {model.intercept_} + {model.coef_[0]} * x")
print(f"Predicted average for 70m²: ${model.predict([[70]])[0]:,.0f}")

# visualizing

# plt.figure(figsize=(9, 4))
# plt.scatter(X_train[:, 0], Y_train, label="Training data")
# plt.scatter(X_test[:, 0], Y_test, marker="x", label="Test data")
# plt.plot(area, model.predict(area.reshape(-1, 1)), lw="2.5", label="Fitted line")
# plt.plot(area, beta_0 + beta_1 * area, linestyle="--", label="True mean line")
# plt.xlabel("Apartment area (m²)")
# plt.ylabel("Price ($1,000s)")
# plt.legend()
# plt.tight_layout()
# plt.show()


###############################################################


""" 3. Error vs residual """


###############################################################

residuals = Y_train - pred_train
comparison = pd.DataFrame({
    "area_m2": X_train[:, 0],
    "true_price": Y_train,
    "true_mean": true_mean[train_ids],
    "true_error": true_error[train_ids],
    "predicted_line": pred_train,
    "residual": residuals
})

print(comparison.head())

i = np.argmax(np.abs(true_error[train_ids])) # index of max error
x0, y0 = X_train[i, 0], Y_train[i] # respectively the area and the price of that house
true0, fitted0 = true_mean[train_ids[i]], pred_train[i]

# plt.figure(figsize=(9, 4))
# plt.plot(area, true_mean, linestyle="--", c="orange", label="True mean")
# plt.plot(area, model.predict(area[:, None]), label="Learned line")
# plt.scatter([x0], [y0], s=100, label="Observed sale")
# plt.vlines(x0, min(y0, true0), max(y0, true0), linewidth=2, color="green", label="True error")
# plt.vlines(x0+2, min(y0, fitted0), max(y0, fitted0), linewidth=2, color="red", label="Residual")
# plt.xlim(x0-25, x0+25)
# plt.xlabel("Area (m²)")
# plt.ylabel("Price ($1,000s)")
# plt.tight_layout()
# plt.legend()
# plt.show()


###############################################################


""" 4. Why the sum of signed residuals is a bad score """


###############################################################

# for example lets take some details from our housing data

actual_prices = Y_train[:5]
predicted_prices = pred_train[:5]

# calculating residuals

e = actual_prices - predicted_prices
print(f"Residuals: {e}")

# residuals sum, SSE, MSE and RMSE

print(f"Residuals sum: {np.sum(e)}")
print(f"Sum squared error (SSE): {np.sum(e**2)}")
print(f"Mean squared error (MSE): {np.mean(e**2)}")
print(f"Root mean squared error (RMSE): {np.sqrt(np.mean(e**2))}")

# plt.figure(figsize=(12, 4))
# plt.bar([f"House {i}" for i in range(1, 6)], e)
# plt.axhline(0, color="black", linestyle="--")
# plt.ylabel("Residuals")
# plt.show()

"""
In this case, yes, most residuals are negative. However, if there are, for example residuals +10 
and -10, their sum is zero. This is bad, because it does not show us whether our model is good or not.
"""

###############################################################


""" 5. SSE, MSE, RMSE """


###############################################################

sse = np.sum((Y_train - pred_train)**2)
print(f"Train SSE: {sse}")
print(f"Train MSE: {mse(Y_train, pred_train)}")
print(f"Test MSE: {mse(Y_test, pred_test)}")
print(f"Test RMSE: {np.sqrt(mse(Y_test, pred_test))}")
print(f"Baseline MSE: {mse(Y_test, np.full_like(Y_test, Y_train.mean()))}")

slopes = np.linspace(model.coef_[0] - 0.65, model.coef_[0] + 0.65, 150)
x, y = X_train[:, 0], Y_train
sse_values = np.array([ np.sum((y - (y.mean() - s * x.mean()) - s * x)**2) for s in slopes ])

# plt.plot(slopes, sse_values, label='SSE')
# plt.plot(slopes, sse_values / len(y), label='MSE')
# plt.axvline(model.coef_[0], ls='--', label='Best slope')
# plt.yscale('log')
# plt.legend()
# plt.show()

###############################################################


""" 6. Ploting residuals and show their distribution """


###############################################################

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(x=X_train[:, 0], y=residuals, alpha=0.65)
ax[0].axhline(0, linestyle="--")
ax[0].set(xlabel="Area (m²)", ylabel="Residual ($1,000s)", title="Residuals vs Area")
ax[1].hist(residuals, bins=15, density=True, alpha=0.65)
ax[1].set(xlabel="Residuals", ylabel="Density", title="Residuals Distribution")
plt.tight_layout()
plt.show()

###############################################################


""" 7. Polynomial regression """


###############################################################

# example how PolynomialFeatures() works

example_x = np.array([[-1.0], [0.0], [2.0]])
maker2 = PolynomialFeatures(degree=2, include_bias=False)
print(f"Original x: {example_x}")
print(f"Polynomial features x, x²: {maker2.fit_transform(example_x)}")

rng2 = np.random.default_rng(2028)
x_small = rng2.uniform(-1, 1, 18)
y_small = 2 + 3 * x_small + rng2.normal(0, 0.5, 18)
x_grid = np.linspace(-1, 1, 300)
y_grid = 2 + 3 * x_grid + rng2.normal(0, 0.5, 300)

# plt.figure(figsize=(10, 4))
# plt.scatter(x_small, y_small, label="18 training points", zorder=5)
# plt.plot(x_grid, 2 + 3 * x_grid, linestyle="--", label="True straight-line mean")
# for degree in [1, 12]:
#     maker = PolynomialFeatures(degree=degree, include_bias=False)
#     A = maker.fit_transform(x_small[:, None])
#     B = maker.transform(x_grid[:, None])
#     model = LinearRegression()
#     model.fit(A, y_small)
#     train_mse = mse(y_small, model.predict(A))
#     test_mse = mse(y_grid, model.predict(B))
#     plt.plot(
#         x_grid,
#         model.predict(B),
#         label=f"Degree: {degree}, train mse: {train_mse:.2f}, test mse: {test_mse:.2f}"
#     )
# plt.xlabel("Scaled x")
# plt.ylabel("Target")
# plt.legend(fontsize=9)
# plt.tight_layout()
# plt.show()



###############################################################

""" Final example model in real data """

###############################################################

from sklearn.datasets import load_diabetes

# loading data

data = load_diabetes(as_frame=True)
X = data.data # features (10)
y = data.target # target

print(f"Samples count: {X.shape[0]}, Features count: {X.shape[1]}")
print(f"NaN count: {X.isna().sum().sum()}")

# data splitting

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train data len: {len(X_train)}, Test data len: {len(X_test)}")

# model training

model = LinearRegression()
model.fit(X_train, y_train)
print(f"Intercept: {model.intercept_}")
print({key: value for key, value in zip(X.columns, model.coef_.round(1))})

# predictions

pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

# mse, sse, residuals e.t.c.

def calculate_metrics(y_true, y_pred):
    residual = y_true - y_pred
    sse = np.sum(residual**2)
    mse = sse / len(y_true)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return sse, mse, rmse, r2

# applying function

for name, true, pred in [("Train", y_train, pred_train), ("Test", y_test, pred_test)]:
    sse, mse, rmse, r2 = calculate_metrics(true, pred)
    print(f"Name: {name}, SSE={sse:.0f}, MSE={mse:.0f}, RMSE={rmse:.2f}, R2={r2:.2f}")

# overfit checking

_, _, rmse_train, r2_train = calculate_metrics(y_train, pred_train)
_, _, rmse_test, r2_test = calculate_metrics(y_test, pred_test)

print(f"R2 difference: {np.round(r2_train - r2_test, 2)}")
print(f"Rmse ratio: {np.round(rmse_train / rmse_test, 2)}")

# baseline and model rmse comparison

baseline = np.full(len(y_test), y_train.mean())
_, _, baseline_rmse, _ = calculate_metrics(y_test, baseline)
print(f"Baseline rmse: {np.round(baseline_rmse, 2)}")


# model work with only 3 features

features = ["bmi", "bp", "s5"]

Xtr, Xte, Ytr, Yte = train_test_split(
    X[features], y, test_size=0.2, random_state=42
)

m = LinearRegression()
m.fit(Xtr, Ytr)

for name, true, pred in [("Train", Ytr, m.predict(Xtr)), ("Test", Yte, m.predict(Xte))]:
    sse, mse, rmse, r2 = calculate_metrics(true, pred)
    print(f"Name: {name}, SSE={sse:.0f}, MSE={mse:.0f}, RMSE={rmse:.2f}, R2={r2:.2f}")

# As we can see, with 3 features we get almost the same RMSE and R² as with 10 features.
# This means that the other 7 features play almost no role

# plotting residuals

res = y_test - pred_test

# fig, ax = plt.subplots(1, 2, figsize=(12, 5))
# ax[0].scatter(x=pred_test, y=res, alpha=0.7)
# ax[0].axhline(y=0, linestyle="--")
# ax[0].set(xlabel="Predicted value", ylabel="Residual")
# ax[1].hist(res, bins=30, density=True)
# plt.show()