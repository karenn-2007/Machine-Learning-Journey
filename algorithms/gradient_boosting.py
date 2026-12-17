import numpy as np
from sklearn.tree import DecisionTreeRegressor


# Our own realization

class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.eta = learning_rate
        self.max_depth = max_depth

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y, dtype=float)
        n_samples = x.shape[0]

        self.initial_ = np.mean(y) # as first prediction were taking mean of y
        F = np.full(n_samples, self.initial_)

        self.trees_ = [] # here we can collect all trees
        for _ in range(self.n_estimators):
            residuals = y - F # negative gradient of loss function by F
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(x, residuals) # features of tree are x and target is residuals
            F += self.eta * tree.predict(x) # updating prediction on every step
            self.trees_.append(tree)

    def predict(self, x):
        pass

