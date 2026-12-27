import numpy as np

class LinearRegressionRidgeMatrix:
    def __init__(self, lmda=0, intercept=True):
        self.lmda = lmda
        self.b = None
        self.intercept = intercept

    def fit(self, X, y):
        X_ = np.asarray(X, dtype=float)
        y_ = np.asarray(y, dtype=float)

        if self.intercept:
            X_ = np.column_stack([
                np.ones(X_.shape[0]),
                X_
            ])

        I = np.eye(X_.shape[1])
        if self.intercept:
            I[0, 0] = 0

        if self.lmda == 0:
            self.b = np.linalg.pinv(X_) @ y_
        else:
            A = X_.T @ X_ + self.lmda * I
            c = X_.T @ y_
            self.b = np.linalg.solve(A, c)

        return self

    def predict(self, X):
        X_ = np.asarray(X, dtype=float)

        if self.intercept:
            X_ = np.column_stack([
                np.ones(X_.shape[0]),
                X_
            ])
        return X_ @ self.b