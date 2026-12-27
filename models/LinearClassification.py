import numpy as np


def _margin(y, w, X):
    return y * (X @ w)


def log_loss(y, w, X):
    return np.mean(np.logaddexp(0, -_margin(y, w, X)))


def log_loss_grad(y, w, X):
    return -X.T @ (y * np.exp(-np.logaddexp(0, _margin(y, w, X)))) / len(y)


def hinge_loss(y, w, X):
    return np.mean(np.maximum(0, 1 - _margin(y, w, X)))


def hinge_loss_grad(y, w, X):
    M = _margin(y, w, X)
    mask = M < 1
    return -X[mask].T @ y[mask] / len(y)


def exp_loss(y, w, X):
    return np.mean(np.exp(- _margin(y, w, X)))


def exp_loss_grad(y, w, X):
    return -X.T @ (y * np.exp(-_margin(y, w, X))) / len(y)


def elastic_net(w, l1_ratio):
    l1 = np.mean(np.abs(w))
    l2 = np.mean(w ** 2)
    return l1_ratio * l1 + (1 - l1_ratio) * l2


def elastic_net_grad(w, l1_ratio):
    l1 = np.sign(w) / len(w)
    l2 = 2 * w / len(w)
    return l1_ratio * l1 + (1 - l1_ratio) * l2


_losses = {
    "log": {"loss": log_loss, "grad": log_loss_grad},
    "hinge": {"loss": hinge_loss, "grad": hinge_loss_grad},
    "exp": {"loss": exp_loss, "grad": exp_loss_grad}
}


class LinearClassification:
    def __init__(self, learning_rate, regularization, regularization_strength=0, l1_ratio=0, loss="log", max_iter=10_000):
        self.learning_rate = learning_rate
        if loss not in _losses:
            raise RuntimeError("Not supported loss given")
        self.loss = _losses[loss]["loss"]
        self.grad = _losses[loss]["grad"]
        self.lmda = regularization_strength
        if regularization is None:
            self.lmda = 0
            self.l1_ratio = l1_ratio
        elif regularization == "l1":
            self.l1_ratio = 1
        elif regularization == "l2":
            self.l1_ratio = 0
        elif regularization == "ElasticNet":
            if not 0 <= l1_ratio <= 1:
                raise ValueError("l1_ratio must be in [0, 1]")
            self.l1_ratio = l1_ratio
        else:
            raise RuntimeError("Not supported regularization given")
        self.w = None
        self.history = {
            "iteration": [],
            "loss": [],
            "weights": []
        }
        self.max_iter = max_iter

    def fit(self, X, y, save_history=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        X = np.column_stack([
            np.ones(X.shape[0]),
            X
        ])
        eps = 1e-3
        w = np.ones(X.shape[1])
        self.w = None
        self.history = {"iteration": [], "loss": [], "weights": []}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i in range(self.max_iter):
                loss = self.loss(y, w, X)
                if not np.isfinite(loss):
                    raise FloatingPointError("Non-finite loss during training")
                if save_history:
                    self.history["iteration"].append(i)
                    self.history["loss"].append(loss)
                    self.history["weights"].append(w.copy())
                loss_grad = self.grad(y, w, X)
                reg_grad = np.zeros_like(w)
                reg_grad[1:] = elastic_net_grad(w[1:], self.l1_ratio)
                grad = loss_grad + self.lmda * reg_grad
                if not np.all(np.isfinite(grad)):
                    raise FloatingPointError("Non-finite gradient during training")
                if np.linalg.norm(grad) < eps:
                    break
                w -= self.learning_rate * grad
                if not np.all(np.isfinite(w)):
                    raise FloatingPointError("Non-finite weights during training")
            if not np.isfinite(self.loss(y, w, X)):
                raise FloatingPointError("Non-finite loss after training")
        self.w = w

    def predict(self, X):
        if self.w is None:
            raise RuntimeError("Model is not fitted")
        X = np.asarray(X, dtype=float)

        X = np.column_stack([np.ones(X.shape[0]), X])
        scores = X @ self.w
        return np.where(scores >= 0, 1, -1)
