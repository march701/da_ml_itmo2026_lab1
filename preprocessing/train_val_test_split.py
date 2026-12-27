import numpy as np

def train_val_test_split(
    X,
    y,
    train_size=0.7,
    val_size=0.15,
    seed=100
):
    indices = np.random.default_rng(seed).permutation(len(X))

    train_end = int(len(X) * train_size)
    val_end = train_end + int(len(X) * val_size)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_val = y.iloc[val_idx].copy()
    y_test = y.iloc[test_idx].copy()

    return X_train, X_val, X_test, y_train, y_val, y_test

def train_test_split(
    X,
    y,
    train_size=0.8,
    seed=100
):
    indices = np.random.default_rng(seed).permutation(len(X))

    train_end = int(len(X) * train_size)

    train_idx = indices[:train_end]
    test_idx = indices[train_end:]

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    return X_train, X_test, y_train, y_test