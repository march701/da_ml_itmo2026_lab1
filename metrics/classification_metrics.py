import numpy as np

def accuracy(y_true, y_pred):
    return np.mean(y_pred == y_true)

def precision(y_true, y_pred):
    tp = np.sum(((y_true == 1) & (y_pred == 1)), axis=0)
    fp = np.sum(((y_true == -1) & (y_pred == 1)), axis=0)
    return tp / (tp + fp) if tp + fp else 0.0

def recall(y_true, y_pred):
    tp = np.sum(((y_true == 1) & (y_pred == 1)), axis=0)
    fn = np.sum(((y_true == 1) & (y_pred == -1)), axis=0)
    return tp / (tp + fn) if tp + fn else 0.0

def f1(y_true, y_pred):
    pr = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    return 2 * pr * rec / (pr + rec) if pr + rec else 0.0
