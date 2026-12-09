import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    # Your code here
    SS_res = np.mean(np.square(y_true - (X @ w)))
    l2_reg = alpha * np.sum(np.square(w))
    return SS_res + l2_reg