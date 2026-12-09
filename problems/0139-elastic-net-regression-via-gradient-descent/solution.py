import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0

    for _ in range(max_iter):
        old_w = w.copy()
        res = X @ w + b - y
        dw = (X.T @ res) / n_samples + alpha1 * np.sign(w) + 2 * alpha2 * w
        db = np.sum(res) / n_samples
        w -= learning_rate * dw
        b -= learning_rate * db
        if np.linalg.norm(dw, ord=1) < tol:
            break
    
    return w, b
