# --- cell 1 ---
import numpy as np

def train(X, y, W, b):
    """
    Train linear regression weights on standardized data.
    
    Args:
        X: numpy array of shape (n_samples, n_features) -- standardized features
        y: numpy array of shape (n_samples,) -- standardized targets
        W: numpy array of shape (n_features,) -- initial random weights
        b: float -- initial bias (0.0)
    
    Returns:
        W: numpy array of shape (n_features,) -- trained weights
        b: float -- trained bias
    """
    # TODO: implement your training strategy here
    # You can use ANY approach: gradient descent, normal equation,
    # momentum, adaptive learning rates, mini-batching, etc.
    
    W_out = W.copy()
    b_out = b

    def grad(X, y_true, W, b):
        y_pred = X @ W + b
        error = y_pred - y_true
        dW = np.mean(X.T * error, axis=1)
        db = np.mean(error)
        return dW, db

    minibatch_size = 128
    n_epochs = 100
    lr = 0.01
    n_samples = X.shape[0]

    for epoch in range(n_epochs):
        rng = np.random.default_rng(seed=epoch)
        indices = rng.permutation(n_samples)
        X_shuffled, y_shuffled = X[indices], y[indices]

        start = 0
        while start < n_samples:
            end = min(start + minibatch_size, n_samples)
            dW, db = grad(X_shuffled[start:end], y_shuffled[start:end], W_out, b_out)
            W_out -= lr * dW
            b_out -= lr * db
            start += minibatch_size

    return W_out, b_out