# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    """Split rows into train/val/test folds, fit something on the training fold, predict the test fold.

    Returns
    -------
    test_predictions : np.ndarray, shape (len(test_idx),)
    train_idx, val_idx, test_idx : 1-D integer arrays forming a partition of range(len(y))
    """
    N = len(y)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.arange(N, dtype=int))
    cutoffs = np.cumsum(np.asarray([int(N * train_frac), int(N * val_frac)]))
    train_indices, val_indices, test_indices = np.split(indices, cutoffs)
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    def fit_and_predict(X_train, y_train, X_test):
        def with_bias(X):
            return np.column_stack((X, np.ones((X.shape[0], 1))))
        W, _, _, _ = np.linalg.lstsq(with_bias(X_train), y_train)
        return with_bias(X_test) @ W
    
    return fit_and_predict(X_train, y_train, X_test), train_indices, val_indices, test_indices