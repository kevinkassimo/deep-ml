def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    import numpy as np
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    mse_loss = np.square(actual - predicted).sum()
    avg_loss = np.square(actual - np.mean(actual)).sum()
    return 1 - (mse_loss / avg_loss).item()
