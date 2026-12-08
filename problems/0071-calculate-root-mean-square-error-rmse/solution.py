
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    if y_true.shape != y_pred.shape or len(y_true) == 0:
        raise ValueError
    rmse_res = np.sqrt(np.mean(np.square(y_true - y_pred)))
    return round(rmse_res,3)
