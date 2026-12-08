
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    mean = np.mean(y_true)
    SS_res = np.sum(np.square(y_true - y_pred))
    SS_tot = np.sum(np.square(y_true - mean))
    if SS_tot.item() == 0.0:
        SS_tot[0] = 1.0
    return 1 - (SS_res / SS_tot)
