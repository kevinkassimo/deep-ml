import numpy as np

def to_categorical(x, n_col=None):
    # Your code here
    if n_col is None:
        n_col = max(x) + 1
    
    enc_map = np.eye(n_col)
    return enc_map[x]