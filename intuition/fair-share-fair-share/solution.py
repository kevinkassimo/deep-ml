def typical(values):
    # values: a list of numbers
    # return one number that stands for the whole list
    import numpy as np
    values = np.asarray(values, dtype=float)
    return np.mean(values).item()
