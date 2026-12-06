def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    import numpy as np
    values = np.asarray(values)
    return np.std(values)
