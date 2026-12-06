def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    import numpy as np
    factors = np.asarray(factors, dtype=float)
    return np.power(np.prod(factors), 1/len(factors))
