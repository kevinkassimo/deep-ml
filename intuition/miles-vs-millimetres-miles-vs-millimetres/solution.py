import numpy as np

def rescale(known, listings):
    # known: the houses on the books, one row each: [price, rooms, km to the station] (a numpy array)
    # listings: this week's new listings, the same three columns (a numpy array)
    # return known, listings: both tables, rescaled so every column counts fairly
    # combined = np.vstack((known, listings))
    mean = np.mean(known, axis=0)
    std = np.std(known, axis=0)

    return (known - mean) / std, (listings - mean) / std
