import numpy as np

def random_split(data: np.ndarray, train_frac: float, validation_frac: float, seed: int = 123) -> list:
    """
    Randomly split a dataset into train, validation, and test subsets.
    """
    # Your code here
    rng = np.random.default_rng(seed)
    data = rng.permutation(data)
    cutoffs = (np.asarray([train_frac, validation_frac], dtype=float) * len(data)).astype(int)
    return np.split(data, np.cumsum(cutoffs))