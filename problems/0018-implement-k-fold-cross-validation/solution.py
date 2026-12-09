import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    # Your code here
    indices = np.arange(n_samples, dtype=int)
    if shuffle:
        np.random.shuffle(indices)
    
    chunk_size = n_samples // k
    head_extras = n_samples % k
    cutoffs = np.zeros(k - 1, dtype=int)
    for i in range(k - 1):
        cutoffs[i] = chunk_size * (i + 1) + min(i + 1, head_extras)

    splits = np.split(indices, cutoffs)
    output = []
    for i in range(k):
        train_indices = np.concatenate(splits[:i] + splits[i + 1 :]).tolist()
        output.append((train_indices, splits[i]))
    
    return output


