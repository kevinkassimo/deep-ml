import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Impute missing values in a 2D array using the specified strategy.
    
    Args:
        data: 2D numpy array with missing values represented as np.nan
        strategy: Imputation strategy - 'mean', 'median', or 'mode'
        
    Returns:
        2D numpy array with missing values imputed
    """
    if strategy == 'mean':
        impute = np.nanmean(data, axis=0)
    elif strategy == 'median':
        impute = np.nanmedian(data, axis=0)
    else:
        # Implement mode. Seems we have to use for loop and no more efficient ways.
        impute = np.full(data.shape[1], np.nan)
        for i, col in enumerate(data.T):
            unique, counts = np.unique(col[~np.isnan(col)], return_counts=True)
            if len(unique):
                impute[i] = unique[np.argmax(counts)]
    
    return np.where(np.isnan(data), impute, data)

    