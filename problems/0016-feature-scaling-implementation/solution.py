import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    std, mean = np.std(data, axis=0), np.mean(data, axis=0)
    min_val, max_val = np.min(data, axis=0), np.max(data, axis=0)
    standardized_data = (data - mean) / std
    normalized_data = (data - min_val) / (max_val - min_val)
    return np.round(standardized_data, 4), np.round(normalized_data, 4)