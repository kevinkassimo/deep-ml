def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    import numpy as np
    scores, weights = np.asarray(scores), np.asarray(weights)
    return np.average(scores, weights=weights)
