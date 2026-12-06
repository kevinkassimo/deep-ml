def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    import numpy as np
    class_scores = np.asarray(class_scores, dtype=float)
    std = np.std(class_scores).item()
    mean = np.mean(class_scores)
    return (score - mean) / std
