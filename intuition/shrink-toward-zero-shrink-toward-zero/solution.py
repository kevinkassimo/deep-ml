def best_slope(xs, ys):
    import numpy as np
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    return np.linalg.lstsq(xs[:, None], ys)[0][0]

def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    import numpy as np
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(xs) == 0:
        return 0

    slope = best_slope(xs, ys)
    if caution == 0:
        return slope
    caution_multiplier = np.sum(np.square(xs)) / (np.sum(np.square(xs)) + caution)
    return slope * caution_multiplier
