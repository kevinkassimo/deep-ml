def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    import numpy as np
    salaries = np.asarray(salaries, dtype=float)
    return np.median(salaries).item()
