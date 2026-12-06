def encode(color, all_colors):
    # color: one of all_colors, e.g. "green"
    # all_colors: every color there is, e.g. ["red", "green", "blue"]
    # return a list of numbers for this color
    import numpy as np
    # Custom impl first
    labels = np.arange(len(all_colors))
    color_label = all_colors.index(color)
    one_hot_color = np.where(labels == color_label, 1, 0)
    return one_hot_color
