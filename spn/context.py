import numpy as np


def paired_context(x, y, response):
    x, y, response = map(np.asarray, (x, y, response))
    if x.ndim != 2 or not x.size or response.shape != x.shape:
        raise ValueError("x and response must have the same nonempty (rows, features) shape")
    if y.shape != (len(x),):
        raise ValueError("Expected one label per input row")
    pairs = np.stack((x, response), axis=1).reshape(2 * len(x), -1)
    return pairs, np.repeat(y, 2)
