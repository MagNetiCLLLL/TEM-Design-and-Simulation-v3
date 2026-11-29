"""Equal-current, diametrically opposed samples at the emission boundary."""
from operator import index

import numpy as np


PAIR_SCHEMA = "gun-diametric-equal-current-v1"


def pair_count(total):
    """Return the number of independent sites in an exact particle budget."""
    if isinstance(total, (bool, np.bool_)):
        raise ValueError("Diametric emission needs an even integer ray count.")
    try:
        count = index(total)
    except TypeError:
        raise ValueError("Diametric emission needs an even integer ray count.") from None
    if count < 2 or count % 2:
        raise ValueError("Diametric emission needs an even integer ray count.")
    return count // 2


def diametric(values):
    """Interleave each transverse scalar or Cartesian vector with its π rotation."""
    values = np.asarray(values)
    if values.ndim == 1:
        return np.column_stack((values, -values)).reshape(-1)
    if values.ndim != 2 or values.shape[1] not in (2, 3):
        raise ValueError("Expected a transverse component or an array of XY or XYZ vectors.")
    result = np.repeat(values, 2, axis=0)
    result[1::2, :2] *= -1
    return result
