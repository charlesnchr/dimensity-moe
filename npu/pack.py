"""Native weight packing for MDLA 6.1, recovered by index encoding.

INT4 matrices are stored as tiles of 8 rows by 64 columns, low nibble first.
Row groups are interleaved so that each of the MAC partitions gets its own run.
"""

import numpy as np


def row_groups(rows):
    """Order of the 8-row groups. Every second group first, then the rest."""
    groups = rows // 8
    return np.r_[np.arange(0, groups, 2), np.arange(1, groups, 2)]


def pack4(q):
    """Pack an int matrix [rows, cols] with values in -8..7."""
    rows, cols = q.shape
    if rows % 16 or cols % 64:
        raise ValueError("Expected rows in multiples of 16 and columns of 64")
    tiles = q.reshape(rows // 8, 8, cols // 64, 64).transpose(0, 2, 1, 3)
    v = tiles[row_groups(rows)].reshape(-1).astype(np.uint8) & 15
    return (v[0::2] | v[1::2] << 4).tobytes()
